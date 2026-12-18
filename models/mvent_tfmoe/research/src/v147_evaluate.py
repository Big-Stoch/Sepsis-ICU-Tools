"""Common-universe first-event evaluation. No model fitting or threshold selection."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from v147_model import ROOT, ARMS
from v147_predict import runtime_binding
from v145_integrity import verify_seal, read_json, write_json, new_directory, seal, align_identity
from v145_inputs import Inputs, INPUT_SEAL
from v145_targets import load, SOURCE_SEALS
from v145_metrics import binary_report, PreparedBinary, cluster_ci, ratio
from v146_evaluate import event_alarm_accounting, dca_bounds, lead_time_summary

def validate_probabilities(pred):
    origin = pred.current_state.to_numpy(int)
    for prefix in ("", "raw_"):
        previous = np.zeros((len(pred), 4))
        for h in (8, 16, 24):
            risk = pred[prefix + f"risk_firstdeparture{h}"].to_numpy(float)
            mass = pred[[prefix + f"risk_firstdestination_state{k}_{h}" for k in range(4)]].to_numpy(float)
            if not np.isfinite(mass).all() or not np.isfinite(risk).all():
                raise ValueError("Nonfinite prediction")
            if np.any(mass < -1e-8) or np.any(risk < -1e-8) or np.any(risk > 1 + 1e-8):
                raise ValueError("Probability range")
            if not np.allclose(mass.sum(1), risk, atol=1e-8) or not np.allclose(mass[np.arange(len(mass)), origin], 0, atol=1e-10):
                raise ValueError("Competing destination conservation or self transition")
            if np.any(mass + 1e-8 < previous):
                raise ValueError("Nonmonotone cumulative incidence")
            previous = mass

def verified_arm(entries, arm, data, database, code_sha, contract_sha):
    frames, seen = [], set()
    for entry in entries:
        fit = Path(entry["fit"])
        verify_seal(fit, "FIT.SEAL.json", entry["fit_seal"])
        context = read_json(fit / "RUN_CONTEXT.json")
        runtime_binding(context)
        if context["code_seal_sha256"] != code_sha or context["contract_sha256"] != contract_sha or context["arm"] != arm:
            raise ValueError("Mixed package or arm")
        fold = context["fold"]
        if fold in seen:
            raise ValueError("Duplicate fold")
        seen.add(fold)
        policy = read_json(fit / "THRESHOLDS.json")
        verify_seal(fit / "model", "MODEL.SEAL.json", policy["model_seal_sha256"])
        folder = Path(entry["predictions"])
        verify_seal(folder, "PREDICTION.SEAL.json", entry["prediction_seal"])
        receipt = read_json(folder / "RECEIPT.json")
        if receipt["model_seal_sha256"] != policy["model_seal_sha256"] or receipt["input_seal_sha256"] != INPUT_SEAL:
            raise ValueError("Prediction binding")
        if receipt["database"] != database or receipt["arm"] != arm:
            raise ValueError("Prediction domain/arm")
        pred = pd.read_parquet(folder / "predictions.parquet")
        allowed = set(context["held_row_ids"]) if database == "mimic" else set(data.frame.row_id)
        if set(pred.row_id) != allowed or not pred.row_id.is_unique:
            raise ValueError("Held/external universe mismatch")
        align_identity(pred, data.frame.loc[data.frame.row_id.isin(allowed)])
        roles = read_json(fit / "ROLES.json")
        if database == "mimic":
            if fold < 0 or set(roles["held"]) != allowed:
                raise ValueError("Not a held fold")
            patient = data.frame.set_index("row_id").patient_key.astype(str)
            held_people = set(patient.loc[list(allowed)])
            for role in ("fit", "stop", "prob_cal", "policy_cal"):
                if held_people & set(patient.loc[roles[role]]):
                    raise ValueError("Source patient leakage")
        elif fold != -1:
            raise ValueError("External requires production")
        if policy["role"] != "policy_cal":
            raise ValueError("Incorrect calibration role")
        for budget in (.01, .025, .05):
            record = policy["first_event_thresholds"][str(budget)]
            pred["threshold_" + str(budget)] = record["threshold"]
            pred["source_FPR_" + str(budget)] = record["cal_realized_FPR"]
        pred["prediction_fold"] = fold
        validate_probabilities(pred)
        frames.append(pred)
    if seen != (set(range(5)) if database == "mimic" else {-1}):
        raise ValueError("Incomplete fold coverage")
    result = pd.concat(frames, ignore_index=True)
    return align_identity(data.frame, result)

def destination_guess(pred):
    p = pred[[f"risk_firstdestination_state{k}_24" for k in range(4)]].to_numpy(float).copy()
    p[np.arange(len(p)), pred.current_state.to_numpy(int)] = -np.inf
    return p.argmax(1)

def event_cluster_components(legacy, alarm, guess):
    """Reduce within patient before bootstrap so shared event IDs are not multiplied."""
    rows = []
    for patient, group in legacy.groupby("patient_key", sort=True):
        ix = group.index.to_numpy()
        value = event_alarm_accounting(group.reset_index(drop=True), alarm[ix], guess[ix])
        known = group.firstdeparture24_mask.to_numpy(bool)
        positive = group.y_firstdeparture24.to_numpy(int) == 1
        linked = positive & known & group.first_event_id.notna().to_numpy()
        events = group.loc[linked, "first_event_id"].nunique()
        chosen = group.loc[linked & alarm[ix]].sort_values(["cutoff_min", "row_id"], kind="stable").drop_duplicates("first_event_id")
        detected = len(chosen)
        first_correct = int((guess[chosen.index.to_numpy()] == chosen.first_event_destination.to_numpy(int)).sum())
        exposure = 24 * value["all_issuance_stride_patient_days"]
        rows.append(dict(patient=patient, events=events, detected=detected, first_correct=first_correct,
                         alarms=int(alarm[ix].sum()), exposure=exposure))
    return pd.DataFrame(rows)

def event_ci(components, repeats):
    g = components
    def metric(w):
        dot = lambda key: float(np.dot(w, g[key]))
        return {"event_recall": ratio(dot("detected"), dot("events")),
                "first_alarm_destination_accuracy_among_detected": ratio(dot("first_correct"), dot("detected")),
                "correct_first_destination_event_recall": ratio(dot("first_correct"), dot("events")),
                "alarms_per_100_issuance_coverage_hours": ratio(100 * dot("alarms"), dot("exposure"))}
    return {"point": metric(np.ones(len(g))), "patient_CI": cluster_ci(g.patient, metric, repeats)}

def alarm_report(pred, legacy, y, known, budget, repeats):
    threshold = pred["threshold_" + str(budget)].to_numpy(float)
    alarm = pred.risk_firstdeparture24.to_numpy() >= threshold
    guess = destination_guess(pred)
    positive, negative = known & (y == 1), known & (y == 0)
    accounting = event_alarm_accounting(legacy, alarm, guess)
    linked = positive & legacy.first_event_id.notna().to_numpy()
    earliest = legacy.loc[linked & alarm].sort_values(["cutoff_min", "row_id"], kind="stable").drop_duplicates("first_event_id")
    correct_first = earliest.loc[guess[earliest.index.to_numpy()] == earliest.first_event_destination.to_numpy(int)]
    accounting["first_alarm_lead_when_first_destination_correct"] = lead_time_summary(
        (correct_first.first_event_time_min - correct_first.cutoff_min).to_numpy(float) / 60)
    repeated = 0
    for _, group in legacy.groupby(["patient_key", "episode_key", "physical_unit_id"]):
        group = group.sort_values(["cutoff_min", "row_id"], kind="stable")
        ix = group.index.to_numpy()
        clock = group.cutoff_min.to_numpy(float)
        state = group.current_state.to_numpy(int)
        repeated += int((alarm[ix[1:]] & alarm[ix[:-1]] & (np.diff(clock) <= 480)
                         & (np.diff(clock) > 0) & (state[1:] == state[:-1])).sum())
    accounting["repeated_adjacent_same_origin_alarms"] = repeated
    accounting["repeat_definition"] = "Consecutive same-unit same-origin issuances <=8h apart; includes negative/unknown alarms, no suppression applied."
    def metric(w):
        dot = lambda v: float(np.dot(w, v))
        return dict(FPR=ratio(dot(alarm & negative), dot(negative)),
                    sensitivity=ratio(dot(alarm & positive), dot(positive)),
                    PPV_known=ratio(dot(alarm & positive), dot(alarm & known)),
                    PPV_all_lower=ratio(dot(alarm & positive), dot(alarm)),
                    PPV_all_upper=ratio(dot(alarm & (positive | ~known)), dot(alarm)))
    comp = event_cluster_components(legacy, alarm, guess)
    # All issued warnings incur review cost; this is a sensitivity analysis, not DCA.
    utility = [{"review_cost_per_alarm": cost,
                "correct_first_destination_events_minus_cost_times_all_alarms":
                    float(comp.first_correct.sum() - cost * comp.alarms.sum())}
               for cost in (.01, .025, .05, .1, .2, .5, 1.)]
    first_points = event_ci(comp, repeats)
    return {"budget": budget, "source_thresholds_by_fold":
                pred[["prediction_fold", "threshold_" + str(budget), "source_FPR_" + str(budget)]].drop_duplicates().to_dict("records"),
            "window": metric(np.ones(len(pred))), "window_patient_CI": cluster_ci(pred.patient_key, metric, repeats),
            "events": accounting, "event_patient_CI": first_points,
            "hypothetical_event_review_utility": utility,
            "exposure_note": "Union of 8h issuance intervals; not measured bedside surveillance time. Unknown alarms remain in workload.",
            "utility_note": "One reward per first correctly warned event, all alerts charged; cost grid fixed, no optimum selected."}

def evaluate_arm(pred, t, legacy, repeats):
    patient = pred.patient_key
    origin = pred.current_state.to_numpy(int)
    result = {"first_event": {}, "first_event_P0": {}, "first_directions": {}, "origin_strata": {},
              "alarm_budgets": {}, "known_subset_only": True}
    for h in (8, 16, 24):
        y, known = t[f"first{h}_y"], t[f"first{h}_eval_mask"].astype(bool)
        risk = pred[f"risk_firstdeparture{h}"].to_numpy(float)
        result["first_event"][str(h)] = binary_report(y, risk, known, patient, repeats)
        result["first_event"][str(h)]["raw"] = binary_report(y, pred[f"raw_risk_firstdeparture{h}"], known, patient, 0)
        result["first_event_P0"][str(h)] = binary_report(y, np.zeros(len(y)), known, patient, 0)
    y, known = t["first24_y"], t["first24_eval_mask"].astype(bool)
    dest = legacy.first_event_destination.to_numpy(int)
    dest_known = known & ((y == 0) | np.isin(dest, range(4)))
    for a in range(4):
        take = origin == a
        result["origin_strata"][str(a)] = {
            "first24": binary_report(y, pred.risk_firstdeparture24, known & take, patient, repeats),
            "alarm_windows": {}}
        for budget in (.01, .025, .05):
            alarm = pred.risk_firstdeparture24.to_numpy() >= pred["threshold_" + str(budget)].to_numpy()
            pos, neg = take & known & (y == 1), take & known & (y == 0)
            result["origin_strata"][str(a)]["alarm_windows"][str(budget)] = dict(
                positive_n=int(pos.sum()), negative_n=int(neg.sum()),
                FPR=ratio(int((alarm & neg).sum()), int(neg.sum())),
                sensitivity=ratio(int((alarm & pos).sum()), int(pos.sum())),
                unknown_alarm_n=int((alarm & take & ~known).sum()))
        for b in range(4):
            if a == b:
                continue
            label = ((y == 1) & (dest == b)).astype(int)
            result["first_directions"][f"{a}_to_{b}"] = binary_report(
                label, pred[f"risk_firstdestination_state{b}_24"], dest_known & take, patient, repeats)
    guess = destination_guess(pred)
    positive = known & (y == 1) & np.isin(dest, range(4))
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (dest[positive], guess[positive]), 1)
    result["conditional_destination"] = dict(confusion=cm.tolist(), events=int(positive.sum()),
                accuracy=ratio(int((dest[positive] == guess[positive]).sum()), int(positive.sum())),
                note="True first-event windows only, independent of alarms; not day-end four-class accuracy.")
    for budget in (.01, .025, .05):
        result["alarm_budgets"][str(budget)] = alarm_report(pred, legacy, y, known, budget, repeats)
    result["DCA_hypothetical_window_review"] = [
        dca_bounds(y, known, pred.risk_firstdeparture24.to_numpy(), threshold) for threshold in (.01, .025, .05, .1, .2, .3)]
    result["P0_no_warning_DCA"] = [dca_bounds(y, known, np.zeros(len(y)), threshold)
                                    for threshold in (.01, .025, .05, .1, .2, .3)]
    result["review_all_DCA"] = [dca_bounds(y, known, np.ones(len(y)), threshold)
                               for threshold in (.01, .025, .05, .1, .2, .3)]
    eligible_events = int(legacy.loc[known & (y == 1), "first_event_id"].nunique())
    result["P0_no_warning_events"] = dict(eligible_events=eligible_events, alarms=0,
        detected_events=0, first_correct_destination_events=0, event_recall=0. if eligible_events else None,
        correct_first_destination_event_recall=0. if eligible_events else None,
        PPV=None, first_alarm_destination_accuracy=None, lead_hours=None)
    return result

def paired_comparison(main, other, t, legacy, repeats):
    y, known = t["first24_y"], t["first24_eval_mask"].astype(bool)
    main_score = PreparedBinary(y[known], main.risk_firstdeparture24.to_numpy()[known])
    other_score = PreparedBinary(y[known], other.risk_firstdeparture24.to_numpy()[known])
    def differences(w):
        a, b = main_score(w), other_score(w)
        return {k: a[k] - b[k] if a[k] is not None and b[k] is not None else None for k in a}
    result = {"first24": {"delta": differences(np.ones(int(known.sum()))),
                         "paired_patient_CI": cluster_ci(main.patient_key[known], differences, repeats)}, "events": {}}
    for budget in (.01, .025, .05):
        components = []
        for pred in (main, other):
            alarm = pred.risk_firstdeparture24.to_numpy() >= pred["threshold_" + str(budget)].to_numpy()
            components.append(event_cluster_components(legacy, alarm, destination_guess(pred)))
        a, b = components
        if a.patient.tolist() != b.patient.tolist() or not np.array_equal(a.events, b.events):
            raise ValueError("Paired event universe")
        def event_delta(w):
            n = float(np.dot(w, a.events))
            return {"event_recall_delta": ratio(float(np.dot(w, a.detected - b.detected)), n),
                    "correct_first_destination_recall_delta": ratio(float(np.dot(w, a.first_correct - b.first_correct)), n),
                    "alarm_count_delta": float(np.dot(w, a.alarms - b.alarms))}
        result["events"][str(budget)] = {"delta": event_delta(np.ones(len(a))),
                     "paired_patient_CI": cluster_ci(a.patient, event_delta, repeats)}
    return result

def main():
    parser = argparse.ArgumentParser()
    for k in ("manifest", "inputs", "targets", "legacy-targets", "output"):
        parser.add_argument("--" + k, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    a = parser.parse_args()
    if a.bootstrap != 2000:
        raise ValueError("Formal report requires 2000 patient cluster replicates")
    manifest = read_json(a.manifest)
    database = manifest["database"]
    if database not in ("mimic", "eicu") or set(manifest["arms"]) != set(ARMS):
        raise ValueError("Requires all three registered arms")
    data = Inputs(a.inputs)
    if data.database != database:
        raise ValueError("Database differs")
    contract = read_json(ROOT / "EXECUTION_CONTRACT.json")
    t = load(a.targets, data.frame, database, contract["path_target_seals"][database])
    verify_seal(a.legacy_targets, "TARGETS.SEAL.json", SOURCE_SEALS[database])
    legacy = pd.read_parquet(Path(a.legacy_targets) / "targets.parquet")
    legacy = align_identity(data.frame, legacy)
    if not np.array_equal(t["first24_eval_mask"], legacy.firstdeparture24_mask.to_numpy(bool)):
        raise ValueError("Event-accounting mask mismatch")
    known = t["first24_eval_mask"].astype(bool)
    if not np.array_equal(t["first24_y"][known], legacy.y_firstdeparture24.to_numpy(int)[known]):
        raise ValueError("Event-accounting label mismatch")
    predictions = {arm: verified_arm(entries, arm, data, database, manifest["code_seal_sha256"], manifest["contract_sha256"])
                   for arm, entries in manifest["arms"].items()}
    report = {"database": database, "primary": "TEMPORAL", "manifest": manifest,
              "rows": len(data.frame), "patients": int(data.frame.patient_key.nunique()), "models": {},
              "limits": ["No causal treatment effect is estimated.",
                         "Known-subset discrimination is not a censoring-adjusted whole-cohort estimate.",
                         "P0 has no alarms; AUROC is 0.5 only where both event classes exist.",
                         "First destination is not the state at 24h; retain frozen V146 endpoint results separately.",
                         "Primary claims require incremental performance against DURATION and SNAPSHOT, not only P0.",
                         "Repeated use of external results in earlier design is disclosed; no threshold fitting here."]}
    for arm in ARMS:
        report["models"][arm] = evaluate_arm(predictions[arm], t, legacy, a.bootstrap)
    report["paired_TEMPORAL_minus_control"] = {
        arm: paired_comparison(predictions["TEMPORAL"], predictions[arm], t, legacy, a.bootstrap)
        for arm in ("DURATION", "SNAPSHOT")}
    output = new_directory(a.output)
    write_json(output / "EVALUATION.json", report)
    seal(output, "EVALUATION.SEAL.json")

if __name__ == "__main__":
    main()
