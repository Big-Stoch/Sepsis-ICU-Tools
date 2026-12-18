"""CPU synthetic regression tests. No real patient optimization or GPU use."""
import sys, unittest, tempfile, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from v147_model import *
from v147_objectives import *
from v147_roles import roles
from v147_evaluate import (validate_probabilities, event_cluster_components, event_ci,
                          evaluate_arm, paired_comparison, destination_guess)
from v147_predict import table
from v145_integrity import new_directory, write_json, seal, verify_seal, require_source
from v146_policy import fit_thresholds
from v147_train import fit_stage, calibrate, training_device

torch.set_num_threads(1)

def synthetic(n=4, length=6):
    torch.manual_seed(14709)
    return dict(sequence=torch.randn(n, length, 8), static=torch.randn(n, 3),
                current=torch.arange(n) % 4, dwell=torch.tensor([[1., 2., 0.]]).repeat(n, 1),
                event_tokens=torch.randn(n, 5, 24), event_active=torch.ones(n, 5, dtype=torch.bool),
                action_tokens=torch.randn(n, 3, 35), action_active=torch.ones(n, 3, dtype=torch.bool))

def targets(n=4):
    y = np.zeros((n, 24), int)
    mask = np.ones_like(y, bool)
    for i in range(n):
        hour = i % 5 + 1
        y[i, hour] = ((i + 1) % 4) + 1
        mask[i, hour+1:] = False
    return dict(first_y=y, first_mask=mask, origin=np.arange(n) % 4)

def legacy_table():
    return pd.DataFrame(dict(row_id=list("abcde"), patient_key=["p", "p", "q", "q", "q"],
        episode_key=["ep", "ep", "eq", "eq", "eq"], physical_unit_id=["u", "u", "v", "v", "v"],
        current_state=[0, 0, 1, 1, 1], outer_fold=[0, 0, 1, 1, 1], cutoff_min=[0, 480, 0, 480, 960],
        firstdeparture24_mask=[True, True, True, True, False], y_firstdeparture24=[1, 1, 0, 1, -1],
        first_event_id=["e", "e", None, "f", None], first_event_time_min=[600., 600., np.nan, 1000., np.nan],
        first_event_destination=[1, 1, -1, 3, -1]))

class Tests(unittest.TestCase):
    def test_extreme_hazard_stability_and_no_event(self):
        for logit in (-1000., 1000.):
            raw = torch.full((4, 24), logit, dtype=torch.double, requires_grad=True)
            dest = torch.zeros(4, 24, 4, dtype=torch.double)
            dest = dest.masked_fill(torch.eye(4).bool()[:, None], -torch.inf)
            out = distribution(raw, dest)
            self.assertTrue(torch.isfinite(out["first_mass"]).all())
            self.assertTrue(torch.allclose(out["first_mass"].sum((1,2)) + out["survival"][:, -1], torch.ones(4, dtype=torch.double)))
            target = dict(first_y=torch.zeros(4, 24, dtype=torch.long), first_mask=torch.ones(4, 24, dtype=torch.bool))
            total, _ = terms(out, target, "time")
            total.backward()
            self.assertTrue(torch.isfinite(raw.grad).all())

    def test_full_two_stage_training_with_synthetic_data(self):
        class FakeInputs:
            database = "mimic"
            b = synthetic(16)
            def batch(self, ix, stats, arm, device, augment):
                assert not augment
                return {k: v[ix].to(device) for k, v in self.b.items()}
        data = FakeInputs()
        t = targets(16)
        role = dict(fit=np.arange(8), stop=np.arange(8, 12), prob_cal=np.arange(12, 16))
        config = dict(seed=14709, max_epochs=2, patience=2, batch_size=4,
                      learning_rate=.001, weight_decay=.0001, calibration_steps=2, calibration_lr=.01)
        for arm in ARMS:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                model = FirstTransitionModel(arm, 8, 3)
                fit_stage(model, "time", data, t, role, {}, "cpu", config, root)
                calibrate(model, "time", data, t, role, {}, "cpu", config, root)
                before = state_digest(model.time)
                model.initialize_destination()
                fit_stage(model, "destination", data, t, role, {}, "cpu", config, root)
                calibrate(model, "destination", data, t, role, {}, "cpu", config, root)
                self.assertEqual(before, state_digest(model.time))
                for stage in ("time", "time_calibration", "destination", "destination_calibration"):
                    verify_seal(root / stage, "STAGE.SEAL.json")

    def test_cpu_formal_training_rejected(self):
        with self.assertRaises(RuntimeError):
            training_device()

    def test_probability_conservation_all_arms(self):
        for arm in ARMS:
            model = FirstTransitionModel(arm, 8, 3)
            out = model(synthetic())
            self.assertTrue(torch.allclose(out["survival"][:, -1] + out["first_mass"].sum((1, 2)), torch.ones(4, dtype=torch.double), atol=1e-10))
            self.assertTrue(torch.all(out["risk_first"][:, 1:] >= out["risk_first"][:, :-1]))
            self.assertTrue(torch.allclose(out["destination_cumulative"].sum(2), out["risk_first"], atol=1e-10))
            self.assertEqual(float(out["first_mass"].gather(2, (torch.arange(4)[:, None, None]).expand(-1, 24, 1)).sum()), 0.)

    def test_likelihood_factorization_and_unknown(self):
        b, t = synthetic(), targets()
        validate_first(t)
        model = FirstTransitionModel("TEMPORAL", 8, 3)
        out = model(b)
        target = target_batch(t, np.arange(4), "cpu")
        event_total, _ = terms(out, target, "time")
        dest_total, _ = terms(out, target, "destination")
        manual = 0.
        for row in range(4):
            hour = np.flatnonzero(t["first_y"][row] > 0)[0]
            dest = t["first_y"][row, hour] - 1
            manual -= out["first_mass"][row, hour, dest].log()
        self.assertTrue(torch.allclose(event_total + dest_total, manual, atol=1e-10))
        t["first_y"][~t["first_mask"]] = 999
        validate_first(t)
        changed = target_batch(t, np.arange(4), "cpu")
        self.assertEqual(float(terms(out, changed, "time")[0]), float(event_total))
        self.assertEqual(float(terms(out, changed, "destination")[0]), float(dest_total))

    def test_risk_set_failures(self):
        t = targets()
        t["first_mask"][0, 12] = True
        with self.assertRaises(ValueError):
            validate_first(t)
        t = targets()
        t["first_y"][0, 1] = 1
        with self.assertRaises(ValueError):
            validate_first(t)

    def test_zero_events_minibatch_finite(self):
        model = FirstTransitionModel("TEMPORAL", 8, 3)
        model.set_stage("destination")
        t = dict(first_y=np.zeros((4, 24), int), first_mask=np.ones((4, 24), bool))
        value = loss(model(synthetic()), target_batch(t, np.arange(4), "cpu"), "destination", .1)
        value.backward()
        self.assertEqual(float(value.detach()), 0.)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_destination_updates_cannot_change_risk(self):
        b, t = synthetic(), targets()
        model = FirstTransitionModel("TEMPORAL", 8, 3)
        model.initialize_destination()
        model.set_stage("destination")
        before = state_digest(model.time)
        first = model(b)["risk_first"].clone()
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.01)
        for _ in range(2):
            model.train()
            opt.zero_grad()
            value = loss(model(b), target_batch(t, np.arange(4), "cpu"), "destination", 1.)
            value.backward()
            self.assertTrue(all(p.grad is None for p in model.time.parameters()))
            opt.step()
        model.eval()
        self.assertEqual(before, state_digest(model.time))
        self.assertTrue(torch.equal(first, model(b)["risk_first"]))
        model.set_stage("destination_calibration")
        loss(model(b), target_batch(t, np.arange(4), "cpu"), "destination", 1.).backward()
        self.assertTrue(all(p.grad is None for p in model.time.parameters()))

    def test_time_updates_do_not_use_destination_loss(self):
        model = FirstTransitionModel("TEMPORAL", 8, 3)
        model.set_stage("time")
        b, t = synthetic(), targets()
        loss(model(b, False), target_batch(t, np.arange(4), "cpu"), "time", 3.).backward()
        self.assertTrue(any(p.grad is not None for p in model.time.parameters()))
        self.assertTrue(all(p.grad is None for p in model.destination.parameters()))

    def test_snapshot_ignores_old_history_and_tokens(self):
        model = FirstTransitionModel("SNAPSHOT", 8, 3)
        b = synthetic()
        before = model(b)
        changed = {k: v.clone() for k, v in b.items()}
        changed["sequence"][:, :-1] = 99
        changed["event_tokens"] *= 9
        changed["action_tokens"] *= -9
        after = model(changed)
        self.assertTrue(torch.equal(before["risk_first"], after["risk_first"]))
        self.assertTrue(torch.equal(before["first_mass"], after["first_mass"]))

    def test_duration_ignores_physiology(self):
        model = FirstTransitionModel("DURATION", 8, 3)
        b = synthetic()
        before = model(b)["first_mass"]
        for key in ("sequence", "static", "event_tokens", "action_tokens"):
            b[key] *= 20
        self.assertTrue(torch.equal(before, model(b)["first_mass"]))

    def test_batch_permutation_and_cold_state(self):
        model = FirstTransitionModel("TEMPORAL", 8, 3)
        b = synthetic()
        before = model(b)["first_mass"]
        order = torch.tensor([2, 0, 3, 1])
        after = model({k: v[order] for k, v in b.items()})["first_mass"]
        self.assertTrue(torch.allclose(before[order], after, atol=1e-9))
        one = torch.cat([model({k: v[i:i+1] for k, v in b.items()})["first_mass"] for i in range(4)])
        self.assertTrue(torch.allclose(before, one, atol=1e-7))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            torch.save(model.state_dict(), path)
            other = FirstTransitionModel(**model.config)
            other.load_state_dict(torch.load(path, weights_only=True))
            self.assertTrue(torch.equal(before, other(b)["first_mass"]))

    def test_roles_patient_isolation(self):
        frame = pd.DataFrame(dict(patient_key=np.repeat([f"p{i}" for i in range(3000)], 2),
                                  outer_fold=np.repeat(np.arange(3000) % 5, 2)))
        for fold in (-1, 0, 1, 2, 3, 4):
            r = roles(frame, fold)
            self.assertTrue(len(r["prob_cal"]) > 0 and len(r["policy_cal"]) > 0)
            union = np.concatenate(list(r.values()))
            self.assertEqual(len(union), len(np.unique(union)))
            self.assertEqual(set(union), set(range(len(frame))))
        with self.assertRaises(ValueError):
            roles(frame, 0, "eicu")

    def test_threshold_ties_and_no_external_fitting(self):
        t = dict(first_y=np.zeros((100, 24), int), first_mask=np.ones((100, 24), bool))
        risk = np.repeat(.5, 100)
        policy = fit_thresholds(risk, t, np.arange(100), "mimic")
        for budget, rec in policy["first_event_thresholds"].items():
            self.assertLessEqual(rec["cal_realized_FPR"], float(budget))
        with self.assertRaises(ValueError):
            fit_thresholds(risk, t, np.arange(100), "eicu")
        with self.assertRaises(ValueError):
            require_source("eicu")

    def test_integrity_exclusive_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = new_directory(Path(d) / "new")
            write_json(root / "x.json", dict(a=1))
            pin = seal(root, "SEAL.json")
            verify_seal(root, "SEAL.json", pin)
            with self.assertRaises(FileExistsError):
                write_json(root / "x.json", {})
            with self.assertRaises(FileExistsError):
                new_directory(root)
            (root / "x.json").write_text("{}")
            with self.assertRaises(ValueError):
                verify_seal(root, "SEAL.json", pin)

    def test_first_alarm_not_any_alarm(self):
        legacy = legacy_table()
        alarm = np.array([True, True, True, True, True])
        guess = np.array([2, 1, 2, 3, 2])
        components = event_cluster_components(legacy, alarm, guess)
        self.assertEqual(int(components.events.sum()), 2)
        self.assertEqual(int(components.detected.sum()), 2)
        self.assertEqual(int(components.first_correct.sum()), 1)
        self.assertEqual(int(components.alarms.sum()), 5)
        ci = event_ci(components, 10)
        self.assertEqual(ci["point"]["correct_first_destination_event_recall"], .5)

    def test_evaluation_three_dimensions(self):
        legacy = legacy_table()
        pred = legacy.copy()
        t = {}
        for h in (8, 16, 24):
            risk = np.array([.6, .8, .1, .7, .3]) * h / 24
            for prefix in ("", "raw_"):
                pred[prefix + f"risk_firstdeparture{h}"] = risk
                for k in range(4):
                    pred[prefix + f"risk_firstdestination_state{k}_{h}"] = risk / 3 * (pred.current_state.to_numpy() != k)
            t[f"first{h}_y"] = np.array([1, 1, 0, 1, -1])
            t[f"first{h}_eval_mask"] = np.array([True, True, True, True, False])
        pred["prediction_fold"] = 0
        for b in (.01, .025, .05):
            pred["threshold_" + str(b)] = .25
            pred["source_FPR_" + str(b)] = b
        validate_probabilities(pred)
        report = evaluate_arm(pred, t, legacy, 10)
        self.assertEqual(len(report["first_directions"]), 12)
        self.assertEqual(report["alarm_budgets"]["0.01"]["events"]["unknown_outcome_alarms"], 1)
        self.assertEqual(report["first_event_P0"]["24"]["AUROC"], .5)
        compare = paired_comparison(pred, pred, t, legacy, 10)
        self.assertEqual(compare["first24"]["delta"]["AUROC"], 0.)

if __name__ == "__main__":
    unittest.main(verbosity=2)
