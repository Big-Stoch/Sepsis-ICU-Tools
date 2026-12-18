"""Finite source-only two-stage learner. Importing this file never starts training."""
import os
os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, copy, platform, subprocess, sys, time
import numpy as np
from v147_model import FirstTransitionModel, ARMS, ROOT, torch, state_digest
from v147_objectives import validate_first, terms, denominators, loss, target_batch
from v147_roles import roles
from v147_predict import data_batch, table
from v145_inputs import Inputs, INPUT_SEAL
from v145_integrity import sha, read_json, write_json, new_directory, seal, verify_seal, require_source
from v146_event_targets import load_targets
from v146_policy import fit_thresholds

def training_device():
    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise RuntimeError("Only remote ubantu GPU training is allowed")
    if "RTX PRO 6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Requires remote RTX PRO6000")
    allowed = os.sched_getaffinity(0) - {74, 202}
    if not allowed:
        raise RuntimeError("Empty CPU affinity")
    os.sched_setaffinity(0, allowed)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    return torch.device("cuda")

def stop_score(model, data, t, ix, stats, device, size, kind):
    denominators(t, ix, "stop")
    total = count = 0.
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(ix), size):
            jj = ix[start:start+size]
            b = data_batch(data, jj, stats, device, model.config["arm"])
            out = model(b, kind == "destination")
            val, n = terms(out, target_batch(t, jj, device), kind)
            total += float(val)
            count += float(n)
    if count <= 0 or not np.isfinite(total):
        raise ValueError("No finite stop likelihood")
    return total / count

def fit_stage(model, kind, data, t, role, stats, device, c, root):
    require_source(data.database)
    model.set_stage(kind)
    den = denominators(t, role["fit"], "fit")
    output = new_directory(root / kind)
    protected = state_digest(model.time) if kind == "destination" else None
    probe = data_batch(data, role["stop"][:8], stats, device, model.config["arm"])
    model.eval()
    with torch.no_grad():
        risk_before = model(probe)["risk_first"].clone() if protected else None
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=c["learning_rate"], weight_decay=c["weight_decay"])
    best, best_state, best_epoch, stall = float("inf"), None, None, 0
    rng = np.random.default_rng(c["seed"] + (1 if kind == "destination" else 0))
    for epoch in range(c["max_epochs"]):
        start_time = time.time()
        model.train()
        order = rng.permutation(role["fit"])
        total_loss = 0.
        for start in range(0, len(order), c["batch_size"]):
            jj = order[start:start+c["batch_size"]]
            b = data_batch(data, jj, stats, device, model.config["arm"])
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(b, kind == "destination"), target_batch(t, jj, device), kind, den[kind])
            if not torch.isfinite(value):
                raise FloatingPointError("Loss")
            value.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Gradient")
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.)
            optimizer.step()
            total_loss += float(value.detach()) * len(jj)
        score = stop_score(model, data, t, role["stop"], stats, device, c["batch_size"], kind)
        if protected:
            with torch.no_grad():
                after = model(probe)["risk_first"]
            if state_digest(model.time) != protected or not torch.equal(risk_before, after):
                raise ValueError("Destination training modified first-event time")
        ep = new_directory(output / f"epoch_{epoch:03d}")
        torch.save(model.state_dict(), ep / "checkpoint.pt")
        record = dict(epoch=epoch, stop_NLL=score, train_NLL=total_loss / len(order),
                      seconds=time.time()-start_time, protected_time="PASS" if protected else None)
        write_json(ep / "METRICS.json", record)
        seal(ep, "EPOCH.SEAL.json")
        print(dict(stage=kind, **record), flush=True)
        if score < best - 1e-6:
            best, best_epoch, stall = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stall += 1
        if stall >= c["patience"]:
            break
    if best_state is None:
        raise ValueError("No selected checkpoint")
    model.load_state_dict(best_state)
    write_json(output / "SELECTION.json", dict(epoch=best_epoch, stop_NLL=best,
               checkpoint_sha256=sha(output / f"epoch_{best_epoch:03d}" / "checkpoint.pt"),
               time_digest=protected, selection="source stop likelihood only"))
    seal(output, "STAGE.SEAL.json")

def calibrate(model, kind, data, t, role, stats, device, c, root):
    require_source(data.database)
    model.set_stage(kind + "_calibration")
    model.eval()
    ix = role["prob_cal"]
    den = denominators(t, ix, "prob_cal")
    module = model.time.calibration if kind == "time" else model.destination.calibration
    output = new_directory(root / (kind + "_calibration"))
    optimizer = torch.optim.Adam(module.parameters(), lr=c["calibration_lr"])
    protected = state_digest(model.time) if kind == "destination" else None
    # Cache frozen logits is optional; recomputation preserves the same graph interface.
    best, chosen, chosen_step = float("inf"), None, None
    history = []
    for step in range(c["calibration_steps"] + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for start in range(0, len(ix), c["batch_size"]):
            jj = ix[start:start+c["batch_size"]]
            b = data_batch(data, jj, stats, device, model.config["arm"])
            value = loss(model(b, True), target_batch(t, jj, device), kind, den[kind]) * len(jj) / len(ix)
            if not torch.isfinite(value):
                raise FloatingPointError("Calibration loss")
            value.backward()
            total += float(value.detach())
        regularizer = module.penalty()
        regularizer.backward()
        score = total + float(regularizer.detach())
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in module.parameters()):
            raise FloatingPointError("Calibration gradient")
        history.append(dict(step=step, NLL=total, penalized_NLL=score))
        if score < best:
            best, chosen, chosen_step = score, copy.deepcopy(module.state_dict()), step
        if step < c["calibration_steps"]:
            optimizer.step()
    module.load_state_dict(chosen)
    if protected and state_digest(model.time) != protected:
        raise ValueError("Destination calibration changed time")
    write_json(output / "HISTORY.json", history)
    write_json(output / "SELECTION.json", dict(step=chosen_step, penalized_NLL=best, role="prob_cal"))
    torch.save(module.state_dict(), output / "calibration.pt")
    seal(output, "STAGE.SEAL.json")

def run(a):
    verify_seal(ROOT, "CODE.SEAL.json", a.code_seal, required=("EXECUTION_CONTRACT.json", "VENDOR_PROVENANCE.json"))
    if sha(ROOT / "EXECUTION_CONTRACT.json") != a.contract_sha:
        raise ValueError("Contract pin")
    c = read_json(ROOT / "EXECUTION_CONTRACT.json")
    release = read_json(a.review_release)
    if (release.get("status") != "APPROVED_FOR_TRAINING"
        or release.get("code_seal_sha256") != a.code_seal
        or release.get("contract_sha256") != a.contract_sha):
        raise RuntimeError("Exact-package review release required")
    if a.arm not in c["arms"] or a.fold not in c["folds"]:
        raise ValueError("Unregistered fit")
    data = Inputs(a.inputs)
    require_source(data.database)
    t = load_targets(a.targets, data.frame, "mimic")
    validate_first(t)
    role = roles(data.frame, a.fold)
    coverage = {k: denominators(t, role[k], k) for k in ("fit", "stop", "prob_cal", "policy_cal")}
    output = new_directory(a.output)
    device = training_device()
    torch.manual_seed(c["seed"])
    np.random.seed(c["seed"])
    stats = data.fit_stats(role["fit"], c["seed"])
    model = FirstTransitionModel(arm=a.arm).to(device)
    context = dict(fold=a.fold, arm=a.arm, database="mimic",
                   code_seal_sha256=a.code_seal, contract_sha256=a.contract_sha,
                   input_seal_sha256=INPUT_SEAL, held_row_ids=data.frame.row_id.iloc[role["held"]].tolist())
    write_json(output / "RUN_CONTEXT.json", context)
    write_json(output / "ROLES.json", {k: data.frame.row_id.iloc[v].tolist() for k, v in role.items()})
    write_json(output / "STATS.json", stats)
    write_json(output / "SUPERVISION.json", coverage)
    fit_stage(model, "time", data, t, role, stats, device, c, output)
    calibrate(model, "time", data, t, role, stats, device, c, output)
    protected = state_digest(model.time)
    saved_time = new_directory(output / "protected_time")
    torch.save(model.time.state_dict(), saved_time / "time.pt")
    seal(saved_time, "TIME.SEAL.json", dict(state_digest=protected))
    model.initialize_destination()
    fit_stage(model, "destination", data, t, role, stats, device, c, output)
    calibrate(model, "destination", data, t, role, stats, device, c, output)
    if state_digest(model.time) != protected:
        raise ValueError("First-event protection")
    model.set_stage("locked")
    saved = new_directory(output / "model")
    torch.save(model.state_dict(), saved / "model.pt")
    write_json(saved / "MODEL_CONFIG.json", model.config)
    write_json(saved / "STATS.json", stats)
    write_json(saved / "CONTEXT.json", context)
    model_seal = seal(saved, "MODEL.SEAL.json", context)
    policy_pred = table(model, data, role["policy_cal"], stats, device, c["batch_size"])
    policy = fit_thresholds(policy_pred.risk_firstdeparture24, t, role["policy_cal"], "mimic")
    policy.pop("four_class_policy")
    policy.update(role="policy_cal", model_seal_sha256=model_seal, endpoint="first departure within 24h",
                  destination_rule="largest integrated first-destination mass; no day-end state assertion")
    write_json(output / "THRESHOLDS.json", policy)
    probe = role["prob_cal"][:8]
    write_json(output / "PROBE.json", dict(indices=probe.tolist()))
    table(model, data, probe, stats, device, 2).to_parquet(output / "GPU_PROBE.parquet", index=False)
    command = [sys.executable, "-B", str(ROOT / "src/v147_predict.py"), "replay",
               "--inputs", a.inputs, "--model", str(saved), "--model-seal", model_seal,
               "--probe", str(output / "PROBE.json"), "--expected", str(output / "GPU_PROBE.parquet"),
               "--output", str(output / "cpu_replay")]
    result = subprocess.run(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
                            capture_output=True)
    (output / "CPU_REPLAY.stdout").write_bytes(result.stdout)
    (output / "CPU_REPLAY.stderr").write_bytes(result.stderr)
    if result.returncode:
        raise RuntimeError("Cold CPU replay failed; retain saved model and attempt")
    for name in ("held", "prob_cal", "policy_cal"):
        if not len(role[name]):
            continue
        pred_dir = new_directory(output / name)
        pred = table(model, data, role[name], stats, device, c["batch_size"])
        pred.to_parquet(pred_dir / "predictions.parquet", index=False)
        write_json(pred_dir / "RECEIPT.json", dict(model_seal_sha256=model_seal, input_seal_sha256=INPUT_SEAL,
                   database="mimic", arm=a.arm, role=name, targets_opened=False))
        seal(pred_dir, "PREDICTION.SEAL.json")
    write_json(output / "FIT_RECEIPT.json", dict(status="COMPLETE", protected_time_digest=protected,
               formal_model_fits=1, stage_fits=2, external_used=False, automatic_retry=False))
    seal(output, "FIT.SEAL.json")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("inputs", "targets", "output", "code-seal", "contract-sha", "review-release"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--fold", type=int, choices=range(-1, 5), required=True)
    run(p.parse_args())

