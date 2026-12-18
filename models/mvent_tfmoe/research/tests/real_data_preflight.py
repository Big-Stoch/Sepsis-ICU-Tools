"""Verify frozen schemas, roles and source labels; no optimizer on patient data."""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from v147_model import *
from v147_objectives import *
from v147_roles import roles
from v147_predict import data_batch
from v145_inputs import Inputs
from v146_event_targets import load_targets

torch.set_num_threads(1)
started = time.time()
source = Inputs("/inputs/mimic")
external = Inputs("/inputs/eicu")
t = load_targets("/targets/mimic", source.frame, "mimic")
validate_first(t)
role_audit = {}
for fold in (-1, 0, 1, 2, 3, 4):
    r = roles(source.frame, fold)
    role_audit[str(fold)] = {}
    for role, ix in r.items():
        if not len(ix):
            continue
        m, y = t["first_mask"][ix], t["first_y"][ix]
        row = dict(windows=len(ix), patients=int(source.frame.patient_key.iloc[ix].nunique()),
                   events=int((m & (y > 0)).sum()), complete_negatives=int((m.all(1) & ~(m & (y > 0)).any(1)).sum()),
                   origin={})
        for origin in range(4):
            take = source.frame.current_state.iloc[ix].to_numpy() == origin
            row["origin"][str(origin)] = dict(windows=int(take.sum()),
                    patients=int(source.frame.patient_key.iloc[ix[take]].nunique()),
                    first_events=int((m[take] & (y[take] > 0)).sum()))
        if role != "held":
            denominators(t, ix, role)
        role_audit[str(fold)][role] = row
r = roles(source.frame, 0)
stats = source.fit_stats(r["fit"], 14709)
ix = []
for origin in range(4):
    eligible = r["fit"][source.frame.current_state.iloc[r["fit"]].to_numpy() == origin]
    ix.append(int(eligible[0]))
ix = np.array(ix)
external_ix = np.array([int(np.flatnonzero(external.frame.current_state.to_numpy() == k)[0]) for k in range(4)])
checks = {}
for arm in ARMS:
    model = FirstTransitionModel(arm)
    b = data_batch(source, ix, stats, "cpu", arm)
    model.set_stage("time")
    model.eval()
    out = model(b, False)
    value = loss(out, target_batch(t, ix, "cpu"), "time", 1.)
    value.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.set_stage("destination")
    protected = state_digest(model.time)
    value = loss(model(b), target_batch(t, ix, "cpu"), "destination", 1.)
    value.backward()
    assert state_digest(model.time) == protected
    assert all(p.grad is None for p in model.time.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.set_stage("locked")
    xb = data_batch(external, external_ix, stats, "cpu", arm)
    with torch.no_grad():
        out = model(xb)
    assert torch.allclose(out["first_mass"].sum((1, 2)) + out["survival"][:, -1], torch.ones(4, dtype=torch.double), atol=1e-10)
    if arm == "SNAPSHOT":
        # Frozen adapter retains one valid all-zero no-evidence sentinel.
        for prefix in ("event", "action"):
            assert not b[prefix + "_tokens"].any()
            assert (b[prefix + "_active"].sum(1) == 1).all()
        assert not b["sequence"][:, :, 192:240].any()
    checks[arm] = dict(source_sequence=list(b["sequence"].shape), source_static=list(b["static"].shape),
                       external_sequence=list(xb["sequence"].shape), external_static=list(xb["static"].shape),
                       all_four_origins=True, finite_gradients=True, protected_time=True,
                       parameters=sum(p.numel() for p in model.parameters()))
print(json.dumps(dict(status="PASS", source_rows=len(source.frame), external_rows=len(external.frame),
  source_patients=int(source.frame.patient_key.nunique()), external_patients=int(external.frame.patient_key.nunique()),
  role_audit=role_audit, arm_checks=checks, seconds=time.time()-started,
  formal_training_started=False, optimizer_steps_on_patient_data=0, external_labels_opened=False,
  note="Reused frozen preprocessing and seals; not a new raw-variable semantic audit."), ensure_ascii=True))
