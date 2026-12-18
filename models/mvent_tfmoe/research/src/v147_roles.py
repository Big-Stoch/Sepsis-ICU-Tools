"""Preserve outer/fit/stop roles; split old cal patients without consulting outcomes."""
import hashlib
import numpy as np
from v147_model import ROOT
from v145_roles import roles as old_roles
from v145_integrity import require_source

def roles(frame, fold, database="mimic"):
    require_source(database)
    original = old_roles(frame, fold, database)
    patient = frame.patient_key.astype(str).to_numpy()
    calibration = original.pop("cal")
    bit = np.array([hashlib.sha256(("14709|cal|" + p).encode()).digest()[0] % 2 for p in patient])
    result = {**original, "prob_cal": calibration[bit[calibration] == 0],
              "policy_cal": calibration[bit[calibration] == 1]}
    names = list(result)
    for i, name in enumerate(names):
        people = set(patient[result[name]])
        for other in names[:i]:
            if people & set(patient[result[other]]):
                raise ValueError("Patient role overlap")
    return result

