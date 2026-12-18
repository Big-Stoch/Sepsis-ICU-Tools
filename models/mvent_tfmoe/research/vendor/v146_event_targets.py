"""Load frozen labels; construct explicit risk-set supervision without relabelling."""
from v146_common import *
import numpy as np
from v145_targets import load as load_v145
SOURCE_TARGET_SEALS={"mimic":"7bb9400c0eb5c017b634d6ad149bcbb48792cfc29015df0e031369a32b5b2e11",
                    "eicu":"bc58d259a4558d3dc3e132b82344606cd44ca833fe7bc1b6b71261585d20edda"}

def validate(t):
    y=t["first_y"];m=t["first_mask"].astype(bool)
    if y.shape!=m.shape or y.ndim!=2:raise ValueError("Risk-set shape")
    o=t["origin"]
    if np.any(m&((y<0)|(y>4))) or np.any(m&(y==o[:,None]+1)):
        raise ValueError("Invalid first destination")
    if np.any((m&(y>0)).sum(1)>1):raise ValueError("Multiple first events")
    # Cannot reopen a first-event risk set after a gap or a first event.
    ended=np.maximum.accumulate(~m | (m&(y>0)),axis=1)
    if np.any(m[:,1:]&ended[:,:-1]):raise ValueError("Risk set reopens after gap/event")
    if np.any(t["path_mask"]&((t["path_state"]<0)|(t["path_state"]>3))):
        raise ValueError("Unknown path used as a label")
    if np.any(t["endpoint_train_mask"]&((t["endpoint_y"]<0)|(t["endpoint_y"]>3))):
        raise ValueError("Invalid endpoint")
    return {"rows":len(o),"risk_hours":int(m.sum()),"first_events":int((m&(y>0)).sum()),
            "unknown_hours":int((~t["path_mask"]).sum())}

def load_targets(path,frame,database):
    t=load_v145(path,frame,database,SOURCE_TARGET_SEALS[database])
    if not np.array_equal(t["origin"],frame.current_state.to_numpy(int)):raise ValueError("Origin mismatch")
    validate(t);return t

def batch(t,ix,device):
    keys=("first_y","first_mask","path_state","path_mask","endpoint_y","endpoint_train_mask")
    return {k:torch.as_tensor(t[k][ix],device=device) for k in keys}

