"""Source-only alarm thresholds; no cohort-dependent decision at inference."""
from v146_common import *
import numpy as np
def fit_thresholds(risk,t,ix,database):
    require_source(database)
    risk=np.asarray(risk,float)
    y=t["first_y"][ix];m=t["first_mask"][ix].astype(bool)
    positive=(m&(y>0)).any(1);negative=m.all(1)&~positive
    values=risk[negative]
    if len(values)<40:raise ValueError("Insufficient calibration negatives")
    if not np.isfinite(risk).all() or np.any((risk<0)|(risk>1)):raise ValueError("Risk range")
    result={}
    order=np.sort(values)[::-1]
    for budget in (.01,.025,.05):
        allowed=int(np.floor(budget*len(values)))
        threshold=float(np.nextafter(order[allowed],np.inf))
        result[str(budget)]=dict(threshold=threshold,cal_negative_n=int(len(values)),
                                cal_realized_FPR=float((values>=threshold).mean()))
    return dict(source="mimic",role="cal",first_event_thresholds=result,
                four_class_policy="argmax; no global P0/F1 gate")

