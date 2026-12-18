"""Reuse the original patient roles exactly; never split by window."""
import hashlib
import numpy as np
from v145_integrity import require_source

def roles(frame,fold,database="mimic"):
    require_source(database)
    if fold not in (-1,0,1,2,3,4):raise ValueError("Fold")
    if not frame.outer_fold.isin(range(5)).all():raise ValueError("Source fold codes")
    if frame.groupby("patient_key").outer_fold.nunique().max()!=1:raise ValueError("Patient split")
    patient=frame.patient_key.astype(str).to_numpy()
    outer=frame.outer_fold.to_numpy(int)
    r=np.asarray([hashlib.sha256(("13205|"+p).encode()).digest()[0]%10 for p in patient])
    source=np.ones(len(frame),bool) if fold<0 else outer!=fold
    result={"fit":np.flatnonzero(source&(r>=2)),"stop":np.flatnonzero(source&(r==0)),
            "cal":np.flatnonzero(source&(r==1)),
            "held":np.flatnonzero(outer==fold) if fold>=0 else np.empty(0,int)}
    for name in ("fit","stop","cal"):
        if len(result[name])<100:raise ValueError("Too few "+name+" rows")
    for a in result:
        for b in result:
            if a!=b and set(patient[result[a]])&set(patient[result[b]]):
                raise ValueError("Patient role overlap")
    return result
