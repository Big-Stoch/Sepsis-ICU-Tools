"""Pinned V143 input adapter, with explicit V145 snapshot mapping and guard."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"vendor"))
import numpy as np
from v143_inputs import Inputs as LegacyInputs
from v145_model import INPUT_KEYS
from v145_integrity import verify_seal

INPUT_SEAL="f9fefb82f909e8d616b933dc0af2a939c73ffc403eca0c15295928141142c584"

class Inputs(LegacyInputs):
    def __init__(self,directory):
        directory=Path(directory)
        if directory.name not in ("mimic","eicu"):raise ValueError("Explicit database directory required")
        # Verify the complete portable bundle once; legacy vendor then cannot
        # silently accept a self-resealed replacement under an identical path.
        verify_seal(directory.parent,"INPUT.SEAL.json",INPUT_SEAL,
                    required=(directory.name+"/frame.parquet","INPUT_CONTRACT.json"))
        super().__init__(directory,verify=False)
        if self.frame.row_id.duplicated().any():raise ValueError("Duplicate inputs")
        if self.frame.groupby("patient_key").outer_fold.nunique().max()!=1:raise ValueError("Patient split")

    def numpy_batch(self,ix,stats,arm,augment=False):
        # Avoid the old adapter silently treating an unknown new snapshot name
        # as a temporal model, which would make the ablation invalid.
        mapped="V144S_SNAPSHOT" if arm=="V145S_SNAPSHOT" else "V144B_ORIGIN"
        result=super().numpy_batch(ix,stats,mapped,augment)
        age=np.expm1(result["dwell"][:,0])
        unitage=(self.frame.cutoff_min.iloc[ix].to_numpy(float)-self.frame.physical_start_min.iloc[ix].to_numpy(float))/60
        if np.any(age>unitage+1e-4):raise ValueError("Dwell crosses physical-unit start")
        return {k:v for k,v in result.items() if k in INPUT_KEYS}
