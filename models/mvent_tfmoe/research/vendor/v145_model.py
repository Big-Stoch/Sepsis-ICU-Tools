"""V145 A/B/S models. Predictions accept an explicit target-free allowlist."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"vendor"))
import torch
from torch import nn
# Use the regular attention path in both train/eval and CPU/GPU. In the pinned
# runtime, fused inference fastpath changes the free head's log probabilities
# by 1.8e-5 across devices; disabling it reduces this to <2e-7 without changing
# parameters, architecture, mathematical attention, or the replay tolerance.
torch.backends.mha.set_fastpath_enabled(False)
from v143_model import Encoder
from v145_process import KernelHead,KernelCalibration,initial_mass,transition_log_probabilities,forecast,log_occupancy

ARMS=("V145A_PATH","V145B_FREE","V145S_SNAPSHOT","V145D_DIRECT")
INPUT_KEYS={"sequence","static","current","dwell","event_tokens","event_active","action_tokens","action_active"}

class V145Model(nn.Module):
    def __init__(self,arm,seq_dim=308,static_dim=158,dwell_dim=3,cap=72,horizon=24):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm;self.cap=cap;self.horizon=horizon
        self.encoder=Encoder(seq_dim,static_dim,dwell_dim,arm==ARMS[2],arm!=ARMS[2])
        self.kernel_head=KernelHead(64,horizon,cap)
        self.calibration=KernelCalibration()
        self.calibration.requires_grad_(False)
        self.free_endpoint=nn.Linear(64,4) if arm==ARMS[1] else None
        # Control-only calibration; explicitly allowed to violate nesting.
        self.free_log_temperature=nn.Parameter(torch.zeros(()),requires_grad=False) if self.free_endpoint is not None else None

    def raw(self,b):
        if set(b)!=INPUT_KEYS:raise ValueError("Target-free model input allowlist differs")
        z,weights=self.encoder(b)
        return {"kernel_raw":self.kernel_head(z),
                "init":initial_mass(b["current"],b["dwell"],self.cap),
                "origin":b["current"],"weights":weights,
                **({"free_logits":self.free_endpoint(z)} if self.free_endpoint is not None else {})}

    def from_raw(self,r,calibrated=True):
        logK=transition_log_probabilities(r["kernel_raw"],self.calibration if calibrated else None)
        K=logK.exp()
        init=r["init"].to(K.dtype)
        o=forecast(K,init,r["origin"])
        o["log_path_p"]=log_occupancy(logK,init)
        o["log_p4"]=o["log_path_p"][:,-1]
        o["p4"]=o["log_p4"].exp()
        if self.free_endpoint is not None:
            o["path_p4"]=o["p4"]
            temp=torch.exp(1.5*torch.tanh(self.free_log_temperature)) if calibrated else 1.
            o["log_p4"]=(r["free_logits"].double()/temp).log_softmax(-1)
            o["p4"]=o["log_p4"].exp()
        o.update(kernel=K,log_kernel=logK,init=init,weights=r["weights"],origin=r["origin"])
        return o

    def forward(self,b,calibrated=True):
        return self.from_raw(self.raw(b),calibrated)

    def set_calibration_only(self):
        self.requires_grad_(False)
        self.calibration.requires_grad_(True)
        if self.free_log_temperature is not None:self.free_log_temperature.requires_grad_(True)
        self.eval()
