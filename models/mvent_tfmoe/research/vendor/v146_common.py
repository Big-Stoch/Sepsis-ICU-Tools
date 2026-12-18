"""Shared numerical primitives; no datasets/targets opened at import."""
from pathlib import Path
import sys, hashlib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
import torch
torch.backends.mha.set_fastpath_enabled(False)
from torch import nn
from torch.nn import functional as F
from v145_process import safe_logsumexp
from v145_integrity import sha, read_json, write_json, seal, verify_seal, new_directory, require_source

INPUT_KEYS = {"sequence","static","current","dwell","event_tokens","event_active","action_tokens","action_active"}

def check_input(b):
    if set(b) != INPUT_KEYS:
        raise ValueError("Only target-free input keys are accepted")
    if b["sequence"].ndim != 3 or b["current"].ndim != 1:
        raise ValueError("Input shape")
    if torch.any((b["current"] < 0) | (b["current"] > 3)):
        raise ValueError("Invalid origin")
    if b["dwell"].shape != (len(b["current"]),3):
        raise ValueError("Dwell contract")

def state_digest(module):
    h=hashlib.sha256()
    for name,v in sorted(module.state_dict().items()):
        h.update(name.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def log_one_hot(x, n, dtype=torch.float64):
    p=F.one_hot(x,n).to(dtype)
    return torch.where(p.bool(), torch.zeros_like(p), torch.full_like(p,-torch.inf))

class SafeEncoder(nn.Module):
    """Keep the matched V143 backbone; handle fully empty token collections."""
    def __init__(self, seq_dim=308, static_dim=158, snapshot=False):
        super().__init__()
        from v143_model import Encoder
        self.base=Encoder(seq_dim,static_dim,3,snapshot,not snapshot)
    def forward(self,b):
        check_input(b)
        # A zero sentinel is an explicit no-evidence token, not a clinical event.
        q=dict(b)
        for prefix in ("event","action"):
            active=b[prefix+"_active"].bool()
            empty=~active.any(1)
            tok=b[prefix+"_tokens"].clone()
            tok[empty,0]=0
            active=active.clone();active[empty,0]=True
            q[prefix+"_tokens"]=tok;q[prefix+"_active"]=active
        return self.base(q)

class PairEvidence(nn.Module):
    """Shared origin/destination queries over already-visible event/feedback tokens."""
    def __init__(self, width=64):
        super().__init__()
        self.origin=nn.Embedding(4,width);self.destination=nn.Embedding(4,width)
        self.query=nn.Linear(width,width)
        self.event=nn.Linear(24,width);self.action=nn.Linear(35,width)
        self.attention=nn.MultiheadAttention(width,4,batch_first=True,dropout=0.)
        self.readout=nn.Sequential(nn.Linear(2*width,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,z,b):
        states=torch.arange(4,device=z.device)
        q=self.origin(states)[:,None]+self.destination(states)[None,:]
        q=q.reshape(1,16,-1)+self.query(z)[:,None]
        ev=self.event(b["event_tokens"]);ac=self.action(b["action_tokens"])
        tokens=torch.cat((ev,ac,torch.zeros_like(ev[:,:1])),1)
        valid=torch.cat((b["event_active"].bool(),b["action_active"].bool(),
                         torch.ones(len(z),1,device=z.device,dtype=torch.bool)),1)
        a=self.attention(q,tokens,tokens,key_padding_mask=~valid,need_weights=False)[0]
        return self.readout(torch.cat((q,a),-1)).reshape(-1,4,4)
