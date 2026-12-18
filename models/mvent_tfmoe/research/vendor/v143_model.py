"""V143 finite comparison: shared reference, isolated course model, matched snapshot.

Only observations available at issue time enter this module. Auxiliary branches in
the course model receive a detached clinical representation and their own encoder.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("V143A_REFERENCE", "V143B_COURSE", "V143S_SNAPSHOT",
        "V143B_NO_FEEDBACK", "V143B_NO_COURSE", "V143B_NO_MASK_AUGMENT")
ROLE_NAMES = ("any", "sustained_legacy", "sustained_strict4h", "return8h", "rescue8h", "intermittent")


def mlp(n, out, hidden=128):
    return nn.Sequential(nn.Linear(n,hidden),nn.LayerNorm(hidden),nn.GELU(),nn.Dropout(.1),nn.Linear(hidden,out),nn.GELU())


class Encoder(nn.Module):
    def __init__(self, seq_dim, static_dim, dwell_dim, snapshot=False, feedback=False):
        super().__init__(); self.snapshot=snapshot; self.feedback=feedback
        self.proj=nn.Sequential(nn.Linear(seq_dim,64),nn.LayerNorm(64),nn.GELU())
        if not snapshot:
            self.gru=nn.GRU(64,64,batch_first=True)
            layer=nn.TransformerEncoderLayer(64,4,128,.05,activation="gelu",batch_first=True,norm_first=True)
            self.temporal=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
            self.event_embed=nn.Linear(24,64); self.event_attn=nn.MultiheadAttention(64,4,batch_first=True)
            if feedback:
                self.action_embed=nn.Linear(35,64); self.action_attn=nn.MultiheadAttention(64,4,batch_first=True)
        n=(64 if snapshot else 192+(64 if feedback else 0))+static_dim+dwell_dim+4
        self.combine=mlp(n,96,160)
        self.experts=nn.ModuleList([mlp(96,64,96) for _ in range(4)])
        self.gate=nn.Linear(96,4)

    def forward(self,b):
        if self.snapshot:
            parts=[self.proj(b["sequence"][:,-1])]
        else:
            z,_=self.gru(self.proj(b["sequence"])); z=self.temporal(z)
            query=z[:,-1:]; ev=self.event_embed(b["event_tokens"])
            course=self.event_attn(query,ev,ev,key_padding_mask=~b["event_active"],need_weights=False)[0][:,0]
            parts=[z[:,-1],z.mean(1),course]
            if self.feedback:
                ac=self.action_embed(b["action_tokens"])
                feedback=self.action_attn(query,ac,ac,key_padding_mask=~b["action_active"],need_weights=False)[0][:,0]
                parts.append(feedback)
        parts += [b["static"],b["dwell"],F.one_hot(b["current"],4).float()]
        h=self.combine(torch.cat(parts,1)); w=self.gate(h).softmax(1)
        return (torch.stack([e(h) for e in self.experts],1)*w[:,:,None]).sum(1),w


def coherent_reference(direction,destination,origin):
    """Exactly one probability distribution, with valid direction destinations."""
    states=torch.arange(4,device=origin.device)[None]
    down=states<origin[:,None]; up=states>origin[:,None]
    valid=torch.stack((torch.ones_like(origin,dtype=torch.bool),origin>0,origin<3),1)
    pd=direction.masked_fill(~valid,-1e4).softmax(1)
    p=F.one_hot(origin,4).float()*pd[:,0:1]
    for j,mask in ((1,down),(2,up)):
        conditional=destination.masked_fill(~mask,-1e4).softmax(1)*mask
        p=p+pd[:,j:j+1]*conditional
    return p.clamp_min(1e-8)


class V143Model(nn.Module):
    def __init__(self,arm,seq_dim,static_dim,dwell_dim=3):
        super().__init__()
        if arm not in ARMS: raise ValueError(arm)
        self.arm=arm; self.reference=arm==ARMS[0]; self.snapshot=arm==ARMS[2]
        self.base=Encoder(seq_dim,static_dim,dwell_dim,self.snapshot,self.reference)
        self.endpoint=nn.Linear(64,4)
        self.direction=nn.Linear(64,3); self.destination=nn.Linear(64,4)
        if not self.reference:
            self.process=Encoder(seq_dim,static_dim,dwell_dim,self.snapshot,not self.snapshot)
            self.process_join=mlp(128,64,96)
        self.role_heads=nn.Linear(64,len(ROLE_NAMES))
        # Per interval: no event, state0..state3, plus two reserved terminal slots.
        # Reliable comparable terminal-cause labels are unavailable this release;
        # terminal slots stay masked. Unit-end is explicitly administrative censoring.
        self.hazard=nn.Linear(64,3*7)
        self.fusion=nn.Linear(128,4)
        nn.init.zeros_(self.fusion.weight);nn.init.zeros_(self.fusion.bias)
        self.stage="reference" if self.reference else "base"

    def set_stage(self,stage):
        self.stage=stage
        for p in self.parameters(): p.requires_grad_(False)
        modules = ([self.base,self.direction,self.destination,self.role_heads] if stage=="reference" else
                   [self.base,self.endpoint] if stage=="base" else
                   [self.process,self.process_join,self.role_heads,self.hazard] if stage=="process" else
                   [self.fusion] if stage=="fusion" else [])
        for m in modules:
            for p in m.parameters():p.requires_grad_(True)

    def train(self,mode=True):
        super().train(mode)
        if mode and self.stage in ("process","fusion"): self.base.eval()
        if mode and self.stage=="fusion": self.process.eval();self.process_join.eval()
        return self

    def forward(self,b):
        z,w=self.base(b)
        if self.reference:
            d=self.direction(z);dest=self.destination(z)
            valid=torch.stack((torch.ones_like(b["current"],dtype=torch.bool),b["current"]>0,b["current"]<3),1)
            d=d.masked_fill(~valid,-1e4)
            p=coherent_reference(d,dest,b["current"])
            return {"endpoint_logits":p.log(),"p4":p,"roles":self.role_heads(z),
                    "direction":d,"destination":dest,"weights":w}
        base_logits=self.endpoint(z)
        zp,wp=self.process(b)
        process=self.process_join(torch.cat((z.detach(),zp),1))
        hazard=self.hazard(process).reshape(-1,3,7)
        mask=F.one_hot(b["current"]+1,7).bool()[:,None,:]
        mask=mask.expand(-1,3,-1).clone();mask[:,:,5:]=True
        hazard=hazard.masked_fill(mask,-1e4)
        delta=self.fusion(torch.cat((z.detach(),process.detach()),1))
        logits=base_logits if self.stage in ("base","process") else base_logits.detach()+delta
        return {"endpoint_logits":logits,"p4":logits.softmax(1),"roles":self.role_heads(process),
                "hazard":hazard,"weights":w,"process_weights":wp}


def gradient_check(seq_dim=308,static_dim=158,dwell_dim=3):
    torch.manual_seed(14307)
    b={"sequence":torch.randn(4,72,seq_dim),"static":torch.randn(4,static_dim),
       "dwell":torch.randn(4,dwell_dim),"current":torch.arange(4),
       "event_tokens":torch.randn(4,64,24),"event_active":torch.ones(4,64,dtype=torch.bool),
       "action_tokens":torch.randn(4,8,35),"action_active":torch.ones(4,8,dtype=torch.bool)}
    m=V143Model("V143B_COURSE",seq_dim,static_dim,dwell_dim);m.set_stage("process");m.train()
    o=m(b);(o["roles"].square().mean()+o["hazard"][:,:,0].square().mean()).backward()
    assert all(p.grad is None for p in m.base.parameters())
    assert all(p.grad is None for p in m.endpoint.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.process.parameters())
    for arm in ARMS:
        model=V143Model(arm,seq_dim,static_dim,dwell_dim).eval()
        with torch.no_grad():o=model(b)
        assert torch.isfinite(o["p4"]).all() and torch.allclose(o["p4"].sum(1),torch.ones(4),atol=1e-6)
    return {"status":"PASS","auxiliary_gradient_to_base":0,"arms":list(ARMS)}
