"""Differentiable cyclic discrete semi-Markov forward algorithm.

State = support (4) x documentary dwell lower bound (0..cap) x left-censored flag.
One transition per hourly interval is a resolution assumption, not minute-level
clinical truth. Cap is a >=cap bin. A jump resets age to zero and censor flag to
false. Staying increments the bound and preserves censor status.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

def initial_mass(origin, dwell, cap):
    if dwell.ndim!=2 or dwell.shape[1]!=3 or cap<1:
        raise ValueError("Initial dwell contract")
    lower=torch.expm1(dwell[:,0]).round().long().clamp(0,cap)
    censored=dwell[:,2].round().long()
    if torch.any((origin<0)|(origin>3)) or torch.any((censored<0)|(censored>1)):
        raise ValueError("Invalid state/censor flag")
    age=F.one_hot(lower,cap+1).to(dwell.dtype)
    return (F.one_hot(origin,4).to(dwell.dtype)[:,:,None,None]*
            age[:,None,:,None]*F.one_hot(censored,2).to(dwell.dtype)[:,None,None,:])

def step(mass,kernel):
    """kernel[B,from,age,censor,to], mass[B,from,age,censor]."""
    k=kernel.shape[1]; ages=mass.shape[2]
    eye=torch.eye(k,device=mass.device,dtype=mass.dtype)[None,:,None,None,:]
    stay=mass*(kernel*eye).sum(-1)
    shift=torch.cat((torch.zeros_like(stay[:,:,:1]),stay[:,:,:-2],
                     stay[:,:,-2:-1]+stay[:,:,-1:]),2)
    jumps=(mass[...,None]*kernel*(1-eye)).sum((1,2,3))
    return shift+F.pad(jumps[:,:,None,None],(0,1,0,ages-1))

def forecast(kernel,init,origin):
    """No targets, future physiology, or posterior teacher forcing accepted."""
    mass=init
    never_left=init
    never_returned=init
    not_sustained=init
    B,H=kernel.shape[:2]
    device=kernel.device
    own=F.one_hot(origin,4).to(kernel.dtype)
    eye=torch.eye(4,device=device,dtype=kernel.dtype)[None,:,None,None,:]
    from_nonorigin=1-own[:,:,None,None,None]
    return_filter=1-from_nonorigin*own[:,None,None,None,:]
    ages=torch.arange(init.shape[2],device=device)
    achieved=((1-own)[:,:,None,None]*(ages>=4)[None,None,:,None]).bool()
    first_cumulative=torch.zeros(B,4,device=device,dtype=kernel.dtype)
    paths=[]; firsts=[]; survivals=[]; first_mass=[]; returns=[]; sustained=[]
    for h in range(H):
        K=kernel[:,h]
        hit=(never_left[...,None]*K*(1-eye)).sum((1,2,3))
        first_cumulative=first_cumulative+hit
        never_left=step(never_left,K*eye)  # sub-probability of zero departures
        mass=step(mass,K)
        never_returned=step(never_returned,K*return_filter)
        not_sustained=step(not_sustained,K).masked_fill(achieved,0.)
        paths.append(mass.sum((2,3)))
        firsts.append(first_cumulative)
        first_mass.append(hit)
        survivals.append(never_left.sum((1,2,3)))
        returns.append(1-never_returned.sum((1,2,3)))
        sustained.append(1-not_sustained.sum((1,2,3)))
    path_p=torch.stack(paths,1)
    first_p=torch.stack(firsts,1)
    return {
        "path_p":path_p,"p4":path_p[:,-1],
        "first_destination_cumulative":first_p,
        "first_event_mass":torch.stack(first_mass,1),
        "survival":torch.stack(survivals,1),
        "risk_first":first_p.sum(-1),
        "risk_return_completed":torch.stack(returns,1),
        "risk_sustained4_completed":torch.stack(sustained,1),
    }

def safe_logsumexp(x,dim,keepdim=False):
    """Exact -inf for unreachable cells, zero gradient for empty reductions.

    Mask BEFORE logsumexp: masking its output cannot repair NaN backward.
    """
    reachable=torch.isfinite(x).any(dim=dim,keepdim=True)
    safe=torch.where(reachable,x,torch.zeros_like(x))
    result=torch.logsumexp(safe,dim=dim,keepdim=True)
    result=torch.where(reachable,result,torch.full_like(result,-torch.inf))
    if not keepdim:
        dims=(dim,) if isinstance(dim,int) else dim
        for axis in sorted((d%x.ndim for d in dims),reverse=True):result=result.squeeze(axis)
    return result

def log_mass(mass):
    return torch.where(mass>0,mass.clamp_min(torch.finfo(mass.dtype).tiny).log(),
                       torch.full_like(mass,-torch.inf))

def log_step(mass,kernel):
    """Same transition/dwell operator as step, with exact reachability."""
    eye=torch.eye(4,device=mass.device,dtype=torch.bool)[None,:,None,None,:]
    stay=mass+safe_logsumexp(kernel.masked_fill(~eye,-torch.inf),-1)
    cap=safe_logsumexp(torch.stack((stay[:,:,-2:-1],stay[:,:,-1:]),-1),-1)
    shifted=torch.cat((torch.full_like(stay[:,:,:1],-torch.inf),stay[:,:,:-2],cap),2)
    jumps=safe_logsumexp((mass[...,None]+kernel).masked_fill(eye,-torch.inf),(1,2,3))
    jump_grid=F.pad(jumps[:,:,None,None],(0,1,0,mass.shape[2]-1),value=-torch.inf)
    return safe_logsumexp(torch.stack((shifted,jump_grid),-1),-1)

def log_occupancy(log_kernel,init):
    mass=log_mass(init);values=[]
    for h in range(log_kernel.shape[1]):
        mass=log_step(mass,log_kernel[:,h])
        values.append(safe_logsumexp(mass,(2,3)))
    return torch.stack(values,1)

def observed_path_nll(kernel,init,states,mask,*,log_kernel=None):
    """Marginal likelihood of observed states across unknown gaps.

Unknown has emission 1 for every state: integrate all latent possibilities.
After-gap observations may constrain occupancy, but never label the gap stable
or provide an exact time/dwell onset. Conditional filtering is training-only.
"""
    if states.shape!=mask.shape or states.shape!=kernel.shape[:2]:
        raise ValueError("Observation shape")
    if torch.any(mask&((states<0)|(states>3))):
        raise ValueError("Unknown/invalid label used as observation")
    # Probability input remains available for deterministic verification only.
    # Formal model losses ALWAYS pass the stable log kernel, never log(exp(x)).
    lk=log_mass(kernel) if log_kernel is None else log_kernel
    mass=log_mass(init)
    log_likelihood=torch.zeros(len(init),device=init.device,dtype=init.dtype)
    classes=torch.arange(4,device=kernel.device)[None,:,None,None]
    for h in range(kernel.shape[1]):
        mass=log_step(mass,lk[:,h])
        emission=(classes==states[:,h,None,None,None])|~mask[:,h,None,None,None]
        constrained=mass.masked_fill(~emission,-torch.inf)
        log_prob=safe_logsumexp(constrained,(1,2,3))
        if torch.any(~torch.isfinite(log_prob)):
            raise FloatingPointError("Observed path has zero/nonfinite probability")
        log_likelihood=log_likelihood+torch.where(mask[:,h],log_prob,torch.zeros_like(log_prob))
        mass=constrained-log_prob[:,None,None,None]
    return -log_likelihood

class KernelHead(nn.Module):
    """Low-rank clinical x future-hour x duration interactions for all12 edges."""
    def __init__(self,latent=64,horizon=24,cap=72,rank=8):
        super().__init__()
        self.horizon=horizon; self.cap=cap; self.rank=rank
        self.clinical=nn.Linear(latent,4*5*rank)
        # Known future clock and latent dwell only, never future measurements.
        h,d,c=torch.meshgrid(torch.arange(1,horizon+1),torch.arange(cap+1),
                             torch.arange(2),indexing="ij")
        grid=torch.stack((h/horizon,torch.log1p(d.float())/torch.log(torch.tensor(float(cap+1))),
                          (d==cap).float(),c.float(),torch.ones_like(c).float()),-1)
        self.register_buffer("grid",grid)
        self.basis=nn.Sequential(nn.Linear(5,16),nn.Tanh(),nn.Linear(16,rank))
        self.bias=nn.Parameter(torch.zeros(4,5))
        # Fixed initialization only, not a class prevalence fit.
        with torch.no_grad():self.bias[:,0]=-3.
        nn.init.normal_(self.clinical.weight,std=.01)
        nn.init.zeros_(self.clinical.bias)

    def forward(self,z):
        coeff=self.clinical(z).reshape(-1,4,5,self.rank)
        basis=self.basis(self.grid)
        return torch.einsum("bsor,tdcr->btsdco",coeff,basis)+self.bias[None,None,:,None,None,:]

def transition_log_probabilities(raw,calibration=None):
    # Calibrate the transition kernel, then derive ALL probabilities again.
    # Never independently calibrate first departure and H24 distributions.
    if calibration is None:
        te=td=raw.new_tensor(1.);bias=raw.new_tensor(0.)
    else:
        te=calibration.event_temperature
        td=calibration.destination_temperature
        bias=calibration.event_bias
    raw=raw.double()
    event_logit=raw[...,0]/te+bias
    eye=torch.eye(4,device=raw.device,dtype=torch.bool)[None,None,:,None,None,:]
    dest=F.log_softmax((raw[...,1:]/td).masked_fill(eye,-torch.inf),-1)
    return torch.where(eye,F.logsigmoid(-event_logit)[...,None],
                       F.logsigmoid(event_logit)[...,None]+dest)

def transition_probabilities(raw,calibration=None):
    return transition_log_probabilities(raw,calibration).exp()

class KernelCalibration(nn.Module):
    """Three global shrinkage parameters, constrained and shared by all states."""
    def __init__(self):
        super().__init__()
        self.event_log_temperature=nn.Parameter(torch.zeros(()))
        self.destination_log_temperature=nn.Parameter(torch.zeros(()))
        self.event_bias_raw=nn.Parameter(torch.zeros(()))
    @property
    def event_temperature(self):return torch.exp(1.5*torch.tanh(self.event_log_temperature))
    @property
    def destination_temperature(self):return torch.exp(1.5*torch.tanh(self.destination_log_temperature))
    @property
    def event_bias(self):return 2*torch.tanh(self.event_bias_raw)
    def penalty(self):
        return .01*sum(p.square() for p in self.parameters())
