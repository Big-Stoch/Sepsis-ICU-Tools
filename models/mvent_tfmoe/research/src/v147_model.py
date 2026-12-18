"""First departure time and competing destination, with protected time learning."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
from v146_common import SafeEncoder, PairEvidence, check_input, state_digest
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("DURATION", "SNAPSHOT", "TEMPORAL")

def design(b, horizon):
    """State interactions with observed dwell lower bound, unit age and onset unknown."""
    check_input(b)
    clock = torch.arange(1, horizon + 1, device=b["current"].device, dtype=b["dwell"].dtype) / horizon
    basic = torch.cat((torch.ones_like(b["dwell"][:, :1]), b["dwell"]), 1)
    x = torch.cat((basic[:, None].expand(-1, horizon, -1),
                   clock[None, :, None].expand(len(basic), -1, -1),
                   clock.square()[None, :, None].expand(len(basic), -1, -1)), -1)
    origin = F.one_hot(b["current"], 4).to(x.dtype)
    return (x[:, :, None, :] * origin[:, None, :, None]).flatten(2), clock

class TimeCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_value = nn.Parameter(torch.zeros(2))
        self.origin_value = nn.Parameter(torch.zeros(4, 2))
    def forward(self, logit, origin):
        v = self.global_value + self.origin_value[origin] - self.origin_value.mean(0)
        temp = (1.5 * v[:, 0].tanh()).exp()
        bias = 2 * v[:, 1].tanh()
        return logit.double() / temp[:, None].double() + bias[:, None].double()
    def penalty(self):
        return .01 * self.global_value.square().mean() + .1 * self.origin_value.square().mean()

class DestinationCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_value = nn.Parameter(torch.zeros(()))
        self.origin_value = nn.Parameter(torch.zeros(4))
    def forward(self, logits, origin):
        v = self.global_value + self.origin_value[origin] - self.origin_value.mean()
        return logits.double() / (1.5 * v.tanh()).exp()[:, None, None].double()
    def penalty(self):
        return .01 * self.global_value.square() + .1 * self.origin_value.square().mean()

class TimeModule(nn.Module):
    def __init__(self, arm, seq_dim, static_dim, horizon):
        super().__init__()
        self.arm, self.horizon = arm, horizon
        self.simple = nn.Linear(24, 1)
        if arm != "DURATION":
            self.encoder = SafeEncoder(seq_dim, static_dim, arm == "SNAPSHOT")
            self.head = nn.Sequential(nn.Linear(66, 64), nn.GELU(), nn.Linear(64, 1))
        self.calibration = TimeCalibration()
    def forward(self, b, calibrated):
        x, clock = design(b, self.horizon)
        logits = self.simple(x).squeeze(-1)
        z = x.new_zeros((len(x), 64))
        if self.arm != "DURATION":
            z, _ = self.encoder(b)
            time = torch.stack((clock, clock.square()), -1)[None].expand(len(x), -1, -1)
            logits = logits + self.head(torch.cat((z[:, None].expand(-1, self.horizon, -1), time), -1)).squeeze(-1)
        return (self.calibration(logits, b["current"]) if calibrated else logits.double()), z

class DestinationModule(nn.Module):
    def __init__(self, arm, seq_dim, static_dim, horizon):
        super().__init__()
        self.arm, self.horizon = arm, horizon
        self.simple = nn.Linear(24, 4)
        if arm != "DURATION":
            self.encoder = SafeEncoder(seq_dim, static_dim, arm == "SNAPSHOT")
            self.head = nn.Sequential(nn.Linear(152, 64), nn.GELU(), nn.Linear(64, 4))
        if arm == "TEMPORAL":
            self.evidence = PairEvidence()
        self.calibration = DestinationCalibration()
    def forward(self, b, time_z, calibrated):
        x, _ = design(b, self.horizon)
        logits = self.simple(x)
        if self.arm != "DURATION":
            z, _ = self.encoder(b)
            features = torch.cat((x, z[:, None].expand(-1, self.horizon, -1),
                                  time_z.detach()[:, None].expand(-1, self.horizon, -1)), -1)
            logits = logits + self.head(features)
            if self.arm == "TEMPORAL":
                pair = self.evidence(z, b)
                logits = logits + pair[torch.arange(len(z), device=z.device), b["current"]][:, None]
        if calibrated:
            logits = self.calibration(logits, b["current"])
        return logits.double().masked_fill(F.one_hot(b["current"], 4).bool()[:, None], -torch.inf)

def distribution(event_logits, destination_logits):
    ls = F.logsigmoid(-event_logits.double())
    le = F.logsigmoid(event_logits.double())
    log_q = F.log_softmax(destination_logits.double(), -1)
    log_s = ls.cumsum(1)
    before = torch.cat((torch.zeros_like(log_s[:, :1]), log_s[:, :-1]), 1)
    log_mass = before[:, :, None] + le[:, :, None] + log_q
    mass = log_mass.exp()
    return dict(log_stay=ls, log_event=le, log_destination=log_q,
                log_survival=log_s, first_mass=mass, survival=log_s.exp(),
                risk_first=-torch.expm1(log_s), destination_cumulative=mass.cumsum(1))

class FirstTransitionModel(nn.Module):
    def __init__(self, arm="TEMPORAL", seq_dim=308, static_dim=158, horizon=24):
        super().__init__()
        if arm not in ARMS or horizon != 24:
            raise ValueError("Unregistered arm/horizon")
        self.config = dict(arm=arm, seq_dim=seq_dim, static_dim=static_dim, horizon=horizon)
        self.time = TimeModule(arm, seq_dim, static_dim, horizon)
        self.destination = DestinationModule(arm, seq_dim, static_dim, horizon)
        self.set_stage("locked")
    def set_stage(self, stage):
        if stage not in ("time", "time_calibration", "destination", "destination_calibration", "locked"):
            raise ValueError(stage)
        self.stage = stage
        for p in self.parameters():
            p.requires_grad_(False)
            p.grad = None
        if stage != "locked":
            part = self.time if stage.startswith("time") else self.destination
            selected = part.calibration if stage.endswith("calibration") else part
            for name, p in selected.named_parameters():
                if stage.endswith("calibration") or not name.startswith("calibration."):
                    p.requires_grad_(True)
        self.train(False)
    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "stage", "locked") != "time":
            self.time.eval()
        if getattr(self, "stage", "locked") != "destination":
            self.destination.eval()
        return self
    def initialize_destination(self):
        if self.config["arm"] != "DURATION":
            self.destination.encoder.load_state_dict(self.time.encoder.state_dict())
    def forward(self, b, calibrated=True):
        # Frozen time outputs have no destination-task gradient path.
        if self.stage == "time" or self.stage == "time_calibration":
            event, z = self.time(b, calibrated)
        else:
            with torch.no_grad():
                event, z = self.time(b, calibrated)
        dest = self.destination(b, z.detach(), calibrated)
        return distribution(event, dest)

