"""Separate likelihoods over a strictly observed first-event risk set."""
import numpy as np
import torch

def validate_first(t):
    y, mask = np.asarray(t["first_y"]), np.asarray(t["first_mask"], bool)
    origin = np.asarray(t["origin"])
    if y.shape != mask.shape or y.ndim != 2 or y.shape[1] != 24:
        raise ValueError("First-event shape")
    if not np.isin(y[mask], range(5)).all():
        raise ValueError("Unknown observed label")
    event = mask & (y > 0)
    if np.any(event.sum(1) > 1) or np.any(event & (y == origin[:, None] + 1)):
        raise ValueError("Repeated first event or self destination")
    if np.any(mask[:, 1:] & ~mask[:, :-1]):
        raise ValueError("Risk set reopened across unknown")
    if np.any((np.cumsum(event, 1) - event) & mask):
        raise ValueError("Supervision after first event")
    return {"windows": len(y), "observed_hours": int(mask.sum()), "events": int(event.sum())}

def terms(out, t, kind):
    y, mask = t["first_y"].long(), t["first_mask"].bool()
    event = mask & (y > 0)
    if kind == "time":
        nll = -torch.where(event, out["log_event"], out["log_stay"])
        return nll[mask].sum(), mask.sum()
    if kind == "destination":
        # Index only real events: no 0 * -inf and no unknown/self pseudo-target.
        at, hour = torch.where(event)
        return -out["log_destination"][at, hour, y[at, hour] - 1].sum(), event.sum()
    raise ValueError(kind)

def denominators(t, ix, name):
    if len(ix) == 0:
        raise ValueError("Empty role: " + name)
    y, m = t["first_y"][ix], t["first_mask"][ix].astype(bool)
    values = {"time": float(m.sum() / len(ix)), "destination": float((m & (y > 0)).sum() / len(ix))}
    if min(values.values()) <= 0:
        raise ValueError("No observed hours/events in " + name)
    return values

def loss(out, t, kind, per_window):
    total, _ = terms(out, t, kind)
    if per_window <= 0:
        raise ValueError("Role denominator")
    return total / len(t["first_y"]) / per_window

def target_batch(t, ix, device):
    return {k: torch.as_tensor(t[k][ix], device=device) for k in ("first_y", "first_mask")}

