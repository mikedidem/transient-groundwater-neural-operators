"""Read-only gradient diagnostics for physics-informed training."""
import math
import torch

def objective_gradient_diagnostics(head_loss, physics_loss, weight, model):
    parameters = [p for p in model.parameters() if p.requires_grad]
    head = torch.autograd.grad(head_loss, parameters, retain_graph=True, allow_unused=True)
    physical = torch.autograd.grad(physics_loss, parameters, retain_graph=True, allow_unused=True)
    hh = head_loss.new_zeros(())
    pp = head_loss.new_zeros(())
    hp = head_loss.new_zeros(())
    for gh, gp in zip(head, physical):
        if gh is not None:
            hh = hh + gh.abs().square().sum()
        if gp is not None:
            pp = pp + gp.abs().square().sum()
        if gh is not None and gp is not None:
            hp = hp + (gh.conj() * gp).real.sum()
    hn, pn, dot = float(hh.detach().sqrt()), float(pp.detach().sqrt()), float(hp.detach())
    if not all(math.isfinite(v) for v in (hn, pn, dot)):
        raise FloatingPointError("Nonfinite separate objective gradient")
    return {"head_gradient_norm": hn, "physics_gradient_norm": pn,
            "weighted_physics_gradient_norm": abs(weight) * pn,
            "gradient_cosine": max(-1., min(1., dot / (hn * pn))) if hn > 0 and pn > 0 else None}
