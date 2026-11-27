"""Gradient Short-Circuit (GSC) for post-hoc out-of-distribution detection.

Gu, Qiao, Li. "Gradient Short-Circuit: Efficient Out-of-Distribution Detection via
Feature Intervention." ICCV 2025.

A classifier is split into a feature extractor f_{<=L} and a head f_{>L}:
    F = f_{<=L}(x),   y = f_{>L}(F)                                         (Eq. 1)
GSC takes the gradient of the predicted logit with respect to the feature,
    c = argmax_j [y]_j,   g = grad_F [y]_c                                  (Eq. 2-3)
short-circuits the coordinates with the largest |g_i|, and estimates the new logits
with a local first-order expansion instead of a second forward pass,
    y' ~= y + (grad_F y)^T dF,   dF = F' - F                                (Eq. 4, 6)
The OOD score is the energy log sum_j exp([y']_j); a sample is ID if the score > tau.
"""
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

Head = Callable[[Tensor], Tensor]


def topk_mask(g: Tensor, ratio: float) -> Tensor:
    """1 at the ceil(ratio * d) coordinates with the largest |g_i| of each sample, 0 elsewhere."""
    d = g.shape[1]
    k = max(1, int(round(ratio * d)))
    idx = g.abs().topk(k, dim=1).indices
    return torch.zeros_like(g).scatter_(1, idx, 1.0)


def short_circuit(F: Tensor, g: Tensor, ratio: float = 0.05, mode: str = "zero",
                  alpha: float = 0.1) -> Tensor:
    """Return F' after short-circuiting the most gradient-sensitive coordinates (Sec. 3.2.2).

    zero  : F' = F * (1 - m)                  (default in the paper, top 5%)
    small : F' = F - alpha * sign(g) * m
    orth  : F' = F - <F, g_hat> g_hat         (removes the component along the gradient)
    where m marks the top-`ratio` coordinates by |g_i|.
    """
    if mode == "orth":
        g_hat = g / g.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return F - (F * g_hat).sum(dim=1, keepdim=True) * g_hat
    m = topk_mask(g, ratio)
    if mode == "zero":
        return F * (1.0 - m)
    if mode == "small":
        return F - alpha * torch.sign(g) * m
    raise ValueError(f"unknown mode {mode!r}; use 'zero', 'small' or 'orth'")


def energy(logits: Tensor) -> Tensor:
    """Energy score log sum_j exp(y_j); larger means more in-distribution."""
    return torch.logsumexp(logits, dim=1)


def gsc_logits(F: Tensor, head: Head, ratio: float = 0.05, mode: str = "zero",
               alpha: float = 0.1, approx: bool = True) -> tuple[Tensor, Tensor]:
    """Logits after the gradient short-circuit.

    Args:
        F: features from the penultimate layer (or the final encoder output for ViT/Swin), shape (B, d).
        head: the remaining part of the network, f_{>L}, mapping (B, d) -> (B, K).
        ratio: fraction of coordinates to short-circuit (0.05 in the paper).
        mode: 'zero' | 'small' | 'orth'.
        approx: True uses the first-order update (Eq. 6, one forward-mode pass through the head);
            False recomputes the head on F' (the exact but costlier second forward pass).
    Returns:
        (y, y_prime): original and short-circuited logits, both (B, K).
    """
    F = F.detach().requires_grad_(True)
    y = head(F)
    c = y.argmax(dim=1)
    g, = torch.autograd.grad(y.gather(1, c[:, None]).sum(), F)
    with torch.no_grad():
        F_new = short_circuit(F, g, ratio, mode, alpha)
    dF = (F_new - F).detach()
    if approx:
        # first-order term (grad_F y)^T dF as a Jacobian-vector product: no second forward pass
        _, jvp = torch.func.jvp(head, (F.detach(),), (dF,))
        y_prime = y.detach() + jvp
    else:
        with torch.no_grad():
            y_prime = head(F_new)
    return y.detach(), y_prime.detach()


def gsc_score(F: Tensor, head: Head, **kwargs) -> Tensor:
    """Energy of the short-circuited logits; ID if gsc_score > tau (Algorithm 1)."""
    _, y_prime = gsc_logits(F, head, **kwargs)
    return energy(y_prime)


__all__ = ["topk_mask", "short_circuit", "energy", "gsc_logits", "gsc_score"]
