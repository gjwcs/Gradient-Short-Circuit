"""Toy example of Gradient Short-Circuit on synthetic penultimate features (CPU, no downloads).

ID features spread their evidence over many coordinates; OOD features reach a high logit
through a few large, "accidental" coordinates. GSC cuts the most gradient-sensitive
coordinates and compares the energy score before and after.
"""
import numpy as np
import torch
from torch import nn

from gsc import energy, gsc_logits

torch.manual_seed(0)
d, K, n = 128, 10, 2000

# a linear head f_{>L} with class prototypes
W = torch.randn(K, d) / d ** 0.5
head = nn.Linear(d, K)
with torch.no_grad():
    head.weight.copy_(W)
    head.bias.zero_()

# ID: prototype of the class plus noise, evidence spread over all coordinates
labels = torch.randint(0, K, (n,))
F_id = 3.0 * W[labels] * d ** 0.5 / 4 + 0.5 * torch.randn(n, d)
# OOD: noise plus a few large coordinates aligned with one class weight
F_ood = 0.5 * torch.randn(n, d)
spike_cls = torch.randint(0, K, (n,))
top = W[spike_cls].abs().topk(4, dim=1).indices
F_ood.scatter_(1, top, 6.0 * torch.sign(W[spike_cls].gather(1, top)))


def auroc(s_id: np.ndarray, s_ood: np.ndarray) -> float:
    s = np.concatenate([s_id, s_ood])
    r = s.argsort().argsort() + 1
    return float((r[: len(s_id)].sum() - len(s_id) * (len(s_id) + 1) / 2) / (len(s_id) * len(s_ood)))


def fpr95(s_id: np.ndarray, s_ood: np.ndarray) -> float:
    tau = np.percentile(s_id, 5)  # 95% of ID samples are kept above tau
    return float((s_ood >= tau).mean())


for name, approx in [("first-order (default)", True), ("exact second pass", False)]:
    y_id, yp_id = gsc_logits(F_id, head, ratio=0.05, approx=approx)
    y_ood, yp_ood = gsc_logits(F_ood, head, ratio=0.05, approx=approx)
    e0 = energy(y_id).numpy(), energy(y_ood).numpy()
    e1 = energy(yp_id).numpy(), energy(yp_ood).numpy()
    print(f"[{name}]")
    print(f"  energy      AUROC {auroc(*e0):.3f}  FPR95 {fpr95(*e0):.3f}")
    print(f"  energy+GSC  AUROC {auroc(*e1):.3f}  FPR95 {fpr95(*e1):.3f}")
