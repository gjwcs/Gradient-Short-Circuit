# Gradient Short-Circuit: Efficient Out-of-Distribution Detection via Feature Intervention

Jiawei Gu, Ziyue Qiao, Zechao Li · ICCV 2025 · [Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Gu_Gradient_Short-Circuit_Efficient_Out-of-Distribution_Detection_via_Feature_Intervention_ICCV_2025_paper.html) · [arXiv](https://arxiv.org/abs/2507.01417)

Around an in-distribution (ID) sample, the gradients that would raise its predicted logit point in a consistent direction; around an out-of-distribution (OOD) sample they are large and conflicting, because the OOD input reaches a high logit through a few accidental feature coordinates. **Gradient Short-Circuit (GSC)** cuts exactly those coordinates at inference time (the top 5% by |∇<sub>F</sub>[y]<sub>c</sub>| by default) and estimates the new logits with a local first-order approximation, so it needs no retraining and no second forward pass. The OOD score is the energy of the corrected logits.

This repository provides a concise implementation of the method. The detailed version with the full experimental code will be released later.

## Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.0 (uses `torch.func.jvp`)
- NumPy (demo only)

```bash
pip install -r requirements.txt
```

## Quick start

```bash
python demo.py
```

The demo builds synthetic penultimate features where OOD samples get a high logit from a few large coordinates, and prints AUROC / FPR95 of the energy score with and without GSC, for both the first-order update and the exact second pass.

## Usage with a trained classifier

```python
import torch, torchvision
from gsc import gsc_score

model = torchvision.models.resnet50(weights="IMAGENET1K_V2").eval()
backbone = torch.nn.Sequential(*list(model.children())[:-1], torch.nn.Flatten())  # f_{<=L}
head = model.fc                                                                 # f_{>L}

with torch.no_grad():
    F = backbone(images)                          # (B, 2048) penultimate features
score = gsc_score(F, head, ratio=0.05, mode="zero")  # larger = more in-distribution
is_id = score > tau                               # tau: e.g. the 5th percentile of ID validation scores
```

For ViT / Swin, use the final encoder output as `F` and the classification head as `head`.

## API

| Function | Description |
|---|---|
| `gsc_score(F, head, ratio=0.05, mode="zero", approx=True)` | energy of the short-circuited logits (Algorithm 1) |
| `gsc_logits(F, head, ...)` | returns `(y, y_prime)`, the original and short-circuited logits |
| `short_circuit(F, g, ratio, mode, alpha)` | the three short-circuit rules: `zero` (default), `small`, `orth` (Sec. 3.2) |
| `energy(logits)` | `logsumexp` energy score |

`approx=True` applies the first-order update y′ ≈ y + (∇<sub>F</sub>y)<sup>⊤</sup>ΔF (Eq. 6) as one Jacobian-vector product through the head; `approx=False` recomputes the head on the modified feature.

## Citation

```bibtex
@inproceedings{gu2025gradient,
  title     = {Gradient Short-Circuit: Efficient Out-of-Distribution Detection via Feature Intervention},
  author    = {Gu, Jiawei and Qiao, Ziyue and Li, Zechao},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {457--466},
  year      = {2025}
}
```

## Contact

Jiawei Gu · gjwcs@outlook.com
