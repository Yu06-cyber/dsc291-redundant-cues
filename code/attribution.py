"""Seven feature attribution methods, written directly in PyTorch.

Every function explains the same scalar, the logit margin of class y over
the other class, and returns a non-negative N x 32 x 32 map (absolute values,
summed over the colour channels).
"""
import torch
import torch.nn.functional as F

from model import margin


def _grad(model, x, y):
    x = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(margin(model, x, y).sum(), x)
    return g


def _to_map(a):
    return a.abs().sum(dim=1)


def gradient(model, x, y):
    return _to_map(_grad(model, x, y))


def smoothgrad(model, x, y, n=25, sigma=0.15, seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = torch.zeros_like(x)
    for _ in range(n):
        noise = torch.randn(x.shape, generator=gen).to(x.device) * sigma
        total += _grad(model, x + noise, y)
    return _to_map(total / n)


def grad_x_input(model, x, y):
    return _to_map(_grad(model, x, y) * x)


def integrated_gradients(model, x, y, steps=32):
    """Integrated Gradients with an all-black baseline (midpoint rule)."""
    total = torch.zeros_like(x)
    for k in range(steps):
        total += _grad(model, x * ((k + 0.5) / steps), y)
    return _to_map(x * total / steps)


def expected_gradients(model, x, y, background, n=16, seed=0):
    """GradientSHAP / expected gradients with baselines drawn from `background`."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    total = torch.zeros_like(x)
    for _ in range(n):
        idx = torch.randint(0, background.shape[0], (x.shape[0],), generator=gen).to(x.device)
        base = background[idx]
        alpha = torch.rand(x.shape[0], 1, 1, 1, generator=gen).to(x.device)
        total += (x - base) * _grad(model, base + alpha * (x - base), y)
    return _to_map(total / n)


def grad_cam(model, x, y):
    """Grad-CAM on the last 8 x 8 feature map, upsampled to the input size."""
    feats = model.features(x)
    z = model.head(feats)
    m = z.gather(1, y[:, None]).squeeze(1) - z.gather(1, (1 - y)[:, None]).squeeze(1)
    (g,) = torch.autograd.grad(m.sum(), feats)
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * feats).sum(dim=1, keepdim=True))
    return F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1).detach()


@torch.no_grad()
def occlusion(model, x, y, patch=4, fill=0.5):
    """Change in the margin when a patch is replaced by mid-grey."""
    base = margin(model, x, y)
    out = torch.zeros(x.shape[0], x.shape[2], x.shape[3], device=x.device)
    for r in range(0, x.shape[2], patch):
        for c in range(0, x.shape[3], patch):
            xo = x.clone()
            xo[:, :, r:r + patch, c:c + patch] = fill
            out[:, r:r + patch, c:c + patch] = (base - margin(model, xo, y)).abs()[:, None, None]
    return out


METHODS = ["Gradient", "SmoothGrad", "Grad x Input", "Integrated Gradients",
           "GradientSHAP", "Grad-CAM", "Occlusion"]


def all_attributions(model, x, y, background, seed=0):
    """Return {method name: N x 32 x 32 map} for a batch of inputs."""
    return {
        "Gradient": gradient(model, x, y),
        "SmoothGrad": smoothgrad(model, x, y, seed=seed),
        "Grad x Input": grad_x_input(model, x, y),
        "Integrated Gradients": integrated_gradients(model, x, y),
        "GradientSHAP": expected_gradients(model, x, y, background, seed=seed),
        "Grad-CAM": grad_cam(model, x, y),
        "Occlusion": occlusion(model, x, y),
    }
