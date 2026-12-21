"""Fixed, geometry-preserving action bank; parameters are additional severity."""
import torch
import torch.nn.functional as F

FAMILIES = ('rgb_exposure', 'rgb_noise', 'rgb_blur',
            'thermal_contrast', 'thermal_clip', 'thermal_pixels')

def intervene(x, family, severity):
    a = float(severity)
    if not 0 <= a <= 1:
        raise ValueError('Severity outside [0,1]')
    if a == 0:
        return x.clone()
    if family == 0:
        y = x * (1 - 0.7 * a)
    elif family == 1:
        noise = torch.randn_like(x)
        noise = noise / noise.std().clamp_min(1e-6)
        y = x + noise * x.std().clamp_min(1e-6) * (0.15 * a)
    elif family == 2:
        y = (1-a) * x + a * F.avg_pool2d(x[None], 5, 1, 2)[0]
    elif family == 3:
        mean = x.mean((-2, -1), keepdim=True)
        y = mean + (x - mean) * (1 - 0.8*a)
    elif family == 4:
        y = x.clamp(0.2*a, 1-0.2*a)
    elif family == 5:
        mask = torch.rand_like(x[:1]) < 0.02*a
        value = (torch.rand_like(x[:1]) > 0.5).to(x.dtype)
        y = torch.where(mask, value, x)
    else:
        raise ValueError(family)
    return y.clamp(0, 1)

def paired_arms(rgb, thermal, k, j, a, b):
    # Reuse exact stochastic tensors for single and joint arms.
    rr, tt = intervene(rgb, k, a), intervene(thermal, j, b)
    return ((rgb, thermal), (rr, thermal), (rgb, tt), (rr, tt))
