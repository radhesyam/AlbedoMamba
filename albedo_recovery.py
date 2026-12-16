import numpy as np
from scipy.ndimage import gaussian_filter

def recover_albedo(cube, sigma=5.0, eps=1e-6):
    """Retinex-style albedo estimate for an (H, W, Bands) cube.
    Model: I = albedo * shading, with shading smooth in space and shared by all bands."""
    cube = cube.astype(np.float32)
    cube = np.clip(cube - cube.min(axis=(0, 1), keepdims=True), 0, None)
    brightness = cube.mean(axis=2)
    shading = gaussian_filter(brightness, sigma)
    shading /= shading.mean() + eps
    return cube / (shading[..., None] + eps)
