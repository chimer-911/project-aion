"""
AION OMEGA — Lenia Continuous Cellular Automaton Substrate
Produces organic, flowing patterns that determine where food grows.
"""
import numpy as np
from scipy.signal import fftconvolve
from omega.config import LENIA_W, LENIA_H, LENIA_DT, LENIA_R, LENIA_MU, LENIA_SIGMA


def _make_kernel(R):
    """Create ring-shaped Lenia kernel."""
    size = 2 * R + 1
    y, x = np.mgrid[-R:R+1, -R:R+1]
    dist = np.sqrt(x*x + y*y) / R
    # Bell-shaped ring kernel (peaks at distance ~0.5 from center)
    kernel = np.exp(-((dist - 0.5) ** 2) / (2 * 0.15 ** 2))
    kernel[dist > 1.0] = 0.0
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def _growth(u, mu, sigma):
    """Gaussian growth function: positive near mu, negative far from mu."""
    return 2.0 * np.exp(-((u - mu) ** 2) / (2.0 * sigma ** 2)) - 1.0


class Lenia:
    """
    Lenia continuous cellular automaton.
    A 2D field of floats [0,1] that evolves organic patterns.
    """

    def __init__(self, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        self.rng = rng
        self.W = LENIA_W
        self.H = LENIA_H
        self.dt = LENIA_DT
        self.mu = LENIA_MU
        self.sigma = LENIA_SIGMA

        # Initialize with random seeds
        self.field = np.zeros((self.H, self.W), dtype=np.float32)
        # Place 5-8 random blobs to seed the Lenia dynamics
        n_seeds = rng.integers(5, 9)
        for _ in range(n_seeds):
            cx = rng.integers(10, self.W - 10)
            cy = rng.integers(10, self.H - 10)
            r = rng.integers(3, 8)
            yy, xx = np.mgrid[-r:r+1, -r:r+1]
            mask = (xx*xx + yy*yy) <= r*r
            for dy in range(-r, r+1):
                for dx in range(-r, r+1):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < self.H and 0 <= nx < self.W and mask[dy+r, dx+r]:
                        self.field[ny, nx] = rng.uniform(0.3, 0.9)

        # Precompute kernel
        self.kernel = _make_kernel(LENIA_R)

    def step(self):
        """Advance Lenia by one timestep."""
        # Convolve field with kernel (neighborhood sums)
        U = fftconvolve(self.field, self.kernel, mode='same')
        # Apply growth function
        G = _growth(U, self.mu, self.sigma)
        # Update field
        self.field += self.dt * G
        # Clamp to [0, 1]
        np.clip(self.field, 0.0, 1.0, out=self.field)

    def get_concentration_at(self, world_x, world_y, world_w, world_h):
        """
        Get Lenia concentration at a world coordinate.
        Maps from world space (800x600) to Lenia space (128x96).
        """
        lx = int(world_x / world_w * self.W)
        ly = int(world_y / world_h * self.H)
        lx = max(0, min(self.W - 1, lx))
        ly = max(0, min(self.H - 1, ly))
        return float(self.field[ly, lx])

    def get_field_upscaled(self, target_w, target_h):
        """Get Lenia field upscaled to target resolution for rendering."""
        from scipy.ndimage import zoom
        scale_y = target_h / self.H
        scale_x = target_w / self.W
        return zoom(self.field, (scale_y, scale_x), order=1)
