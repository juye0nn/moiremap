"""
Synthetic moire microscopy images with ground-truth twist-angle and strain maps.

Physics. Let u(r) be the displacement of layer 2 relative to layer 1. For two
graphene lattices with reciprocal vectors g_i, the long-wavelength moire
contrast (what STM / dark-field TEM resolves at the moire scale) is

    I(r) = sum_i cos( g_i . u(r) ),      i = 1..3.

The local relative displacement gradient J = grad u decomposes into
    local twist   theta(r) = (J_yx - J_xy) / 2            (radians)
    heterostrain  e(r)     = (J + J^T) / 2                 (exx, eyy, exy)

We build u = J0 r + du(r): J0 holds the mean twist + uniform heterostrain and
du is a smooth Gaussian random field (twist-angle disorder, strain puddles).
Because the maps come from one displacement field they are automatically
compatible, i.e. physically realizable. Gradients are taken spectrally, so the
ground truth is exact on the pixel grid.

Imaging model (STM-like): blur, Gaussian noise, scan-line offsets, a tilted
background plane and random contrast.
"""
import numpy as np

A_NM = 0.246                         # graphene lattice constant (nm)
G_NM = 4 * np.pi / (np.sqrt(3) * A_NM)
G_VECS = G_NM * np.stack([np.cos(np.radians([90, 210, 330])),
                          np.sin(np.radians([90, 210, 330]))], 1)    # (3, 2)
NU = 0.16

N_PIX = 128
FOV_NM = 120.0                       # field of view -> 0.94 nm / px

# target normalization (used by the network)
TARGET_NAMES = ["twist (deg)", "e_xx (%)", "e_yy (%)", "e_xy (%)"]
T_MEAN = np.array([1.15, 0.0, 0.0, 0.0], np.float32)
T_STD = np.array([0.15, 0.25, 0.25, 0.15], np.float32)


def _grid(n=N_PIX, fov=FOV_NM):
    x = (np.arange(n) - n / 2 + 0.5) * fov / n
    return np.meshgrid(x, x)          # X[i, j] = x_j, Y[i, j] = y_i


def _unused_random_field(n, corr_px, rng):
    """Smooth zero-mean periodic Gaussian random field with unit RMS gradient."""
    k = np.fft.fftfreq(n) * 2 * np.pi
    KX, KY = np.meshgrid(k, k)
    spec = np.exp(-0.5 * (KX**2 + KY**2) * corr_px**2)
    f = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * spec).real
    fx = np.fft.ifft2(np.fft.fft2(f) * 1j * KX).real
    fy = np.fft.ifft2(np.fft.fft2(f) * 1j * KY).real
    s = np.sqrt(np.mean(fx**2 + fy**2)) + 1e-12
    return f / s, fx / s, fy / s      # value, d/dx, d/dy  (per pixel)


def sample_sample(rng, n=N_PIX, fov=FOV_NM, theta_range=(0.95, 1.35),
                  eps_max=0.005, disorder_max_deg=0.1):
    """Draw one 'device': returns displacement u (2,n,n) and ground truth J (2,2,n,n)."""
    th = np.radians(rng.uniform(*theta_range))
    eps, phi = rng.uniform(0, eps_max), rng.uniform(0, np.pi)
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    E0 = eps * R @ np.diag([1, -NU]) @ R.T
    J0 = E0 + th * np.array([[0, -1], [1, 0]])
    return field_from_J0(rng, J0, n, fov, disorder_max_deg)


def field_from_J0(rng, J0, n=N_PIX, fov=FOV_NM, disorder_max_deg=0.1, registry_nm=A_NM):
    """Displacement u and exact gradient J for mean gradient J0 plus smooth disorder."""
    px = fov / n
    # disorder: twist puddles (stream function psi -> pure local rotation) plus
    # strain puddles (independent random displacement components)
    sig = np.radians(rng.uniform(0, disorder_max_deg))   # RMS local-twist variation (rad)
    corr = rng.uniform(15, 50) / px
    strain_share = rng.uniform(0.2, 1.0)                 # strain RMS relative to twist RMS
    k = np.fft.fftfreq(n) * 2 * np.pi / px
    KX, KY = np.meshgrid(k, k)
    spec = np.exp(-0.5 * (KX**2 + KY**2) * (corr * px) ** 2)
    smooth = lambda: np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * spec).real
    psi = smooth()
    P = np.fft.fft2(psi)
    lap = np.fft.ifft2(-(KX**2 + KY**2) * P).real
    psi *= 2 * sig / (np.sqrt(np.mean(lap**2)) + 1e-30)  # twist = -lap(psi)/2 -> RMS sig
    P = np.fft.fft2(psi)
    du = np.stack([np.fft.ifft2(-1j * KY * P).real, np.fft.ifft2(1j * KX * P).real])
    for c in range(2):
        f = smooth()
        F = np.fft.fft2(f)
        gr = np.sqrt(np.mean(np.fft.ifft2(1j * KX * F).real**2 + np.fft.ifft2(1j * KY * F).real**2))
        du[c] += f * strain_share * sig / (gr + 1e-30)
    J = np.zeros((2, 2, n, n)) + J0[:, :, None, None]
    # exact spectral gradients of du (in nm/nm)
    for c in range(2):
        F = np.fft.fft2(du[c])
        J[c, 0] += np.fft.ifft2(F * 1j * KX).real
        J[c, 1] += np.fft.ifft2(F * 1j * KY).real
    X, Y = _grid(n, fov)
    u = np.stack([J0[0, 0] * X + J0[0, 1] * Y, J0[1, 0] * X + J0[1, 1] * Y]) + du
    u += rng.uniform(0, registry_nm, 2)[:, None, None]   # random registry
    return u, J


def maps_from_J(J):
    """(2,2,n,n) -> (4,n,n): twist (deg), exx, eyy, exy (%)."""
    tw = np.degrees((J[1, 0] - J[0, 1]) / 2)
    return np.stack([tw, 100 * J[0, 0], 100 * J[1, 1], 50 * (J[0, 1] + J[1, 0])]).astype(np.float32)


def recip_vectors(a_nm=A_NM):
    g = 4 * np.pi / (np.sqrt(3) * a_nm)
    ang = np.radians([90, 210, 330])
    return g * np.stack([np.cos(ang), np.sin(ang)], 1)


def render(u, a_nm=A_NM):
    G = G_VECS if a_nm == A_NM else recip_vectors(a_nm)
    return sum(np.cos(g[0] * u[0] + g[1] * u[1]) for g in G)


def degrade(img, noise, rng):
    """STM-like imaging artifacts. noise in [0, 1+] sets their strength."""
    from scipy.ndimage import gaussian_filter
    n = img.shape[0]
    img = (img - img.mean()) / img.std()
    img = gaussian_filter(img, rng.uniform(0.3, 0.6 + 1.0 * noise))
    yy, xx = np.mgrid[0:n, 0:n] / n - 0.5
    img = img * rng.uniform(0.6, 1.4) + noise * (rng.normal(0, 1) * xx + rng.normal(0, 1) * yy)
    img = img + 0.3 * noise * rng.standard_normal((n, 1))          # scan-line offsets
    img = img + noise * rng.standard_normal((n, n))                 # white noise
    return ((img - img.mean()) / img.std()).astype(np.float32)


def make_example(rng, noise=None, **kw):
    u, J = sample_sample(rng, **kw)
    noise = rng.uniform(0, 1.2) if noise is None else noise
    return degrade(render(u), noise, rng), maps_from_J(J)


def make_dataset(n, seed, noise=None, **kw):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 1, N_PIX, N_PIX), np.float32)
    Y = np.zeros((n, 4, N_PIX, N_PIX), np.float32)
    for i in range(n):
        X[i, 0], Y[i] = make_example(rng, noise, **kw)
    return X, Y
