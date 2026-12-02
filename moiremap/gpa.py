"""
Geometric phase analysis (GPA) for moire images -- the classical baseline.

GPA (Hytch et al., Ultramicroscopy 1998) is the workhorse for strain mapping
from lattice images and has been adapted to moire superlattices. Steps:

1. Find two non-collinear moire Bragg peaks k_1, k_2 in the FFT.
2. Assign them to atomic reciprocal vectors: k = J^T g. The twist sign is
   invisible in the image, so we take theta > 0 and, among the assignments
   that are consistent with that, the one with the least strain.
3. Isolate each peak with a Gaussian mask, inverse-FFT, and take the gradient
   of the local phase: that is the local moire wavevector k_i(r).
4. Solve J^T(r) [g_a g_b] = [k_1(r) k_2(r)] for the local displacement
   gradient, then read off twist and strain.

The mask width trades spatial resolution against noise; we tune it on
validation data, which makes the baseline as strong as we can make it.
"""
import numpy as np
from .simulate import G_VECS, FOV_NM, maps_from_J


def _find_peaks(img, min_r=3):
    n = img.shape[0]
    w = np.hanning(n)
    F = np.fft.fftshift(np.abs(np.fft.fft2((img - img.mean()) * np.outer(w, w))) ** 2)
    c = n // 2
    yy, xx = np.mgrid[0:n, 0:n] - c
    F[(xx**2 + yy**2) < min_r**2] = 0
    peaks = []
    for _ in range(2):
        i = np.unravel_index(np.argmax(F), F.shape)
        # sub-pixel centroid
        sl = (slice(max(i[0]-1, 0), i[0]+2), slice(max(i[1]-1, 0), i[1]+2))
        wts = F[sl]
        py = (yy[sl] * wts).sum() / wts.sum(); pxx = (xx[sl] * wts).sum() / wts.sum()
        k = np.array([pxx, py])                        # cycles per image (x, y)
        peaks.append(k)
        # suppress this peak, its mirror, and anything near-collinear
        ang = np.arctan2(yy, xx) - np.arctan2(py, pxx)
        ang = np.abs(np.angle(np.exp(1j * ang)))
        F[(ang < np.radians(25)) | (ang > np.radians(155))] = 0
    return peaks


def _assign(k1, k2, G=G_VECS, dil=None, prior=None):
    """Pick atomic vectors (g_a, g_b) for the two moire peaks; return them and J0.

    Homobilayer (dil=None): twist sign is invisible, so take twist > 0 and the
    least-strained branch. Heterobilayer (dil = known mismatch): pick the branch
    whose symmetric part is closest to dil * I; the sign of twist is then
    determined (J and -J differ in dilation).

    Moire-scale data fix J only up to the lattice's point group, so different
    (twist, strain) pairs can give the same image. With prior = (sigma_strain,
    sigma_twist_rad) the branch is chosen by
        (|sym(J) - dil I| / sigma_strain)^2 + (twist / sigma_twist)^2,
    i.e. the one most consistent with the expected process window.
    """
    gs = list(G) + list(-G)
    K = np.stack([k1, k2], 1)                          # 2x2, columns, rad/nm
    best = None
    for a in range(6):
        for b in range(6):
            Gm = np.stack([gs[a], gs[b]], 1)
            if abs(np.linalg.det(Gm)) < 1e-6:
                continue
            JT = K @ np.linalg.inv(Gm)
            J = JT.T
            twist = (J[1, 0] - J[0, 1]) / 2
            if dil is None:
                strain = np.linalg.norm((J + J.T) / 2)
                if twist <= 0:
                    continue
            else:
                strain = np.linalg.norm((J + J.T) / 2 - dil * np.eye(2))
                if prior is not None:
                    strain = (strain / prior[0]) ** 2 + (twist / prior[1]) ** 2
            if best is None or strain < best[0]:
                best = (strain, a, b, J)
    _, a, b, J = best
    return np.stack([gs[a], gs[b]], 1), J


def gpa(img, sigma_k=3.0, fov=FOV_NM):
    """Homobilayer: (4, n, n) maps [twist deg, exx %, eyy %, exy %]."""
    return maps_from_J(gpa_J(img, sigma_k, fov))


def gpa_hetero(img, info, sigma_k=3.0, fov=FOV_NM):
    """Heterobilayer: maps [signed twist deg, process exx, eyy, exy %].

    info: pair dict from moiremap.hetero.pair_info (lattice, mismatch, process window).
    """
    from .simulate import recip_vectors
    from .hetero import maps, process_prior
    d = info["d_nom"]
    return maps(gpa_J(img, sigma_k, fov, recip_vectors(info["a1_nm"]), d, process_prior(info)), d)


def gpa_J(img, sigma_k=3.0, fov=FOV_NM, G=G_VECS, dil=None, prior=None):
    """Local displacement-gradient field J (2, 2, n, n) from a moire image."""
    n = img.shape[0]
    to_rad_nm = 2 * np.pi / fov                         # cycles/image -> rad/nm
    p1, p2 = _find_peaks(img)
    Gm, _ = _assign(p1 * to_rad_nm, p2 * to_rad_nm, G, dil, prior)
    F = np.fft.fft2(img - img.mean())
    f = np.fft.fftfreq(n) * n                           # cycles per image
    FX, FY = np.meshgrid(f, f)
    kloc = []
    for p in (p1, p2):
        mask = np.exp(-((FX - p[0])**2 + (FY - p[1])**2) / (2 * sigma_k**2))
        H = np.fft.ifft2(F * mask)
        dHx = np.fft.ifft2(F * mask * 1j * 2 * np.pi * FX / fov)   # d/dx in 1/nm
        dHy = np.fft.ifft2(F * mask * 1j * 2 * np.pi * FY / fov)
        den = np.abs(H) ** 2 + 1e-12
        kloc.append(np.stack([np.imag(np.conj(H) * dHx) / den,
                              np.imag(np.conj(H) * dHy) / den]))   # rad/nm
    K = np.stack(kloc, 1)                               # (2 comps, 2 peaks, n, n)
    Ginv = np.linalg.inv(Gm)
    JT = np.einsum("cpij,pq->cqij", K, Ginv)            # J^T(r)
    return np.transpose(JT, (1, 0, 2, 3))
