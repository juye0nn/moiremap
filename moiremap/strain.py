"""
Twisted bilayer graphene with HETEROSTRAIN (continuum model).

Real devices are never perfectly twisted: the two layers are strained
differently by ~0.1-0.5%. Heterostrain distorts the moire lattice and shifts
the two layers' Dirac points (pseudo-gauge field), which broadens the flat
bands. Following the standard construction (e.g. Bi, Yuan & Fu, PRB 100,
035448 (2019)):

  layer l lattice: deformation  M_l = (1 - E_l^T) R(theta_l)    (acts on k-vectors)
  tunneling momenta: q_j = M_1 K_j - M_2 K_j       (K_j: the 3 equivalent K points)
  Dirac Hamiltonian:  h_l(p) = hbar v sigma . (p - A_l)
  gauge field:        A_l = (sqrt(3) beta / 2a) (E_xx - E_yy, -2 E_xy)

Heterostrain of magnitude eps along direction phi with Poisson ratio nu:
  E = eps * R(phi) diag(1, -nu) R(phi)^T,    E_1 = +E/2,  E_2 = -E/2.

The rotation of the Pauli matrices by +-theta/2 and strain-induced velocity
anisotropy are neglected (small corrections).
"""
import numpy as np
from .bands import A_GRAPHENE, HBAR_V, W1, W0_RATIO

BETA = 3.14      # graphene Gruneisen parameter for hopping vs bond length
NU = 0.16        # graphene Poisson ratio


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def strain_tensor(eps, phi_deg=0.0, nu=NU):
    R = rot(np.radians(phi_deg))
    return eps * R @ np.diag([1.0, -nu]) @ R.T


class StrainedTBG:
    def __init__(self, theta_deg, eps=0.0, phi_deg=0.0, w1=W1, w0_ratio=W0_RATIO,
                 n_shells=3):
        th = np.radians(theta_deg)
        E = strain_tensor(eps, phi_deg)
        E1, E2 = E / 2, -E / 2
        M1 = (np.eye(2) - E1.T) @ rot(-th / 2)
        M2 = (np.eye(2) - E2.T) @ rot(+th / 2)
        K = 4 * np.pi / (3 * A_GRAPHENE)
        Kj = [rot(2 * np.pi * j / 3) @ np.array([K, 0.0]) for j in range(3)]
        self.q = np.array([M1 @ k - M2 @ k for k in Kj])
        gauge = lambda El: np.sqrt(3) * BETA / (2 * A_GRAPHENE) * np.array(
            [El[0, 0] - El[1, 1], -2 * El[0, 1]])
        self.A1, self.A2 = gauge(E1), gauge(E2)
        self.b1, self.b2 = self.q[1] - self.q[0], self.q[2] - self.q[0]
        w0 = w0_ratio * w1
        self.T = [np.array([[w0, w1 * np.exp(-2j * np.pi * j / 3)],
                            [w1 * np.exp(2j * np.pi * j / 3), w0]]) for j in range(3)]
        G = [(n1, n2) for n1 in range(-n_shells, n_shells + 1)
             for n2 in range(-n_shells, n_shells + 1)
             if abs(n1) + abs(n2) + abs(n1 + n2) <= 2 * n_shells]   # hexagonal cutoff
        self.G = G
        self.Gv = np.array([n1 * self.b1 + n2 * self.b2 for n1, n2 in G])
        self.idx = {g: i for i, g in enumerate(G)}
        N = len(G)
        # constant tunneling block
        self.Ht = np.zeros((4 * N, 4 * N), complex)
        for i, (n1, n2) in enumerate(G):
            for j, (s1, s2) in enumerate([(0, 0), (1, 0), (0, 1)]):
                jj = self.idx.get((n1 + s1, n2 + s2))
                if jj is not None:
                    self.Ht[2*i:2*i+2, 2*N+2*jj:2*N+2*jj+2] = self.T[j]
        self.Ht = self.Ht + self.Ht.conj().T

    def hamiltonian(self, k):
        N = len(self.G)
        H = self.Ht.copy()
        for layer, (shift, A) in enumerate([(np.zeros(2), self.A1), (self.q[0], self.A2)]):
            p = k + self.Gv + shift - A
            off = HBAR_V * (p[:, 0] - 1j * p[:, 1])
            o = 2 * N * layer
            ii = o + 2 * np.arange(N)
            H[ii, ii + 1] = off
            H[ii + 1, ii] = off.conj()
        return H

    def flat_bands_on_grid(self, n=12):
        """Two middle bands on an n x n grid of the moire BZ (+ both Dirac points)."""
        ks = [s * self.b1 + t * self.b2 for s in np.arange(n) / n for t in np.arange(n) / n]
        ks += [self.A1, -self.q[0] + self.A2]
        mid = 2 * len(self.G)
        return np.array([np.linalg.eigvalsh(self.hamiltonian(k))[mid - 1:mid + 1] for k in ks])

    def flat_bandwidth(self, n=12):
        E = self.flat_bands_on_grid(n)
        return E.max() - E.min()


def bandwidth(theta_deg, eps=0.0, phi_deg=0.0, n=12, n_shells=3):
    return StrainedTBG(theta_deg, eps, phi_deg, n_shells=n_shells).flat_bandwidth(n)


if __name__ == "__main__":
    from .bands import bandwidth as bw0
    for th in [1.0, 1.08, 1.2]:
        print(f"theta={th}: unstrained path-model {1000*bw0(th):.2f} meV | "
              f"grid-model eps=0 {1000*bandwidth(th):.2f} meV | "
              f"eps=0.2% {1000*bandwidth(th, 0.002):.2f} meV | "
              f"eps=0.5% {1000*bandwidth(th, 0.005):.2f} meV")
