"""
Flat-band width over (twist angle x heterostrain): how fragile is the magic angle?

    python scripts/strain_phase_diagram.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap.strain import bandwidth

if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    thetas = np.round(np.arange(0.95, 1.351, 0.025), 3)
    epss = np.round(np.arange(0, 0.00601, 0.0005), 4)
    W = np.array([[1000 * bandwidth(t, e) for t in thetas] for e in epss])
    np.savez("results/strain_phase_diagram.npz", thetas=thetas, epss=epss, W=W)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    im = ax[0].pcolormesh(thetas, 100 * epss, W, norm=LogNorm(vmin=0.5, vmax=150),
                          cmap="viridis_r", shading="nearest")
    cs = ax[0].contour(thetas, 100 * epss, W, levels=[5, 10, 20], colors="w", linewidths=1)
    ax[0].clabel(cs, fmt="%d meV", fontsize=8)
    plt.colorbar(im, ax=ax[0], label="flat-band width (meV)")
    ax[0].set_xlabel("twist angle (deg)"); ax[0].set_ylabel("heterostrain (%)")
    ax[0].set_title("Magic angle vs heterostrain")
    for e in [0, 0.001, 0.002, 0.004]:
        i = int(np.argmin(abs(epss - e)))
        ax[1].semilogy(thetas, W[i], "o-", ms=3, label=f"{100*e:.1f}% strain")
    ax[1].set_xlabel("twist angle (deg)"); ax[1].set_ylabel("flat-band width (meV)")
    ax[1].legend(); ax[1].set_title("Strain washes out the magic-angle dip")
    plt.tight_layout(); plt.savefig("figures/strain_phase_diagram.png", dpi=150)

    j = int(np.argmin(abs(thetas - 1.075)))
    summary = {f"width_at_1.075deg_eps={100*e:.2f}%_meV": round(float(W[i, j]), 2)
               for i, e in enumerate(epss)}
    summary["min_width_per_strain"] = {f"{100*e:.2f}%": [float(thetas[np.argmin(W[i])]),
                                                       round(float(W[i].min()), 2)]
                                       for i, e in enumerate(epss)}
    json.dump(summary, open("results/strain_summary.json", "w"), indent=1)
    print(json.dumps(summary["min_width_per_strain"], indent=1))
