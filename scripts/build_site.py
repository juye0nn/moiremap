"""
Build the project website (docs/index.html) from site/template.html and the
numbers in results/, so the page can never disagree with the data.

    python scripts/build_site.py
"""
import json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from moiremap.simulate import N_PIX, FOV_NM

FIGS = ["strain_phase_diagram.png", "headline.png", "accuracy_vs_noise.png",
        "coverage.png", "disorder_recovery.png", "hetero_screening.png", "mocvd_case.png",
        "hetero_benchmark.png"]
METHODS = ["GPA", "U-Net", "Hybrid"]
COLS = ["Twist (deg)", "e<sub>xx</sub> (%)", "e<sub>yy</sub> (%)", "e<sub>xy</sub> (%)"]


def table(row):
    m = row["mae_interior"]
    best = [min(METHODS, key=lambda k: m[k][c]) for c in range(4)]
    head = "<tr><th>Method</th>" + "".join(f"<th>{c}</th>" for c in COLS) + "</tr>"
    body = ""
    names = {"GPA": "GPA (tuned)", "U-Net": "U-Net", "Hybrid": "Hybrid: GPA + learned correction"}
    for k in METHODS:
        cells = "".join(f'<td class="best">{m[k][c]:.4f}</td>' if best[c] == k
                        else f"<td>{m[k][c]:.4f}</td>" for c in range(4))
        body += f"<tr><td>{names[k]}</td>{cells}</tr>"
    return f"<table><thead>{head}</thead><tbody>{body}</tbody></table>"


if __name__ == "__main__":
    bench = json.load(open("results/benchmark.json"))
    strain = json.load(open("results/strain_summary.json"))["min_width_per_strain"]
    rows = {r["noise"]: r for r in bench["rows"]}
    r1 = rows[1.0]
    m = r1["mae_interior"]
    w0, w01, w05 = strain["0.00%"][1], strain["0.10%"][1], strain["0.50%"][1]

    red = lambda a, b: 100 * (1 - a / b)
    rd = [red(m["Hybrid"][c], m["GPA"][c]) for c in range(4)]
    acc = (f"At noise 1.0, the hybrid model cuts error relative to tuned GPA by {rd[0]:.0f}% for twist "
           f"and {rd[3]:.0f}% for shear strain, and by {min(rd[1], rd[2]):.0f}–{max(rd[1], rd[2]):.0f}% "
           f"for the normal strains. It is the only method that stays close to the best on all four "
           f"maps: the plain U-Net is best on e<sub>xx</sub> at high noise but cannot measure e<sub>yy</sub>.")
    noises = [r["noise"] for r in bench["rows"]]
    cm = [np.mean(rows[n]["Hybrid_coverage"]["mondrian"]) for n in noises]
    cg = [np.mean(rows[n]["Hybrid_coverage"]["gaussian"]) for n in noises]
    cov = (f"Taken at face value, the network's own variances give 90% intervals whose real coverage "
           f"drifts from {100*max(cg):.0f}% on clean images to {100*min(cg):.0f}% on noisy ones. "
           f"After noise-binned conformal calibration, coverage stays between {100*min(cm):.0f}% and "
           f"{100*max(cm):.0f}% at every noise level tested.")

    scr = json.load(open("results/hetero_screening.json"))
    hb = json.load(open("results/hetero_benchmark.json"))
    sp = {r["pair"]: r for r in scr["pairs"]}
    mis_dom = [r for r in scr["pairs"] if r["studied"] and r["mismatch_pct"] > 1]
    amp = [abs(r["period_change_per_0.1pct_strain_aligned_pct"]) for r in mis_dom]
    mc = scr["mocvd_case"]; cs = hb["mocvd_case"]
    h1 = [r for r in hb["rows"] if r["noise"] == 1.0]
    pg = [np.mean(r["gpa_mae"][1:]) for r in h1]; ph = [np.mean(r["hybrid_mae"][1:]) for r in h1]
    tg = [r["gpa_mae"][0] for r in h1]; th_ = [r["hybrid_mae"][0] for r in h1]
    cov_all = [np.mean(r["coverage"]) for r in hb["rows"]]
    het = (f"At noise 1.0, both methods recover process strain with mean errors of {min(ph):.3f}–{max(pg):.3f}% and "
           f"signed twist with mean errors of {min(min(tg), min(th_)):.3f}–{max(max(tg), max(th_)):.3f}° across all six pairs. "
           f"Here GPA, given the right prior, is already strong: the learned correction lowers process-strain "
           f"error by {100*(1-np.mean(ph)/np.mean(pg)):.0f}% on average and ties on twist. Its main contribution "
           f"for heterobilayers is calibrated uncertainty, with interval coverage between {100*min(cov_all):.0f}% "
           f"and {100*max(cov_all):.0f}%.")
    html = open("site/template.html").read()
    subs = {"{{STRAIN_01}}": "0.1%", "{{STRAIN_05}}": "0.5%",
            "{{W0}}": f"{w0:.1f}", "{{W01}}": f"{w01:.1f}",
            "{{STRAIN_01_X}}": f"{w01 / w0:.0f}", "{{STRAIN_05_X}}": f"{w05 / w0:.0f}",
            "{{N_PIX}}": str(N_PIX), "{{FOV}}": f"{FOV_NM:.0f}",
            "{{N_TEST}}": str(bench["n_test_per_level"]),
            "{{TABLE}}": table(r1), "{{ACCURACY_SENTENCE}}": acc, "{{COVERAGE_SENTENCE}}": cov,
            "{{GHBN_L}}": f"{sp['graphene/hBN']['period_aligned_nm']:.1f}",
            "{{AMP_LO}}": f"{min(amp):.1f}", "{{AMP_HI}}": f"{max(amp):.1f}",
            "{{AMPX_LO}}": f"{min(amp)/0.1:.0f}", "{{AMPX_HI}}": f"{max(amp)/0.1:.0f}",
            "{{L_REL}}": f"{mc['WS2/WSe2 aligned period, relaxed lattice constants (nm)']:.1f}",
            "{{L_MOCVD}}": f"{mc['WS2/WSe2 aligned period, MOCVD-measured lattice constants (nm)']:.1f}",
            "{{L_CHANGE}}": f"{mc['relative change (%)']:.0f}",
            "{{EST}}": f"{cs['hybrid_estimate_pct']:.2f}", "{{HW}}": f"{cs['hybrid_90pct_halfwidth_pct']:.2f}",
            "{{TRUE}}": f"{cs['true_isotropic_process_strain_pct']:.2f}",
            "{{HETERO_SENTENCE}}": het,
            "{{COV_LO}}": f"{100*min(cov_all):.0f}", "{{COV_HI}}": f"{100*max(cov_all):.0f}"}
    for k, v in subs.items():
        html = html.replace(k, v)
    assert "{{" not in html, "unfilled placeholder"
    os.makedirs("docs/figures", exist_ok=True)
    for f in FIGS:
        shutil.copy(os.path.join("figures", f), os.path.join("docs/figures", f))
    open("docs/index.html", "w").write(html)
    open("docs/.nojekyll", "w").close()
    print("built docs/index.html")
    print(acc); print(cov); print(het)
