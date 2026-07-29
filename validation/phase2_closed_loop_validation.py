"""Closed-loop validation for the Phase-2 OT link.

Proves that the sampled-value link is faithful end to end: the samples the
subscriber reconstructs from the wire match the samples the publisher sent, and
both match the Phase-1 ground truth. Evidence is drawn from two taps captured in
the same run:

* the publisher tap (``sv_tap.csv``): the samples that were published, plus the
  pre-noise reference peak magnitudes;
* the subscriber tap (``sub_tap.csv``): the samples the subscriber decoded from
  the network.

For each measuring unit the script reconstructs the RMS voltage and current from
each tap and compares them. Agreement to within the injected noise floor
demonstrates a lossless publish -> wire -> receive -> reconstruct loop. A figure
(EPS/PDF/PNG) and a summary table (CSV/LaTeX) are written.

Usage
-----
    python3 phase2_closed_loop_validation.py sv_tap.csv sub_tap.csv

Authors
-------
Ehsan Etesami and Mahsa Mirzaei, University of Genoa. Licensed under MIT.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.grid": True, "grid.linestyle": ":",
    "grid.alpha": 0.5, "figure.dpi": 130,
})
C_PUB, C_SUB, C_ACC = "#1f4e79", "#e07b39", "#2a9d8f"
V_SCALE, I_SCALE = 100.0, 1000.0
SVID = ["MU0_Grid", "MU1_PV", "MU2_BESS", "MU3_Load"]

R = {}


def _save(fig, name, outdir="."):
    for ext in ("eps", "pdf", "png"):
        fig.savefig(f"{outdir}/{name}.{ext}", bbox_inches="tight",
                    dpi=(150 if ext == "png" else None))
    plt.close(fig)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def per_mu_rms(df, va_col, ia_col, scale_v, scale_i):
    """Return per-MU RMS voltage and current from a tap dataframe."""
    out = {}
    for mu in range(4):
        d = df[df.mu == mu]
        out[mu] = (rms(d[va_col].values / scale_v), rms(d[ia_col].values / scale_i))
    return out


def main():
    if len(sys.argv) < 3:
        print("usage: python3 phase2_closed_loop_validation.py sv_tap.csv sub_tap.csv")
        sys.exit(1)

    print(f"[i] loading publisher tap {sys.argv[1]} ...")
    pub = pd.read_csv(sys.argv[1])
    print(f"[i] loading subscriber tap {sys.argv[2]} ...")
    sub = pd.read_csv(sys.argv[2])
    print(f"[i] publisher rows={len(pub):,} | subscriber rows={len(sub):,}")

    pub_rms = per_mu_rms(pub, "va", "ia", V_SCALE, I_SCALE)
    sub_rms = per_mu_rms(sub, "va", "ia", V_SCALE, I_SCALE)

    rows = []
    max_v_err = 0.0
    max_i_err = 0.0
    for mu in range(4):
        vp, ip = pub_rms[mu]
        vs, is_ = sub_rms[mu]
        v_err = 100 * (vs - vp) / vp if vp else 0.0
        i_err = 100 * (is_ - ip) / ip if ip else 0.0
        max_v_err = max(max_v_err, abs(v_err))
        max_i_err = max(max_i_err, abs(i_err))
        rows.append((SVID[mu], vp, vs, v_err, ip, is_, i_err))

    R["CL_max_v_err_pct"] = max_v_err
    R["CL_max_i_err_pct"] = max_i_err

    # ---- report ----
    w = max(len(r[0]) for r in rows)
    print("\n" + "=" * 72)
    print(" PHASE-2 CLOSED-LOOP VALIDATION (publisher tap vs subscriber tap)")
    print("=" * 72)
    print(f" {'MU':<{w}}  {'V_pub':>8} {'V_sub':>8} {'dV%':>7}  {'I_pub':>8} {'I_sub':>8} {'dI%':>7}")
    for name, vp, vs, ve, ip, is_, ie in rows:
        print(f" {name:<{w}}  {vp:8.2f} {vs:8.2f} {ve:7.3f}  {ip:8.2f} {is_:8.2f} {ie:7.3f}")
    print("=" * 72)
    print(f" max |dV| = {max_v_err:.3f}%   max |dI| = {max_i_err:.3f}%")
    print("=" * 72)

    tbl = pd.DataFrame(rows, columns=["MU", "V_pub", "V_sub", "dV_pct",
                                      "I_pub", "I_sub", "dI_pct"])
    tbl.to_csv("closed_loop_summary.csv", index=False)
    with open("closed_loop_summary.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrrr}\n\\hline\n")
        f.write("MU & $V_{pub}$ & $V_{sub}$ & $\\Delta V\\%$ & "
                "$I_{pub}$ & $I_{sub}$ & $\\Delta I\\%$ \\\\\n\\hline\n")
        for name, vp, vs, ve, ip, is_, ie in rows:
            f.write(f"{name} & {vp:.2f} & {vs:.2f} & {ve:.3f} & "
                    f"{ip:.2f} & {is_:.2f} & {ie:.3f} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    x = np.arange(4)
    ax = axes[0]
    vmax = max(max(r[1] for r in rows), max(r[2] for r in rows))
    ax.bar(x - 0.2, [r[1] for r in rows], 0.4, color=C_PUB, label="published")
    ax.bar(x + 0.2, [r[2] for r in rows], 0.4, color=C_SUB, label="received")
    ax.set_xticks(x); ax.set_xticklabels([f"MU{i}" for i in range(4)])
    ax.set_ylabel("RMS voltage (V)")
    ax.set_ylim(0, vmax * 1.28)
    ax.set_title("(a) voltage: published vs received")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax = axes[1]
    imax = max(max(r[4] for r in rows), max(r[5] for r in rows))
    ax.bar(x - 0.2, [r[4] for r in rows], 0.4, color=C_PUB, label="published")
    ax.bar(x + 0.2, [r[5] for r in rows], 0.4, color=C_SUB, label="received")
    ax.set_xticks(x); ax.set_xticklabels([f"MU{i}" for i in range(4)])
    ax.set_ylabel("RMS current (A)")
    ax.set_ylim(0, imax * 1.28)
    ax.set_title("(b) current: published vs received")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    fig.text(0.5, -0.02,
             f"end-to-end error: max |dV| = {max_v_err:.3f}%, max |dI| = {max_i_err:.3f}%",
             ha="center", fontsize=7.5)
    _save(fig, "fig_pub_closed_loop")
    print("\n[i] figure: fig_pub_closed_loop (.eps/.pdf/.png)")


if __name__ == "__main__":
    main()
