"""Publication validation toolkit for the Phase-2 SV publisher.

Validates that the IEC 61850-9-2LE publisher reproduces the Phase-1 ground truth
faithfully and characterises its real-time timing behaviour honestly. Evidence
is drawn from two independent sources:

* the in-publisher validation tap (``sv_tap.csv``): the exact samples that were
  published, with per-cycle timestamps and pre-noise reference magnitudes;
* an optional Wireshark CSV export of the captured Sampled Values traffic, used
  as independent on-wire confirmation.

Four families of evidence are produced, with publication-ready figures
(EPS/PDF/PNG) and a summary table (CSV/LaTeX):

1. **Timing / jitter** - the per-MU inter-arrival distribution reported in full,
   WITHOUT any tail filtering: mean, median, standard deviation, the p99/p99.9
   tail, the maximum, and the fraction of cycles meeting the 250 us deadline.
2. **Spectral fidelity** - the FFT of the reconstructed phase-A voltage; the
   fundamental frequency and total harmonic distortion (THD).
3. **Amplitude fidelity** - the RMS voltage and current reconstructed from the
   published samples versus the pre-noise reference, per measuring unit.
4. **Three-phase balance** - the instantaneous residual va+vb+vc relative to the
   per-phase RMS.

Usage
-----
    python3 phase2_publisher_validation.py sv_tap.csv [wireshark_export.csv]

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
from matplotlib.gridspec import GridSpec

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 7.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.grid": True, "grid.linestyle": ":",
    "grid.alpha": 0.5, "figure.dpi": 130,
})
C_MAIN, C_ACC, C_BAD, C_REF = "#1f4e79", "#2a9d8f", "#c1121f", "#e07b39"
F_MAIN, F_ACC = "#9db8d2", "#a9d6ce"

TARGET_PERIOD_US = 250.0   # 4 kHz -> 250 us per MU cycle
V_SCALE, I_SCALE = 100.0, 1000.0   # INT32 encoding: 10 mV units, mA units
FS = 4000.0

R = {}


def _save(fig, name, outdir="."):
    for ext in ("eps", "pdf", "png"):
        fig.savefig(f"{outdir}/{name}.{ext}", bbox_inches="tight",
                    dpi=(150 if ext == "png" else None))
    plt.close(fig)


# ---------------------------------------------------------------- family 1 ---
def family_timing(df):
    """Per-MU inter-arrival statistics (honest, no tail filtering)."""
    mu0 = df[df.mu == 0].sort_values("t_mono_ns")
    dt = np.diff(mu0.t_mono_ns.values) / 1000.0        # ns -> us
    R["T_mean_us"] = dt.mean()
    R["T_median_us"] = float(np.median(dt))
    R["T_std_us"] = dt.std()
    R["T_p99_us"] = float(np.percentile(dt, 99))
    R["T_p999_us"] = float(np.percentile(dt, 99.9))
    R["T_max_us"] = dt.max()
    R["T_deadline_met_pct"] = 100.0 * (dt <= TARGET_PERIOD_US).mean()
    R["T_within10pct"] = 100.0 * ((dt >= 225) & (dt <= 275)).mean()
    R["T_dl_missed_pct"] = 100.0 * df.dl_missed.mean()
    R["T_longrun_mean_us"] = dt.mean()
    return dt


# ---------------------------------------------------------------- family 2 ---
def family_spectral(df):
    """FFT of the reconstructed phase-A voltage (MU0): fundamental and THD."""
    d = df[(df.mu == 0) & (df.sec >= 2) & (df.sec <= 6)].sort_values(["sec", "smp_cnt"])
    va = d.va.values / V_SCALE
    n = len(va)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(va * win))
    freq = np.fft.rfftfreq(n, 1.0 / FS)
    k = int(np.argmax(spec))
    fund = spec[k]
    harm = 0.0
    for h in range(2, 41):
        hi = int(np.argmin(np.abs(freq - 50.0 * h)))
        if freq[hi] < FS / 2:
            harm += spec[hi] ** 2
    R["S_fundamental_hz"] = float(freq[k])
    R["S_thd_pct"] = 100.0 * np.sqrt(harm) / fund
    return freq, spec, fund


# ---------------------------------------------------------------- family 3 ---
def family_amplitude(df):
    """Reconstructed RMS vs pre-noise reference, per MU."""
    rows = []
    for mu in range(4):
        d = df[(df.mu == mu) & (df.sec == 5)]
        vrec = np.sqrt(np.mean((d.va.values / V_SCALE) ** 2))
        vref = float((d.v_peak_ref.values / np.sqrt(2)).mean())
        irec = np.sqrt(np.mean((d.ia.values / I_SCALE) ** 2))
        iref = float((d.i_peak_ref.values / np.sqrt(2)).mean())
        rows.append((mu, vrec, vref, 100 * (vrec - vref) / vref,
                     irec, iref, 100 * (irec - iref) / iref))
    R["A_max_v_err_pct"] = max(abs(r[3]) for r in rows)
    R["A_max_i_err_pct"] = max(abs(r[6]) for r in rows)
    return rows


# ---------------------------------------------------------------- family 4 ---
def family_balance(df):
    """Instantaneous three-phase residual relative to per-phase RMS."""
    ratios = []
    for mu in range(4):
        d = df[(df.mu == mu) & (df.sec == 5)]
        va, vb, vc = d.va.values / V_SCALE, d.vb.values / V_SCALE, d.vc.values / V_SCALE
        resid = np.mean(np.abs(va + vb + vc))
        rms = np.sqrt(np.mean(va ** 2))
        ratios.append(100 * resid / rms)
    R["B_max_imbalance_pct"] = max(ratios)
    return ratios


# ------------------------------------------------------------- on-wire (opt) --
def onwire(path):
    df = pd.read_csv(path)
    t = df["Time"].astype(float).values
    dur = t[-1] - t[0]
    R["W_packets"] = len(df)
    R["W_all_sv"] = bool((df["Protocol"] == "IEC61850 Sampled Values").all())
    R["W_rate_pps"] = len(df) / dur
    R["W_mean_gap_us"] = float(np.mean(np.diff(t)) * 1e6)
    return df


# ------------------------------------------------------------------ figures --
def fig_timing(dt, outdir="."):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axes[0]
    ax.hist(np.clip(dt, 0, 500), bins=140, color=F_MAIN, edgecolor="none")
    ax.axvline(TARGET_PERIOD_US, color=C_BAD, ls="--", lw=1.1, label="250 us deadline")
    ax.axvline(np.median(dt), color=C_ACC, ls="-", lw=1.1, label=f"median {np.median(dt):.1f} us")
    ax.set_yscale("log")
    ax.set_xlabel("inter-arrival time (us)"); ax.set_ylabel("count (log)")
    ax.set_title("(a) per-MU cycle jitter (full)")
    ax.legend(frameon=False)
    ax = axes[1]
    xs = np.sort(dt); ys = np.arange(1, len(xs) + 1) / len(xs)
    ax.plot(xs, ys, color=C_MAIN, lw=1.3)
    ax.axvline(TARGET_PERIOD_US, color=C_BAD, ls="--", lw=1.0)
    ax.set_xlim(200, min(1.05 * dt.max(), 1000))
    ax.set_xlabel("inter-arrival time (us)"); ax.set_ylabel("CDF")
    ax.set_title("(b) jitter CDF")
    ax.text(0.95, 0.15,
            f"p99.9 = {np.percentile(dt,99.9):.0f} us\nmax = {dt.max():.0f} us",
            transform=ax.transAxes, ha="right", fontsize=7.5,
            bbox=dict(boxstyle="round", fc="white", ec="grey", lw=0.6))
    _save(fig, "fig_pub_timing", outdir)


def fig_spectral(freq, spec, fund, outdir="."):
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    ax.plot(freq, 20 * np.log10(np.maximum(spec / fund, 1e-9)), color=C_MAIN, lw=0.8)
    ax.set_xlim(0, 500); ax.set_ylim(-120, 5)
    ax.axvline(50, color=C_ACC, ls="--", lw=1.0)
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("magnitude (dB, rel. fund.)")
    ax.set_title("(a) reconstructed voltage spectrum")
    ax.text(0.95, 0.9, f"f0 = {R['S_fundamental_hz']:.2f} Hz\nTHD = {R['S_thd_pct']:.3f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round", fc="white", ec="grey", lw=0.6))
    _save(fig, "fig_pub_spectral", outdir)


def fig_content(df, amp_rows, outdir="."):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axes[0]
    mus = [f"MU{r[0]}" for r in amp_rows]
    verr = [r[3] for r in amp_rows]; ierr = [r[6] for r in amp_rows]
    x = np.arange(4)
    ax.bar(x - 0.2, verr, 0.4, color=C_MAIN, label="voltage")
    ax.bar(x + 0.2, ierr, 0.4, color=C_REF, label="current")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(mus)
    ax.set_ylabel("RMS error vs reference (%)")
    ax.set_title("(a) amplitude fidelity"); ax.legend(frameon=False)
    ax = axes[1]
    d = df[(df.mu == 0) & (df.sec == 5)].sort_values("smp_cnt").head(80)
    t_ms = np.arange(len(d)) / FS * 1000
    ax.plot(t_ms, d.va.values / V_SCALE, color=C_MAIN, lw=1.0, label="A")
    ax.plot(t_ms, d.vb.values / V_SCALE, color=C_ACC, lw=1.0, label="B")
    ax.plot(t_ms, d.vc.values / V_SCALE, color=C_REF, lw=1.0, label="C")
    ax.set_xlabel("time (ms)"); ax.set_ylabel("voltage (V)")
    ax.set_title("(b) reconstructed 3-phase (one cycle)")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    _save(fig, "fig_pub_content", outdir)


# -------------------------------------------------------------------- report --
def write_summary(outdir="."):
    rows = [
        ("Timing: mean / median period (us)", f"{R['T_mean_us']:.2f} / {R['T_median_us']:.2f}"),
        ("Timing: std (us)", f"{R['T_std_us']:.2f}"),
        ("Timing: p99 / p99.9 (us)", f"{R['T_p99_us']:.1f} / {R['T_p999_us']:.1f}"),
        ("Timing: max (us)", f"{R['T_max_us']:.1f}"),
        ("Timing: within +-10% of 250 us (%)", f"{R['T_within10pct']:.2f}"),
        ("Timing: <= 250 us deadline met (%)", f"{R['T_deadline_met_pct']:.2f}"),
        ("Timing: long-run mean (us, drift check)", f"{R['T_longrun_mean_us']:.3f}"),
        ("Spectral: fundamental (Hz)", f"{R['S_fundamental_hz']:.2f}"),
        ("Spectral: THD (%)", f"{R['S_thd_pct']:.3f}"),
        ("Amplitude: max V RMS error (%)", f"{R['A_max_v_err_pct']:.3f}"),
        ("Amplitude: max I RMS error (%)", f"{R['A_max_i_err_pct']:.3f}"),
        ("Balance: max 3-phase residual (%)", f"{R['B_max_imbalance_pct']:.3f}"),
    ]
    if "W_packets" in R:
        rows += [
            ("On-wire: packets captured", f"{R['W_packets']}"),
            ("On-wire: all IEC61850 SV", str(R["W_all_sv"])),
            ("On-wire: packet rate (pkt/s)", f"{R['W_rate_pps']:.0f}"),
            ("On-wire: mean inter-packet (us)", f"{R['W_mean_gap_us']:.2f}"),
        ]
    w = max(len(k) for k, _ in rows)
    print("=" * (w + 20))
    print(" PHASE-2 PUBLISHER VALIDATION SUMMARY")
    print("=" * (w + 20))
    for k, v in rows:
        print(f" {k:<{w}} : {v}")
    print("=" * (w + 20))
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(
        f"{outdir}/publisher_validation_summary.csv", index=False)
    with open(f"{outdir}/publisher_validation_summary.tex", "w") as f:
        f.write("\\begin{tabular}{ll}\n\\hline\nMetric & Value \\\\\n\\hline\n")
        for k, v in rows:
            f.write(f"{k} & {v} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")


def main():
    if len(sys.argv) < 2:
        print("usage: python3 phase2_publisher_validation.py sv_tap.csv [wireshark.csv]")
        sys.exit(1)
    print(f"[i] loading tap {sys.argv[1]} ...")
    df = pd.read_csv(sys.argv[1])
    print(f"[i] {len(df):,} tapped samples, {df.sec.max()+1} s, {df.mu.nunique()} MUs")

    dt = family_timing(df)
    freq, spec, fund = family_spectral(df)
    amp = family_amplitude(df)
    family_balance(df)
    if len(sys.argv) > 2:
        print(f"[i] loading on-wire capture {sys.argv[2]} ...")
        onwire(sys.argv[2])

    fig_timing(dt)
    fig_spectral(freq, spec, fund)
    fig_content(df, amp)
    write_summary()
    print("\n[i] figures: fig_pub_timing, fig_pub_spectral, fig_pub_content (.eps/.pdf/.png)")


if __name__ == "__main__":
    main()
