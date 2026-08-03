"""Publication validation toolkit for the Phase-1 dataset.

Generates the four families of evidence expected when publishing a synthetic
cyber-physical dataset, together with publication-ready figures (EPS, PDF and
PNG) and a summary table (CSV and LaTeX):

1. **Physical fidelity** - feeder power balance (non-negative losses) and the
   EN 50160 voltage band. The voltage-profile shape along the radial feeder is
   also reported for context, but is not treated as a validity criterion: an
   active feeder need not be monotonic, since the voltage can rise under net
   generation.
2. **Estimator statistics** - the chi-squared detector statistic against its
   theoretical distribution (histogram, Q-Q plot, Kolmogorov-Smirnov test),
   residual normality, and the empirical false-alarm rate.
3. **Domain plausibility** - the diurnal load/PV/state-of-charge behaviour and
   the weekday/weekend demand difference.
4. **Observability** - the measurement Jacobian ``H``: rank, redundancy and
   condition number.

Columns are read selectively so the toolkit runs on the full 1.2M-row dataset
as well as on a decimated sample. Every reported number is also written to
``validation_summary.csv`` / ``.tex`` so that a publication can cite the
script's own output.

Usage
-----
    python3 phase1_paper_validation.py <dataset.csv> [jacobian_matrix.npy]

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
from scipy import stats

# ------------------------------------------------------------------ style ---
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.alpha": 0.5,
    "figure.dpi": 130,
})
C_TRUE, C_EST, C_ACCENT, C_BAD = "#1f4e79", "#e07b39", "#2a9d8f", "#c1121f"
# Lighter solid fills (EPS has no alpha channel -> avoid transparency).
F_TRUE, F_EST, F_ACCENT = "#9db8d2", "#f2c39b", "#a9d6ce"


def _save(fig, outdir, name):
    """Save a figure as EPS, PDF and PNG under ``outdir/name.*``."""
    for ext in ("eps", "pdf", "png"):
        fig.savefig(f"{outdir}/{name}.{ext}", bbox_inches='tight',
                    dpi=(150 if ext == "png" else None))
    plt.close(fig)
N_STATES = 7          # 2*n_bus - 1 (slack angle fixed)
DOF = None            # inferred from the threshold column


def load(path):
    """Load only the columns required by the validation.

    Parameters
    ----------
    path : str
        Path to the dataset CSV.

    Returns
    -------
    pandas.DataFrame
        The subset of columns needed by the four validation families, which
        keeps memory use bounded on the full 1.2M-row dataset.
    """
    head = pd.read_csv(path, nrows=0).columns.tolist()
    keep = ['Timestamp', 'Solar_Available_kW', 'Irradiance_W_m2', 'Temperature_C', 'Total_Demand_kW',
            'BESS_Active_Power_kW', 'BESS_SoC_percent',
            'Chi2_Statistic_J', 'Chi2_Threshold', 'Chi2_Bad_Data_Flag',
            'State_Invalid_Flag']
    for b in range(4):
        keep += [f'V_true_pu_Bus{b}', f'V_est_pu_Bus{b}',
                 f'Theta_true_deg_Bus{b}', f'Theta_est_deg_Bus{b}',
                 f'P_est_MW_Bus{b}']
    for l in range(3):
        keep += [f'P_from_MW_Line{l}', f'P_to_MW_Line{l}']
    keep += [c for c in head if c.startswith('Residual_')]
    keep = [c for c in keep if c in head]
    return pd.read_csv(path, usecols=keep)


# ============================================================ FAMILY 1 =======
def family_physical(df, R):
    """Evaluate physical-fidelity metrics and store them in ``R``.

    Checks non-negative feeder losses (power balance) and the voltage band
    against EN 50160. The voltage-profile shape along the radial feeder is also
    computed for context only; monotonicity is not required on an active feeder.

    Returns
    -------
    pandas.Series
        Total feeder losses per time step (kW), for plotting.
    """
    vcols = [f'V_true_pu_Bus{b}' for b in range(4)]
    inj = {0: df['P_from_MW_Line0'],
           1: df['P_to_MW_Line0'] + df['P_from_MW_Line1'],
           2: df['P_to_MW_Line1'] + df['P_from_MW_Line2'],
           3: df['P_to_MW_Line2']}
    losses_kw = (inj[0] + inj[1] + inj[2] + inj[3]) * 1000.0
    vmin = df[vcols].min().min()
    vmax = df[vcols].max().max()
    ve = df[vcols].values
    mono = np.mean([(ve[:, i] >= ve[:, i + 1] - 1e-9).mean() for i in range(3)]) * 100
    R['P1_losses_mean_kw'] = losses_kw.mean()
    R['P1_losses_nonneg_pct'] = (losses_kw >= -1e-6).mean() * 100
    R['P1_vmin_pu'] = vmin
    R['P1_vmax_pu'] = vmax
    R['P1_en50160_ok'] = bool(0.90 <= vmin and vmax <= 1.10)
    R['P1_v_monotonic_pct'] = mono
    return losses_kw


# ============================================================ FAMILY 2 =======
def family_estimator(df, R):
    """Evaluate state-estimation statistics and store them in ``R``.

    Compares the detector statistic against its chi-squared null distribution
    (mean, Kolmogorov-Smirnov test, false-alarm rate) and quantifies residual
    normality.

    Returns
    -------
    tuple
        ``(J, threshold, z)`` - the statistic series, the detection threshold,
        and the pooled standardized residuals, for plotting.
    """
    global DOF
    thr = df['Chi2_Threshold'].iloc[0]
    # infer dof from threshold (chi2 0.95 quantile)
    for d in range(1, 80):
        if abs(stats.chi2.ppf(0.95, d) - thr) < 1e-6:
            DOF = d
            break
    valid = df['State_Invalid_Flag'] == 0
    J = df.loc[valid, 'Chi2_Statistic_J'].values
    ks = stats.kstest(J, 'chi2', args=(DOF,))
    # normalized residuals: r_i / sigma_i is not stored, but residuals are;
    # stack all residual columns and standardize each by its own std as a proxy
    rcols = [c for c in df.columns if c.startswith('Residual_')]
    allr = df.loc[valid, rcols].values
    z = (allr - allr.mean(0)) / (allr.std(0) + 1e-12)
    z = z.ravel()
    R['P2_dof'] = DOF
    R['P2_J_mean'] = J.mean()
    R['P2_J_median'] = np.median(J)
    R['P2_ks_stat'] = ks.statistic
    R['P2_ks_p'] = ks.pvalue
    R['P2_false_alarm_pct'] = 100 * (J > thr).mean()
    R['P2_resid_kurtosis'] = stats.kurtosis(z)
    return J, thr, z


# ============================================================ FAMILY 3 =======
def family_domain(df, R):
    """Evaluate domain-plausibility metrics and store them in ``R``.

    Summarises the diurnal load/PV/SoC behaviour, the weekday/weekend demand
    difference, and the temperature-to-PV-efficiency correlation.

    Returns
    -------
    tuple
        ``(profile, hour_of_day, is_weekend)`` used by the figures.
    """
    ts = pd.to_datetime(df['Timestamp'])
    tod = ts.dt.hour
    wknd = ts.dt.dayofweek >= 5
    prof = pd.DataFrame({
        'load': df['Total_Demand_kW'].groupby(tod).mean(),
        'pv': df['Solar_Available_kW'].groupby(tod).mean(),
        'soc': df['BESS_SoC_percent'].groupby(tod).mean(),
    })
    R['P3_load_wd_kw'] = df.loc[~wknd, 'Total_Demand_kW'].mean()
    R['P3_load_we_kw'] = df.loc[wknd, 'Total_Demand_kW'].mean()
    R['P3_soc_swing'] = df['BESS_SoC_percent'].max() - df['BESS_SoC_percent'].min()
    R['P3_pv_peak_kw'] = df['Solar_Available_kW'].max()
    # temperature -> PV effective efficiency (daylight only). Effective
    # efficiency is proportional to Solar_kW / Irradiance; the NOCT derating
    # makes this fall as ambient temperature rises.
    day = df['Irradiance_W_m2'] > 50.0
    eff = df.loc[day, 'Solar_Available_kW'] / df.loc[day, 'Irradiance_W_m2']
    R['P3_temp_pv_corr'] = np.corrcoef(df.loc[day, 'Temperature_C'], eff)[0, 1]
    return prof, tod, wknd


# ============================================================ FAMILY 4 =======
def family_observability(H, R):
    """Evaluate observability metrics of the measurement Jacobian ``H``.

    Parameters
    ----------
    H : numpy.ndarray or None
        The measurement Jacobian; if ``None`` the analysis is skipped.
    R : dict
        Results dictionary updated in place.

    Returns
    -------
    numpy.ndarray or None
        The singular values of ``H`` (for the spectrum plot), or ``None``.
    """
    if H is None:
        R['P4_available'] = False
        return None
    rank = np.linalg.matrix_rank(H)
    s = np.linalg.svd(H, compute_uv=False)
    cond = s[0] / s[-1] if s[-1] > 1e-12 else np.inf
    R['P4_available'] = True
    R['P4_shape'] = f"{H.shape[0]}x{H.shape[1]}"
    R['P4_rank'] = int(rank)
    R['P4_full_rank'] = bool(rank == H.shape[1])
    R['P4_redundancy'] = H.shape[0] / H.shape[1]
    R['P4_cond'] = cond
    return s


# ============================================================ FIGURES ========
def make_figures(df, losses_kw, J, thr, z, prof, tod, wknd, s_sv, outdir="."):
    """Render the four validation figures to ``outdir`` in EPS/PDF/PNG."""
    ts = pd.to_datetime(df['Timestamp'])

    # ---- FIG A: estimator statistics -------------------------------------
    fig = plt.figure(figsize=(7.2, 2.6))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35)

    ax = fig.add_subplot(gs[0, 0])
    ax.hist(J, bins=60, density=True, color=F_TRUE, edgecolor='none')
    x = np.linspace(0, max(J.max(), thr * 1.2), 400)
    ax.plot(x, stats.chi2.pdf(x, DOF), color=C_ACCENT, lw=1.6,
            label=fr'$\chi^2({DOF})$ pdf')
    ax.axvline(thr, color=C_BAD, ls='--', lw=1.2, label=f'threshold {thr:.1f}')
    ax.set_xlabel(r'BDD statistic $J$'); ax.set_ylabel('density')
    ax.set_title('(a) $J$ vs. $\\chi^2$ null'); ax.legend(frameon=False)

    ax = fig.add_subplot(gs[0, 1])
    q = np.linspace(0.001, 0.999, 200)
    ax.plot(stats.chi2.ppf(q, DOF), np.quantile(J, q), '.', ms=2.5, color=C_TRUE)
    lim = [0, max(stats.chi2.ppf(0.999, DOF), np.quantile(J, 0.999))]
    ax.plot(lim, lim, color=C_BAD, lw=1.0)
    ax.set_xlabel(r'theoretical $\chi^2(%d)$' % DOF); ax.set_ylabel('empirical $J$')
    ax.set_title('(b) Q-Q plot')

    ax = fig.add_subplot(gs[0, 2])
    ax.hist(z, bins=80, density=True, color=F_EST, edgecolor='none')
    xs = np.linspace(-4, 4, 200)
    ax.plot(xs, stats.norm.pdf(xs), color=C_TRUE, lw=1.5, label=r'$\mathcal{N}(0,1)$')
    ax.set_xlim(-4, 4); ax.set_xlabel('standardized residual')
    ax.set_ylabel('density'); ax.set_title('(c) residual normality')
    ax.legend(frameon=False)
    _save(fig, outdir, 'fig_val_estimator')

    # ---- FIG B: physical fidelity ----------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    ax.hist(losses_kw, bins=50, color=F_ACCENT, edgecolor='none')
    ax.axvline(0, color=C_BAD, lw=1.0)
    ax.set_xlabel('total feeder losses (kW)'); ax.set_ylabel('count')
    ax.set_title('(a) power balance $\\sum P_{inj}=P_{loss}\\geq 0$')

    ax = axes[1]
    for b, c in zip(range(4), [C_TRUE, '#4b7ea6', C_EST, C_BAD]):
        ax.plot(ts, df[f'V_true_pu_Bus{b}'], lw=0.4, color=c, label=f'Bus {b}')
    ax.axhline(0.95, color='grey', ls='--', lw=0.8)
    ax.axhline(1.05, color='grey', ls='--', lw=0.8)
    ax.set_ylabel('voltage (pu)'); ax.set_title('(b) nodal voltages, 14 days')
    ax.legend(frameon=False, ncol=2, loc='lower left')
    ax.tick_params(axis='x', rotation=30, labelsize=6)
    _save(fig, outdir, 'fig_val_physical')

    # ---- FIG C: domain plausibility --------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    ax.plot(prof.index, prof['load'], '-o', ms=3, color=C_TRUE, label='demand')
    ax.plot(prof.index, prof['pv'], '-s', ms=3, color=C_EST, label='PV')
    ax.set_xlabel('hour of day'); ax.set_ylabel('kW')
    ax.set_title('(a) mean diurnal profile'); ax.legend(frameon=False)
    ax.set_xticks(range(0, 24, 4))

    ax = axes[1]
    day1 = ts.dt.normalize()
    first = day1.iloc[0]
    m = (ts < first + pd.Timedelta(days=3))
    ax.plot(ts[m], df['BESS_SoC_percent'][m], color=C_ACCENT, lw=0.9)
    ax.set_ylabel('BESS SoC (%)'); ax.set_title('(b) SoC, first 3 days')
    ax.tick_params(axis='x', rotation=30, labelsize=6)
    _save(fig, outdir, 'fig_val_domain')

    # ---- FIG D: observability --------------------------------------------
    if s_sv is not None:
        Hm = make_figures._H
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7),
                                 gridspec_kw={'width_ratios': [1.15, 1]})
        ax = axes[0]
        ax.imshow(np.abs(Hm) > 1e-9, cmap='Blues', aspect='auto', interpolation='nearest')
        ax.set_xlabel('state ($V_0..V_3,\\ \\theta_1..\\theta_3$)')
        ax.set_ylabel('measurement index')
        ax.set_title('(a) $H$ sparsity pattern')
        ax.set_xticks(range(Hm.shape[1]))
        # group separators for the measurement families
        for y in (11.5, 17.5):
            ax.axhline(y, color=C_BAD, lw=0.8, ls='--')
        ax.text(7.2, 5.5, 'bus\nv,p,q', fontsize=6, va='center')
        ax.text(7.2, 14.5, 'line\np,q', fontsize=6, va='center')
        ax.text(7.2, 19.5, 'PMU\nva', fontsize=6, va='center')
        ax.set_xlim(-0.5, Hm.shape[1] + 2.2)

        ax = axes[1]
        ax.semilogy(range(1, len(s_sv) + 1), s_sv, '-o', ms=5, color=C_TRUE)
        ax.set_xlabel('singular-value index'); ax.set_ylabel('magnitude (log)')
        ax.set_title('(b) $H$ singular spectrum')
        ax.text(0.95, 0.9, f'rank = {np.linalg.matrix_rank(Hm)}/{Hm.shape[1]}\n'
                           fr'$\kappa$ = {s_sv[0]/s_sv[-1]:.2f}',
                transform=ax.transAxes, ha='right', va='top', fontsize=7.5,
                bbox=dict(boxstyle='round', fc='white', ec='grey', lw=0.6))
        _save(fig, outdir, 'fig_val_observability')


# ============================================================ REPORT =========
def write_summary(R, outdir="."):
    """Print the validation summary and write it to CSV and LaTeX."""
    rows = [
        ("Physical: mean feeder losses (kW)", f"{R['P1_losses_mean_kw']:.3f}"),
        ("Physical: losses >= 0 (%)", f"{R['P1_losses_nonneg_pct']:.2f}"),
        ("Physical: voltage band (pu)", f"[{R['P1_vmin_pu']:.4f}, {R['P1_vmax_pu']:.4f}]"),
        ("Physical: within EN50160", str(R['P1_en50160_ok'])),
        ("Physical: V profile decreasing radial, context (%)", f"{R['P1_v_monotonic_pct']:.2f}"),
        ("Estimator: dof (m-n)", f"{R['P2_dof']}"),
        ("Estimator: mean J (== dof ideal)", f"{R['P2_J_mean']:.3f}"),
        ("Estimator: KS stat vs chi2", f"{R['P2_ks_stat']:.4f}"),
        ("Estimator: KS p-value", f"{R['P2_ks_p']:.4f}"),
        ("Estimator: false-alarm rate (%)", f"{R['P2_false_alarm_pct']:.2f}"),
        ("Estimator: residual excess kurtosis", f"{R['P2_resid_kurtosis']:.3f}"),
        ("Domain: load weekday/weekend (kW)", f"{R['P3_load_wd_kw']:.1f} / {R['P3_load_we_kw']:.1f}"),
        ("Domain: SoC swing (%)", f"{R['P3_soc_swing']:.1f}"),
        ("Domain: PV peak (kW)", f"{R['P3_pv_peak_kw']:.1f}"),
        ("Domain: corr(Temp, PV eff)", f"{R['P3_temp_pv_corr']:.3f}"),
    ]
    if R.get('P4_available'):
        rows += [
            ("Observability: H shape", R['P4_shape']),
            ("Observability: rank", f"{R['P4_rank']}"),
            ("Observability: full column rank", str(R['P4_full_rank'])),
            ("Observability: redundancy m/n", f"{R['P4_redundancy']:.2f}"),
            ("Observability: condition number", f"{R['P4_cond']:.2f}"),
        ]

    w = max(len(k) for k, _ in rows)
    print("=" * (w + 22))
    print(" PHASE-1 DATASET VALIDATION SUMMARY")
    print("=" * (w + 22))
    for k, v in rows:
        print(f" {k:<{w}} : {v}")
    print("=" * (w + 22))

    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(
        f"{outdir}/validation_summary.csv", index=False)
    with open(f"{outdir}/validation_summary.tex", "w") as f:
        f.write("\\begin{tabular}{ll}\n\\hline\nMetric & Value \\\\\n\\hline\n")
        for k, v in rows:
            f.write(f"{k} & {v} \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")


def main():
    """Parse arguments, run all validation families, and emit outputs."""
    if len(sys.argv) < 2:
        print("usage: python3 phase1_paper_validation.py <dataset.csv> [jacobian_matrix.npy]")
        sys.exit(1)
    path = sys.argv[1]
    Hpath = sys.argv[2] if len(sys.argv) > 2 else None
    H = np.load(Hpath) if Hpath else None

    print(f"[i] loading {path} ...")
    df = load(path)
    print(f"[i] {len(df):,} rows, span {df['Timestamp'].iloc[0]} -> {df['Timestamp'].iloc[-1]}")

    R = {}
    losses = family_physical(df, R)
    J, thr, z = family_estimator(df, R)
    prof, tod, wknd = family_domain(df, R)
    s_sv = family_observability(H, R)
    make_figures._H = H

    make_figures(df, losses, J, thr, z, prof, tod, wknd, s_sv)
    write_summary(R)
    print("\n[i] figures written: fig_val_estimator, fig_val_physical, "
          "fig_val_domain" + (", fig_val_observability" if s_sv is not None else "")
          + " (.eps + .png)")


if __name__ == "__main__":
    main()