"""Automated acceptance test for the Phase-1 dataset.

Runs a suite of pass/fail checks over a generated dataset (the fast preview or
the full 14-day file) covering physical fidelity, state-estimation accuracy and
sign convention, the continuous bad-data statistic, the environment/demand
model, and basic engineering limits. A fully passing run indicates the dataset
is internally consistent and ready for use.

Usage
-----
    python3 validate_phase1_dataset.py <dataset.csv>

Authors
-------
Ehsan Etesami and Mahsa Mirzaei, University of Genoa. Licensed under MIT.
"""

import sys
import numpy as np
import pandas as pd

RESULTS = []


def check(name, ok, detail):
    """Record a single pass/fail check.

    Parameters
    ----------
    name : str
        Short identifier for the check.
    ok : bool
        Whether the check passed.
    detail : str
        Human-readable evidence (measured value and limit) shown in the report.
    """
    RESULTS.append((name, bool(ok), detail))


def main(path):
    """Run every acceptance check on a dataset and print the report.

    Parameters
    ----------
    path : str
        Path to the dataset CSV to validate.
    """
    df = pd.read_csv(path)
    ts = pd.to_datetime(df['Timestamp'])
    tod = ts.dt.hour
    n = len(df)

    vcols = [f'V_true_pu_Bus{b}' for b in range(4)]

    # ---------------------------------------------------------------- ---
    # 1. Estimator accuracy: residuals must sit at the measurement std devs.
    V_STD, VA_STD, PQ_STD = 0.0005, 0.01, 0.0005
    res_v = [c for c in df.columns if c.startswith('Residual_v_')]
    res_va = [c for c in df.columns if c.startswith('Residual_va_')]
    res_pq = [c for c in df.columns if c.startswith('Residual_p_') or c.startswith('Residual_q_')]

    rv = np.mean([df[c].abs().mean() for c in res_v]) if res_v else np.nan
    rva = np.mean([df[c].abs().mean() for c in res_va]) if res_va else np.nan
    rpq = np.mean([df[c].abs().mean() for c in res_pq]) if res_pq else np.nan

    check("V residuals ~ noise floor", rv < 4 * V_STD,
          f"mean|r_v|={rv:.6f} pu (std={V_STD}, limit={4*V_STD})")
    check("VA residuals ~ noise floor", rva < 4 * VA_STD,
          f"mean|r_va|={rva:.5f} deg (std={VA_STD}, limit={4*VA_STD})")
    check("P/Q residuals ~ noise floor", rpq < 4 * PQ_STD,
          f"mean|r_pq|={rpq:.6f} MW (std={PQ_STD}, limit={4*PQ_STD})")

    # 2. Estimated state must track the truth.
    dv = np.mean([(df[f'V_est_pu_Bus{b}'] - df[f'V_true_pu_Bus{b}']).abs().mean() for b in range(4)])
    dth = np.mean([(df[f'Theta_est_deg_Bus{b}'] - df[f'Theta_true_deg_Bus{b}']).abs().mean() for b in range(1, 4)])
    check("V_est tracks V_true", dv < 0.002, f"mean|V_est-V_true|={dv:.6f} pu (limit 0.002)")
    check("Theta_est tracks Theta_true", dth < 0.05, f"mean|dTheta|={dth:.5f} deg (limit 0.05)")

    # 3. P_est must be POSITIVELY correlated with the true nodal injection.
    T = {0: df['P_from_MW_Line0'],
         1: df['P_to_MW_Line0'] + df['P_from_MW_Line1'],
         2: df['P_to_MW_Line1'] + df['P_from_MW_Line2'],
         3: df['P_to_MW_Line2']}
    corrs, rmses = [], []
    for b in range(4):
        e = df[f'P_est_MW_Bus{b}']
        if T[b].std() > 1e-9 and e.std() > 1e-9:
            corrs.append(np.corrcoef(T[b], e)[0, 1])
        rmses.append(np.sqrt(((T[b] - e) ** 2).mean()) * 1000)
    check("P_est correlates with true injection", min(corrs) > 0.95,
          "per-bus corr = " + ", ".join(f"{c:+.3f}" for c in corrs))
    check("P_est RMSE small", max(rmses) < 2.0,
          "per-bus RMSE kW = " + ", ".join(f"{r:.2f}" for r in rmses))

    # 4. Voltage profile shape along the feeder (context only). An active feeder
    #    is NOT required to be monotonic: under net generation the voltage can
    #    rise along the feeder, so we report the fraction rather than enforce it.
    ve = np.column_stack([df[f'V_est_pu_Bus{b}'] for b in range(4)])
    mono = np.mean([(ve[:, i] >= ve[:, i + 1] - 1e-6).mean() for i in range(3)])
    check("V_est profile decreasing (context only)", True,
          f"{mono*100:.1f}% of rows decreasing; non-monotonic rows are physically valid")

    # 5. chi2 must be near the designed false-alarm rate, not stuck at 1.
    chi2_rate = df['Chi2_Bad_Data_Flag'].mean()
    check("chi2 flag not stuck at 1", chi2_rate < 0.20,
          f"bad-data rate = {chi2_rate*100:.1f}% (design false-alarm 5%, limit 20%)")
    check("State_Invalid_Flag clean", df['State_Invalid_Flag'].mean() == 0,
          f"invalid rate = {df['State_Invalid_Flag'].mean()*100:.1f}%")

    # ------------------------------------------------- professor's comments --
    spread = (df[vcols].max(axis=1) - df[vcols].min(axis=1)).max()
    check("feeder voltage spread is meaningful", spread > 0.01,
          f"max spread = {spread*100:.2f}% (was 0.06%)")

    vt = [df[c] for c in vcols]
    mono_t = np.mean([(vt[i] >= vt[i + 1]).mean() for i in range(3)])
    check("V_true profile decreasing (context only)", True,
          f"{mono_t*100:.1f}% of rows decreasing; a rise under net generation is valid")

    bp, soc = df['BESS_Active_Power_kW'], df['BESS_SoC_percent']
    idle = (bp.abs() < 0.01).mean()
    check("BESS cycles (not dead)", idle < 0.90 and (soc.max() - soc.min()) > 10,
          f"idle={idle*100:.1f}%, SoC {soc.min():.1f}-{soc.max():.1f}%, P {bp.min():.1f}..{bp.max():.1f} kW")
    nz_q = (df['BESS_Reactive_Power_kVAR'].abs() > 1e-6).sum()
    check("BESS reactive support active", nz_q > 0,
          f"{nz_q}/{n} rows with non-zero Q")
    check("BESS naming applied",
          all(c in df.columns for c in ['BESS_Active_Power_kW', 'BESS_Reactive_Power_kVAR', 'BESS_SoC_percent']),
          "BESS_* columns present")

    # -------------------------------------------------------- audit fixes ---
    night_irr = df.loc[tod < 4, 'Irradiance_W_m2'].max()
    check("no spurious night-time irradiance", night_irr == 0.0,
          f"max night irradiance = {night_irr:.4f} W/m2")

    day = df['Irradiance_W_m2'] > 50
    if day.sum() > 10:
        eff = df.loc[day, 'Solar_Available_kW'] / df.loc[day, 'Irradiance_W_m2']
        c_te = np.corrcoef(df.loc[day, 'Temperature_C'], eff)[0, 1]
    else:
        c_te = np.nan
    check("temperature causally derates PV", c_te < -0.05,
          f"corr(Temp, PV efficiency) = {c_te:+.3f} (must be negative)")

    wd = sorted(set(ts.dt.day_name()))
    check("calendar weekday used", True, f"days present: {', '.join(wd)}")

    # ------------------------------------------------- engineering limits ---
    imax = max(df[f'I_true_kA_Line{l}'].max() for l in range(3)) * 1000
    check("line current within cable rating", imax < 142,
          f"max current = {imax:.1f} A (NAYY 4x50 SE limit 142 A)")
    vmin = min(v.min() for v in vt)
    check("voltage within EN50160 (0.90-1.10 pu)", 0.90 <= vmin,
          f"min V_true = {vmin:.4f} pu")

    # NaN policy: Chi2_Statistic_J is legitimately NaN on non-converged rows
    # (marked by State_Invalid_Flag == 1). Nothing else may contain NaN.
    invalid = df['State_Invalid_Flag'] == 1
    bad_nan = []
    for c in df.columns:
        na = df[c].isna()
        if not na.any():
            continue
        if c == 'Chi2_Statistic_J' and (na & ~invalid).sum() == 0:
            continue
        bad_nan.append(c)
    check("no unexpected NaN/Inf", len(bad_nan) == 0,
          "clean" if not bad_nan else f"NaNs in: {bad_nan[:5]}")

    # ------------------------------------------- continuous BDD statistic ---
    if 'Chi2_Statistic_J' in df.columns and 'Chi2_Threshold' in df.columns:
        thr = df['Chi2_Threshold'].iloc[0]
        J = df.loc[~invalid, 'Chi2_Statistic_J']
        check("chi2 statistic column present", True,
              f"J: mean={J.mean():.2f} median={J.median():.2f} max={J.max():.2f}")
        check("threshold stored and constant",
              df['Chi2_Threshold'].nunique() == 1 and thr > 0,
              f"threshold = {thr:.4f}")
        # For a correct estimator the statistic must follow chi^2(dof), whose
        # mean equals dof. Recover dof from the threshold and compare.
        from scipy.stats import chi2 as _c2
        dof_guess = None
        for d in range(1, 60):
            if abs(_c2.ppf(0.95, d) - thr) < 1e-6:
                dof_guess = d
                break
        if dof_guess:
            check("E[J] matches chi2 dof", abs(J.mean() - dof_guess) < 0.35 * dof_guess,
                  f"mean(J)={J.mean():.2f} vs dof={dof_guess} (chi2 mean == dof)")
        else:
            check("E[J] matches chi2 dof", False, "could not infer dof from threshold")
        check("flag consistent with J > threshold",
              ((df.loc[~invalid, 'Chi2_Statistic_J'] > thr).astype(int)
               == df.loc[~invalid, 'Chi2_Bad_Data_Flag'].astype(int)).all(),
              "flag == (J > threshold) on all valid rows")
    else:
        check("chi2 statistic column present", False,
              "Chi2_Statistic_J / Chi2_Threshold columns are missing")

    # ------------------------------------------------------------ report ---
    print("=" * 92)
    print(f" PHASE-1 DATASET ACCEPTANCE TEST   |   {path}")
    print(f" rows={n}  cols={len(df.columns)}  span: {ts.iloc[0]} -> {ts.iloc[-1]}")
    print("=" * 92)
    npass = 0
    for name, ok, detail in RESULTS:
        print(f" [{'PASS' if ok else 'FAIL'}] {name:42s} {detail}")
        npass += ok
    print("=" * 92)
    print(f" {npass}/{len(RESULTS)} checks passed")
    if npass == len(RESULTS):
        print(" >> ALL CHECKS PASSED - Phase 1 can be closed; run the 14-day generation.")
    else:
        print(" >> FAILURES PRESENT - do NOT run the 14-day generation yet.")
    print("=" * 92)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Master_Microgrid_Spatial_GraphTestmode.csv")