# Datasheet — Microgrid FDI Testbed Dataset (Phase 1)

Following the "Datasheets for Datasets" convention (Gebru et al., 2021).

## Motivation
- **Purpose.** Provide a physically consistent ground-truth dataset of a smart
  microgrid's cyber-physical state, as the foundation for synthesizing and
  detecting stealthy False Data Injection (FDI) attacks against Weighted Least
  Squares (WLS) state estimation and chi-squared Bad Data Detection (BDD).
- **Created by.** Ehsan Etesami and Mahsa Mirzaei, University of Genoa, as part
  of a curricular internship supervised by Prof. Mansueto Rossi and
  Prof. Giovanni Gaggero.

## Composition
- **Instances.** One row per 1-second time step over 14 days = 1,209,600 rows,
  83 columns.
- **Underlying system.** A 0.4 kV radial low-voltage feeder with 4 buses
  (Grid, PV, BESS, Load) connected by NAYY 4x50 SE cables (total 300 m),
  modelled in `pandapower`.
- **Feature groups (columns).**
  - Environment/operation: irradiance, temperature, loads, PV, BESS active /
    reactive / SoC.
  - True physical state: per-bus voltage magnitude & angle, per-line currents
    and power flows (`*_true`).
  - Estimated state (PMU-based WLS): per-bus `V_est`, `Theta_est`, `P_est`,
    `Q_est`; per-line estimated flows.
  - Measurement residuals: `Residual_*` per measurement.
  - Detector: `Chi2_Statistic_J` (continuous), `Chi2_Threshold`,
    `Chi2_Bad_Data_Flag` (1 = anomaly), `State_Invalid_Flag`.
  - Labels: `CB_Status`, `Attack_Label` (all 0 in this clean baseline;
    no attacks are injected in this release).
- **Missing values.** `Chi2_Statistic_J` is `NaN` only where the estimator did
  not converge (marked by `State_Invalid_Flag = 1`); the clean baseline has
  none.

## Collection / Generation
- **Process.** Newton-Raphson power flow per step, then PMU-based WLS state
  estimation (voltage magnitude, voltage angle, and P/Q measurements), then the
  analytic chi-squared statistic. Fully synthetic; no human-subject or personal
  data.
- **Reproducibility.** Deterministic given the fixed seed (42). Regenerate with
  `phase1_digital_twin/digital_twin_generator.py` (`TEST_MODE = False`).
  Runtime ≈ 20 h on a laptop CPU; output ≈ 1.8 GB.

## Validation (see `validation/phase1_paper_validation.py`)
Computed on all 1,209,600 rows:
| Family | Metric | Value |
|---|---|---|
| Physical | feeder losses >= 0 | 100.00 % |
| Physical | voltage band | [0.9534, 1.0000] pu (within EN 50160) |
| Physical | radial monotonicity | 100.00 % |
| Estimator | mean J vs dof (14) | 14.003 |
| Estimator | KS test J~chi2(14) | stat 0.0008, p 0.431 |
| Estimator | false-alarm rate | 4.98 % (design 5 %) |
| Domain | temp -> PV eff. correlation | -0.591 |
| Observability | H rank / condition | 7/7 full, kappa = 5.72 |

## Recommended Uses & Limitations
- **Intended.** Benchmarking FDI attack synthesis and ML/graph-based detectors
  against a physically consistent, fully observable baseline.
- **Known limitations (state explicitly in any publication).**
  - Quasi-steady-state: a sequence of power flows, not an electromagnetic /
    frequency-dynamic simulation; no inertia or transient dynamics.
  - Balanced, fundamental-frequency (50 Hz) only; no harmonics or unbalance.
  - Fixed radial topology (`CB_Status` constant).
  - Synthetic sinusoidal weather, not measured meteorological data.

## Distribution & License
- **Code.** MIT (this repository).
- **Dataset.** CC-BY-4.0, published on Zenodo (DOI: 10.5281/zenodo.21611373).
