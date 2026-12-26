# A Cyber-Physical Testbed for FDI Attack Detection in Smart Microgrids

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC--BY--4.0-lightgrey.svg)](data/README.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21611373.svg)](https://doi.org/10.5281/zenodo.21611373)

A reproducible, physically consistent testbed for studying **stealthy False
Data Injection (FDI) attacks** against smart-microgrid state estimation. It
couples a statistically validated physical ground truth with real IEC 61850-9-2LE
process-bus traffic, providing an end-to-end path from the power-system physics
to the network packet. The repository contains two complementary components: the
**topological digital twin** that generates the ground-truth dataset, and the
**real-time OT link** (an IEC 61850-9-2LE publisher and subscriber) that streams
and reconstructs it on the wire.

> **What this enables.** The dataset, the baseline measurement Jacobian, and the
> live SV stream together support downstream research such as FDI-attack
> synthesis against the bad-data detector, poisoned-traffic generation, and the
> training and evaluation of learning-based detectors — each of which can build
> directly on the artifacts provided here.

---

## Overview

A 0.4 kV radial microgrid (Grid, PV, BESS, Load; NAYY 4x50 SE cables) is
modelled in `pandapower`. For every 1-second step over 14 days we solve a
Newton-Raphson power flow, run a **PMU-based Weighted Least Squares (WLS) state
estimation**, and evaluate a **chi-squared Bad Data Detector (BDD)**. The result
is a 1.2 M-row, physically consistent ground-truth dataset plus the baseline
measurement Jacobian **H**, which enables the design of stealthy attacks that
remain within the detector's null space.

```

> **Attack and detection code.** The companion repository
> [microgrid-fdi-attack-detection](https://github.com/MahsaMirzaei1997/microgrid-fdi-attack-detection)
> contains the stealthy FDI attack generation and the machine-learning detectors that build on this testbed.

```

                Phase 1: Digital Twin (Python / pandapower)
  irradiance, temperature, load, BESS
        └─► power flow ─► PMU WLS state estimation ─► chi^2 BDD
       │                                                        │
       ▼                                                        ▼
  Master_Microgrid_Spatial_Graph.csv  +  jacobian_matrix.npy (H)
       │
       ▼
                Phase 2: OT Link (C / libiec61850)
  CSV ─► IEC 61850-9-2LE Sampled Values @ 4 kHz ─► network (lo)
       publisher ─────────────────────────────────────────► subscriber
                                                    (decode + shared-memory bridge)
```

## Repository layout

```
.
├── phase1_digital_twin/
│   ├── digital_twin_generator.py   # generates the dataset + H  (main artifact)
│   └── jacobian_matrix.npy         # baseline measurement Jacobian (regenerated)
├── phase2_publisher/
│   ├── sv_publisher_advanced.c     # real-time SV publisher (+ optional validation tap)
│   ├── sv_subscriber_advanced.c    # SV subscriber: 4-MU decode + shared-memory bridge
│   └── README.md
├── validation/
│   ├── phase1_paper_validation.py  # 4 evidence families + paper figures/tables
│   ├── validate_phase1_dataset.py  # 25-check PASS/FAIL acceptance test
│   ├── phase2_publisher_validation.py # publisher timing/spectral/fidelity
│   ├── phase2_closed_loop_validation.py # publisher vs subscriber (closed loop)
│   └── diagnose_se_convention.py   # empirical SE sign-convention diagnostic
├── figures/                        # generated EPS/PDF/PNG figures
├── docs/
│   └── DATASHEET.md                # formal dataset datasheet
├── data/
│   └── README.md                   # dataset lives on Zenodo; how to regenerate
├── requirements.txt
├── CITATION.cff
├── LICENSE                         # MIT (code)
└── .gitignore
```

## Quick start

```bash
# 1. environment
python3 -m venv labenv1 && source labenv1/bin/activate
pip install -r requirements.txt

# 2. regenerate the dataset (deterministic; ~20 h, ~1.8 GB)
cd phase1_digital_twin
#    set TEST_MODE = False in the script for the full run,
#    or leave TEST_MODE = True for a fast 2-day / 5-min preview
python3 digital_twin_generator.py

# 3. validate
cd ../validation
python3 validate_phase1_dataset.py ../phase1_digital_twin/Master_Microgrid_Spatial_Graph.csv
python3 phase1_paper_validation.py  ../phase1_digital_twin/Master_Microgrid_Spatial_Graph.csv \
        ../phase1_digital_twin/jacobian_matrix.npy
```

Don't want to wait 20 h? Keep `TEST_MODE = True` (a 576-row preview) or download
the published dataset from Zenodo (see `data/README.md`).

## Validation at a glance

**Phase 1 — dataset** (all 1,209,600 rows, `validation/phase1_paper_validation.py`):

| Family | Metric | Result |
|---|---|---|
| Physical fidelity | losses ≥ 0 / EN 50160 band | 100 % / pass |
| Estimator statistics | mean *J* vs dof (14) | 14.003 |
| Estimator statistics | KS test *J* ~ χ²(14) | p = 0.431 |
| Estimator statistics | false-alarm rate | 4.98 % (design 5 %) |
| Domain plausibility | corr(temperature, PV efficiency) | −0.591 |
| Observability | rank(*H*) / condition number | 7/7 / κ = 5.72 |

**Phase 2 — publisher** (in-publisher tap + Wireshark capture, `validation/phase2_publisher_validation.py`):

| Family | Metric | Result |
|---|---|---|
| Amplitude fidelity | max RMS error (V / I) | 0.00 % / 0.28 % |
| Spectral fidelity | fundamental / THD | 50.00 Hz / 0.004 % |
| Three-phase balance | max residual | 0.002 % |
| On-wire (Wireshark) | packets / rate | 376,092 all-SV / 15,993 pkt·s⁻¹ |
| Timing (full) | mean / long-run mean | 250.10 µs / 250.099 µs (drift-free) |
| Timing (full) | p99.9 / max / deadline-met | 389 µs / 1665 µs / 51.6 % |

> The timing tail is reported without filtering: the mean cadence is exact and
> drift-free, but the publisher runs on a general-purpose kernel (Ubuntu WSL2),
> not a hard real-time OS, so worst-case jitter is significant. This is a
> property of the environment, reported in full rather than hidden.

**Phase 2 — closed loop** (publisher tap vs subscriber tap, `validation/phase2_closed_loop_validation.py`): the RMS voltage and current the subscriber reconstructs from the wire match the published values for every MU, giving a lossless publish → wire → receive → reconstruct chain (max |ΔV| = 0.000 %, max |ΔI| = 0.000 %).

## Key design decisions (documented in the generator header)

- **PMU-based state estimation.** The publisher streams synchronised phasors,
  so the estimator uses direct voltage-angle (`va`) measurements. On this
  resistive LV feeder (R/X ≈ 7.7) angle-only estimation is otherwise poorly
  observable.
- **Measurement sign convention.** Bus P/Q measurements are supplied to the
  estimator consumption-positive, while the exported `P_est`/`Q_est` columns use
  the injection-positive (generation-positive) convention, so a positive value at
  the PV bus denotes generation. The convention was fixed empirically
  (`validation/diagnose_se_convention.py`) because the library documentation is
  version-inconsistent.
- **Continuous BDD.** The dataset stores the continuous chi-squared statistic
  *J* and its threshold, not just a binary flag, so stealthy-attack studies can
  measure the margin to detection.

See `docs/DATASHEET.md` for the full column dictionary and known limitations.

## How to cite

See `CITATION.cff` (GitHub renders a "Cite this repository" button). Please also
cite the dataset via its Zenodo DOI ([10.5281/zenodo.21611373](https://doi.org/10.5281/zenodo.21611373)).

## License

Code: **MIT** (`LICENSE`). Dataset: **CC-BY-4.0** (`data/README.md`).

## Authors

Ehsan Etesami and Mahsa Mirzaei — University of Genoa. Supervised by
Prof. Mansueto Rossi and Prof. Giovanni Gaggero.
