# Phase 2 — Real-Time OT Publisher (IEC 61850-9-2LE)

A deterministic C publisher that streams the Phase-1 ground-truth CSV as
IEC 61850-9-2LE Sampled Values (SV) at 4 kHz (80 samples/cycle @ 50 Hz), with
RTOS guarantees (`mlockall`, `sched_setaffinity`, `clock_nanosleep` with
`TIMER_ABSTIME`).

## Status
Validated. The publisher synthesises the waveform from directly interpolated
bus voltage angles (drift-free), applies additive white Gaussian measurement
noise, and encodes samples per 9-2LE. It carries an optional, off-by-default
validation tap (a 3rd command-line argument) that records the exact published
samples for `../validation/phase2_publisher_validation.py`. Content fidelity,
spectral purity and three-phase balance are essentially exact; timing is
best-effort on a non-real-time kernel and is reported honestly (see the main
README).

## Build & run
The publisher is built against the `libiec61850` library and lives, on the
development machines, under `libiec61850/examples/sv_publisher/`. `libiec61850`
is an external dependency and is **not** vendored here.

```bash
# inside libiec61850/examples/sv_publisher/
make                       # LDLIBS must include -lm
sudo chrt 98 ./sv_publisher lo <dataset_filename.csv>
```
The binary runs with FIFO real-time priority 98, bound to the loopback
interface `lo`, per the 9-2LE timing constraints.

## Validation
Timing/spectral/power-flow fidelity figures are produced by the scripts in
`../validation/` (RTOS jitter, FFT spectral fidelity, power-flow verification).
