# Phase 2 — Real-Time OT Publisher (IEC 61850-9-2LE)

A deterministic C publisher that streams the Phase-1 ground-truth CSV as
IEC 61850-9-2LE Sampled Values (SV) at 4 kHz (80 samples/cycle @ 50 Hz), with
RTOS guarantees (`mlockall`, `sched_setaffinity`, `clock_nanosleep` with
`TIMER_ABSTIME`).

## Status
`sv_publisher_advanced.c` here is the **current baseline**. It is being
finalized as part of the Phase-2 work (formula-notation fix and validation
cleanup) before the joint Phase-1+2 paper. Treat this folder as under active
revision.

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
