# Phase 2 — Real-Time OT Link (IEC 61850-9-2LE)

The operational-technology (OT) layer of the testbed: a deterministic C
**publisher** that streams the Phase-1 ground truth as IEC 61850-9-2LE Sampled
Values (SV) at 4 kHz (80 samples/cycle @ 50 Hz), and a matching **subscriber**
that receives and reconstructs those streams. Timing is paced with
`mlockall`, `sched_setaffinity`, and `clock_nanosleep` (`TIMER_ABSTIME`).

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

## Subscriber (`sv_subscriber_advanced.c`)
The receiving end of the OT link. It listens on the process-bus interface,
identifies each measuring unit by its svID (`MU0_Grid`..`MU3_Load`), decodes the
64-byte ASDU payload (four currents then four voltages, INT32 + quality),
reverse-scales the samples to engineering units (currents /1000, voltages /100),
and writes the reconstructed four-bus state into a POSIX shared-memory region
(`/iec61850_grid_shm`) signalled by a semaphore (`/iec61850_grid_sem`). This is
the zero-copy IPC bridge to the higher-level analysis layer used in later
project phases; the C subscriber stays thin so the OT path remains fast.

```bash
# inside libiec61850/examples/sv_subscriber/
make
sudo ./sv_subscriber_advanced lo      # start BEFORE the publisher
```

## Validation
Timing/spectral/power-flow fidelity figures are produced by the scripts in
`../validation/` (RTOS jitter, FFT spectral fidelity, power-flow verification).