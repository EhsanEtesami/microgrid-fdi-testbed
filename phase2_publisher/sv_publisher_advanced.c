/*
 * =============================================================================
 * sv_publisher_advanced.c
 * Real-time IEC 61850-9-2LE Sampled Values (SV) publisher for the microgrid
 * cyber-physical testbed (Phase 2).
 * =============================================================================
 *
 * Purpose
 * -------
 * Replays the Phase-1 ground-truth dataset as four synchronised streams of
 * IEC 61850-9-2LE Sampled Values, one per bus measuring unit (MU), emulating
 * the operational-technology (OT) traffic a real substation process bus would
 * carry. Each MU publishes three-phase voltage and current samples at 4 kHz
 * (80 samples/cycle at 50 Hz).
 *
 * Waveform synthesis
 * ------------------
 * For each MU the per-second dataset values are linearly interpolated to the
 * 4 kHz sample instants and used to build an instantaneous three-phase signal
 *
 *     x_p(t) = sqrt(2) * X(t) * sin( omega0*t + theta_bus(t) - p*2*pi/3 )
 *
 * for phases p = 0,1,2, where X(t) is the interpolated RMS magnitude and
 * theta_bus(t) the interpolated bus voltage phase angle. Additive white
 * Gaussian measurement noise is applied to the magnitudes.
 *
 * Current model (feeder-CT convention)
 * ------------------------------------
 * The dataset provides feeder-segment (line) currents, not per-element
 * injection currents. Each MU therefore reports the current of the current
 * transformer on the feeder segment at its location:
 *     MU0 (Grid) -> Line0,  MU1 (PV) -> Line1,
 *     MU2 (BESS) -> Line2,  MU3 (Load) -> Line2.
 * On this 4-bus / 3-line radial feeder the BESS and Load MUs share the
 * terminal segment and therefore observe the same current. This is a
 * deliberate modelling choice consistent with the available data; recovering
 * true per-element injection currents would require phasor line currents in
 * Phase 1.
 *
 * Sample encoding
 * ---------------
 * Voltage samples are encoded as INT32 in units of 10 mV (x100) and current
 * samples in units of mA (x1000), consistent with common 9-2LE deployments.
 *
 * Real-time behaviour
 * -------------------
 * The loop pins itself to a CPU core, locks memory (mlockall), and paces
 * itself with clock_nanosleep(TIMER_ABSTIME). NOTE: it is intended to run on a
 * general-purpose Linux kernel (developed on Ubuntu under WSL2), which is NOT
 * a hard real-time OS; timing is best-effort and any missed deadline is
 * flagged by clearing the SV smpSynch bit rather than by dropping samples.
 *
 * Build & run
 * -----------
 *     make                                  # from examples/sv_publisher
 *     sudo chrt 98 ./sv_publisher_advanced lo <dataset.csv>
 *
 * Authors
 * -------
 * Ehsan Etesami and Mahsa Mirzaei, University of Genoa. Licensed under MIT.
 * =============================================================================
 */

#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "sv_publisher.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <signal.h>
#include <sys/mman.h>
#include <sched.h>
#include <stdint.h>

#define MAX_ROWS 1210000
#define MAX_LINE_LEN 4096
#define MAX_COLS 200

#define VOLTAGE_NOISE_STD 0.0005f  
#define CURRENT_NOISE_STD 0.001f   

#define FREQUENCY 50.0f
#define SAMPLES_PER_CYCLE 80
#define SAMPLES_PER_SEC 4000 
#define CYCLE_TIME_NS 250000 

#define V_BASE_LN_PEAK 326.5986f 
#define I_BASE_PEAK 1414.21356f

typedef struct {
    float v_pu[4];      
    float theta_deg[4]; 
    float i_ka[3];      
} GridSnapshot;

typedef struct {
    int i_offsets[4];
    int i_q_offsets[4];
    int v_offsets[4];
    int v_q_offsets[4];
} ASDU_Memory_Map;

GridSnapshot* dataset;
int total_seconds = 0;
volatile bool running = true;

/* -------------------------------------------------------------------------
 * Optional validation "tap".
 * When a tap file is given on the command line, the exact samples that are
 * published are also recorded to an in-RAM buffer and written to CSV on exit.
 * This provides a reproducible, capture-independent record of the published
 * stream for the Phase-2 validation scripts. It is DISABLED by default, so the
 * real-time path is byte-for-byte unchanged when no tap file is requested. To
 * keep the real-time loop free of disk I/O, samples are stored in a
 * pre-allocated (and mlock'd) buffer during streaming and flushed afterwards.
 * ------------------------------------------------------------------------- */
typedef struct {
    uint64_t t_mono_ns;   /* publish-cycle timestamp (CLOCK_MONOTONIC)        */
    uint16_t smp_cnt;     /* sample counter within the second (0..3999)       */
    int32_t  sec;         /* dataset second index                             */
    uint8_t  mu;          /* measuring unit 0..3                              */
    uint8_t  dl_missed;   /* 1 if this cycle missed its deadline              */
    int32_t  va, vb, vc;  /* published voltage samples (INT32, 10 mV units)   */
    int32_t  ia, ib, ic;  /* published current samples (INT32, mA units)      */
    float    v_peak_ref;  /* pre-noise reference peak L-N voltage [V]         */
    float    i_peak_ref;  /* pre-noise reference peak current [A]             */
    float    theta_deg;   /* interpolated bus voltage angle [deg]             */
} TapRow;

TapRow*  tap_buf = NULL;   /* NULL => tapping disabled */
uint64_t tap_cap = 0;      /* capacity in rows */
uint64_t tap_len = 0;      /* rows currently used */

/* Fast, Lock-Free PRNG for RTOS to prevent glibc Mutex bottlenecks */
static uint32_t prng_seed = 123456789;
static inline float fast_rand_float() {
    prng_seed = (1103515245 * prng_seed + 12345) & 0x7FFFFFFF;
    return (float)prng_seed / (float)0x7FFFFFFF;
}

void sigint_handler(int signal) {
    printf("\n[!] Interrupt caught. Safely releasing OT sockets and physical RAM lock...\n");
    running = false;
}

/* Additive white Gaussian measurement noise.
 *
 * A zero-mean normal sample is drawn with the Box-Muller transform and added
 * to the signal. Its standard deviation is 'std_dev' expressed as a fraction
 * of the nominal peak 'base_amplitude', so the noise floor is a fixed fraction
 * of full scale (a standard model of instrument/quantisation uncertainty).
 * This is generic sensor noise; it is NOT a physical thermal-noise model. */
static inline float inject_measurement_noise(float signal_value, float base_amplitude, float std_dev) {
    float u1 = fast_rand_float();
    float u2 = fast_rand_float();
    if (u1 <= 1e-7f) u1 = 1e-7f;
    float z0 = sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
    return signal_value + (z0 * std_dev * base_amplitude);
}

void preload_massive_dataset(const char* filepath) {
    FILE* file = fopen(filepath, "r");
    if (!file) {
        perror("[!] CRITICAL: Failed to open CSV dataset file");
        exit(EXIT_FAILURE);
    }

    dataset = (GridSnapshot*)calloc(MAX_ROWS, sizeof(GridSnapshot));
    if (!dataset) {
        perror("[!] CRITICAL: Memory allocation failed");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    char line[MAX_LINE_LEN];
    if (fgets(line, sizeof(line), file) == NULL) {
        fclose(file);
        exit(EXIT_FAILURE);
    }

    int col_idx = 0;
    int v_idx[4] = {-1, -1, -1, -1};
    int theta_idx[4] = {-1, -1, -1, -1};
    int i_idx[3] = {-1, -1, -1};
    
    char* strtok_saveptr = NULL;
    char* token = strtok_r(line, ",", &strtok_saveptr);
    
    while (token != NULL) {
        token[strcspn(token, "\r\n")] = 0; 
        for (int b = 0; b < 4; b++) {
            char v_col[64], t_col[64]; 
            snprintf(v_col, sizeof(v_col), "V_true_pu_Bus%d", b);
            snprintf(t_col, sizeof(t_col), "Theta_true_deg_Bus%d", b);
            if (strcmp(token, v_col) == 0) v_idx[b] = col_idx;
            if (strcmp(token, t_col) == 0) theta_idx[b] = col_idx;
        }
        for (int l = 0; l < 3; l++) {
            char i_col[64];
            snprintf(i_col, sizeof(i_col), "I_true_kA_Line%d", l);
            if (strcmp(token, i_col) == 0) i_idx[l] = col_idx;
        }
        col_idx++;
        token = strtok_r(NULL, ",", &strtok_saveptr);
    }

    printf("[i] Parsing Data Payload into RAM with Additive Noise mapping...\n");
    
    while (fgets(line, sizeof(line), file) && total_seconds < MAX_ROWS) {
        char* raw_ptrs[MAX_COLS];
        int current_col = 0;
        char* rest = line;
        char* token_val;
        char* state_ptr = NULL;
        
        while ((token_val = strtok_r(rest, ",", &state_ptr))) {
            if (current_col < MAX_COLS) raw_ptrs[current_col] = token_val;
            current_col++;
            rest = NULL; 
        }

        for (int b = 0; b < 4; b++) {
            if (v_idx[b] != -1) dataset[total_seconds].v_pu[b] = strtof(raw_ptrs[v_idx[b]], NULL);
            if (theta_idx[b] != -1) dataset[total_seconds].theta_deg[b] = strtof(raw_ptrs[theta_idx[b]], NULL);
        }
        for (int l = 0; l < 3; l++) {
            if (i_idx[l] != -1) dataset[total_seconds].i_ka[l] = strtof(raw_ptrs[i_idx[l]], NULL);
        }
        total_seconds++;
    }
    fclose(file);
    printf("[+] SUCCESS: Pre-loaded %d seconds into Physical RAM.\n", total_seconds);
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 5) {
        printf("Usage: sudo chrt 98 %s <interface> <dataset.csv> [tap.csv] [tap_seconds]\n", argv[0]);
        printf("       [tap.csv]      optional: record published samples for validation\n");
        printf("       [tap_seconds]  optional: seconds to record (default 20)\n");
        return EXIT_FAILURE;
    }

    /* Optional validation tap (see TapRow above). Disabled unless a path is given. */
    const char* tap_path = (argc >= 4) ? argv[3] : NULL;
    int tap_seconds = (argc == 5) ? atoi(argv[4]) : 20;
    if (tap_seconds < 1) tap_seconds = 1;

    /* mlockall MUST be called before calloc/malloc to prevent lazy page-faults */
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("[!] WARNING: mlockall failed. Kernel may page-fault.");
    }

    const char* interface = argv[1];
    preload_massive_dataset(argv[2]);
    signal(SIGINT, sigint_handler);

    /* Allocate the tap buffer (if requested) before the real-time loop so that
     * no allocation happens on the hot path. mlockall(MCL_FUTURE) keeps it
     * resident. Size = tap_seconds * 4000 cycles/s * 4 MUs. */
    if (tap_path) {
        tap_cap = (uint64_t)tap_seconds * SAMPLES_PER_SEC * 4;
        tap_buf = (TapRow*)calloc(tap_cap, sizeof(TapRow));
        if (!tap_buf) {
            fprintf(stderr, "[!] WARNING: tap buffer allocation failed; continuing without tap.\n");
            tap_cap = 0;
        } else {
            printf("[i] Validation tap enabled: up to %d s -> '%s' (%.1f MB buffer).\n",
                   tap_seconds, tap_path, (double)(tap_cap * sizeof(TapRow)) / 1e6);
        }
    }

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(1, &cpuset);
    if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) != 0) {
        perror("[!] WARNING: Failed to pin thread to CPU core.");
    }

    SVPublisher pubs[4];
    SVPublisher_ASDU asdus[4];
    ASDU_Memory_Map asdu_maps[4];
    const char* svID_names[4] = {"MU0_Grid", "MU1_PV", "MU2_BESS", "MU3_Load"};

    for (int b = 0; b < 4; b++) {
        pubs[b] = SVPublisher_createEx(NULL, interface, false);
        if (!pubs[b]) exit(EXIT_FAILURE);
        
        asdus[b] = SVPublisher_addASDU(pubs[b], svID_names[b], NULL, 1);

        for(int phase = 0; phase < 4; phase++) {
            asdu_maps[b].i_offsets[phase] = SVPublisher_ASDU_addINT32(asdus[b]);
            asdu_maps[b].i_q_offsets[phase] = SVPublisher_ASDU_addQuality(asdus[b]);
        }
        for(int phase = 0; phase < 4; phase++) {
            asdu_maps[b].v_offsets[phase] = SVPublisher_ASDU_addINT32(asdus[b]);
            asdu_maps[b].v_q_offsets[phase] = SVPublisher_ASDU_addQuality(asdus[b]);
        }

        SVPublisher_ASDU_setSmpCntWrap(asdus[b], 4000);
        SVPublisher_ASDU_setSmpMod(asdus[b], IEC61850_SV_SMPMOD_PER_NOMINAL_PERIOD);
        SVPublisher_ASDU_setSmpRate(asdus[b], SAMPLES_PER_CYCLE);
        SVPublisher_setupComplete(pubs[b]);
    }

    struct timespec next_wakeup, now;
    clock_gettime(CLOCK_MONOTONIC, &next_wakeup);
    
    uint16_t smpCnt = 0;
    int current_second = 0;

    printf("[!] Starting 4kHz Multi-MU Real-Time Streaming on %s...\n", interface);

    while (running && current_second < (total_seconds - 1)) {
        clock_gettime(CLOCK_MONOTONIC, &now);
        bool deadline_missed = (now.tv_sec > next_wakeup.tv_sec || 
                               (now.tv_sec == next_wakeup.tv_sec && now.tv_nsec > next_wakeup.tv_nsec));

        float fraction = (float)smpCnt / (float)SAMPLES_PER_SEC;

        for (int b = 0; b < 4; b++) {
            SVPublisher_ASDU_setSmpSynch(asdus[b], deadline_missed ? 0 : 1);

            /* Linear interpolation of the bus voltage magnitude between the two
             * bracketing 1-second samples (fraction in [0,1) resets each second). */
            float v_pu_interp = dataset[current_second].v_pu[b] +
                               (dataset[current_second+1].v_pu[b] - dataset[current_second].v_pu[b]) * fraction;

            /* Bus voltage phase angle theta_bus(t), obtained by the SAME linear
             * interpolation as the magnitude. This replaces an earlier running
             * phase accumulator: the two are mathematically equivalent, but the
             * direct interpolation (i) matches the reported waveform model
             * v(t) = sqrt(2) * V(t) * sin(omega0*t + theta_bus(t)) exactly, and
             * (ii) avoids the round-off drift a float accumulator would incur
             * over the ~4.8e9 additions of a 14-day, 4 kHz stream. The bus
             * angles here are small (< 1 deg), so no phase wrapping arises. */
            float prev_deg = dataset[current_second].theta_deg[b];
            float next_deg = dataset[current_second+1].theta_deg[b];
            float theta_interp_rad = (prev_deg + (next_deg - prev_deg) * fraction) * (float)(M_PI / 180.0);

            /* Current source for this measuring unit. The dataset provides line
             * (feeder-segment) currents, so each MU reports the current of the
             * feeder CT at its location (see file header, "Current model"):
             *   MU0 (Grid) -> Line0,  MU1 (PV) -> Line1,
             *   MU2 (BESS) -> Line2,  MU3 (Load) -> Line2 (shared terminal segment). */
            int line_idx;
            if (b == 0) line_idx = 0;
            else if (b == 1) line_idx = 1;
            else line_idx = 2;             

            float i_ka_interp = dataset[current_second].i_ka[line_idx] + 
                               (dataset[current_second+1].i_ka[line_idx] - dataset[current_second].i_ka[line_idx]) * fraction;

            /* Add Gaussian measurement noise to the interpolated magnitudes. */
            float v_mag = inject_measurement_noise(v_pu_interp * V_BASE_LN_PEAK, V_BASE_LN_PEAK, VOLTAGE_NOISE_STD);
            float i_mag = inject_measurement_noise(i_ka_interp * I_BASE_PEAK, I_BASE_PEAK, CURRENT_NOISE_STD);

            /* Instantaneous phase = nominal 50 Hz carrier + interpolated bus
             * angle. Over one second the carrier advances 2*pi*50 = 100*pi rad
             * (exactly 50 cycles), so it is continuous across the 1-second
             * boundary where 'fraction' resets to 0. */
            float omega_t_nominal = 2.0f * (float)M_PI * FREQUENCY * fraction;
            float total_phase = omega_t_nominal + theta_interp_rad;

            int32_t v_a = (int32_t)(v_mag * sinf(total_phase) * 100.0f);
            int32_t v_b = (int32_t)(v_mag * sinf(total_phase - (2.0f*(float)M_PI/3.0f)) * 100.0f);
            int32_t v_c = (int32_t)(v_mag * sinf(total_phase + (2.0f*(float)M_PI/3.0f)) * 100.0f);

            int32_t i_a = (int32_t)(i_mag * sinf(total_phase) * 1000.0f);
            int32_t i_b = (int32_t)(i_mag * sinf(total_phase - (2.0f*(float)M_PI/3.0f)) * 1000.0f);
            int32_t i_c = (int32_t)(i_mag * sinf(total_phase + (2.0f*(float)M_PI/3.0f)) * 1000.0f);

            int32_t current_payload[4] = {i_a, i_b, i_c, 0};
            int32_t voltage_payload[4] = {v_a, v_b, v_c, 0};

            for(int phase = 0; phase < 4; phase++) {
                SVPublisher_ASDU_setINT32(asdus[b], asdu_maps[b].i_offsets[phase], current_payload[phase]);
                SVPublisher_ASDU_setQuality(asdus[b], asdu_maps[b].i_q_offsets[phase], 0x0000);
            }
            for(int phase = 0; phase < 4; phase++) {
                SVPublisher_ASDU_setINT32(asdus[b], asdu_maps[b].v_offsets[phase], voltage_payload[phase]);
                SVPublisher_ASDU_setQuality(asdus[b], asdu_maps[b].v_q_offsets[phase], 0x0000);
            }

            SVPublisher_ASDU_setSmpCnt(asdus[b], smpCnt);
            SVPublisher_publish(pubs[b]);

            /* Validation tap: store the exact samples just published, plus the
             * pre-noise reference magnitudes, without any disk I/O on this path. */
            if (tap_buf && tap_len < tap_cap) {
                TapRow* r = &tap_buf[tap_len++];
                r->t_mono_ns = (uint64_t)now.tv_sec * 1000000000ULL + (uint64_t)now.tv_nsec;
                r->smp_cnt   = smpCnt;
                r->sec       = current_second;
                r->mu        = (uint8_t)b;
                r->dl_missed = deadline_missed ? 1u : 0u;
                r->va = v_a; r->vb = v_b; r->vc = v_c;
                r->ia = i_a; r->ib = i_b; r->ic = i_c;
                r->v_peak_ref = v_pu_interp * V_BASE_LN_PEAK;
                r->i_peak_ref = i_ka_interp * I_BASE_PEAK;
                r->theta_deg  = theta_interp_rad * (float)(180.0 / M_PI);
            }
        }

        smpCnt++;
        if (smpCnt >= SAMPLES_PER_SEC) {
            smpCnt = 0;
            current_second++;
        }

        if (deadline_missed) {
            next_wakeup = now;
            next_wakeup.tv_nsec += CYCLE_TIME_NS;
            if (next_wakeup.tv_nsec >= 1000000000L) {
                next_wakeup.tv_nsec -= 1000000000L;
                next_wakeup.tv_sec++;
            }
        } else {
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_wakeup, NULL);
            next_wakeup.tv_nsec += CYCLE_TIME_NS;
            if (next_wakeup.tv_nsec >= 1000000000L) {
                next_wakeup.tv_nsec -= 1000000000L;
                next_wakeup.tv_sec++;
            }
        }
    }

    printf("\n[i] Cleaning up OT infrastructure...\n");

    /* Flush the validation tap (if enabled) after the real-time loop has ended,
     * so that disk I/O never perturbs the streaming timing. */
    if (tap_buf) {
        printf("[i] Writing %llu tapped samples to '%s'...\n",
               (unsigned long long)tap_len, tap_path);
        FILE* tf = fopen(tap_path, "w");
        if (tf) {
            fprintf(tf, "t_mono_ns,smp_cnt,sec,mu,dl_missed,"
                        "va,vb,vc,ia,ib,ic,v_peak_ref,i_peak_ref,theta_deg\n");
            for (uint64_t k = 0; k < tap_len; k++) {
                TapRow* r = &tap_buf[k];
                fprintf(tf, "%llu,%u,%d,%u,%u,%d,%d,%d,%d,%d,%d,%.6f,%.6f,%.6f\n",
                        (unsigned long long)r->t_mono_ns, r->smp_cnt, r->sec, r->mu, r->dl_missed,
                        r->va, r->vb, r->vc, r->ia, r->ib, r->ic,
                        r->v_peak_ref, r->i_peak_ref, r->theta_deg);
            }
            fclose(tf);
            printf("[+] Tap written.\n");
        } else {
            fprintf(stderr, "[!] WARNING: could not open tap file for writing.\n");
        }
        free(tap_buf);
    }

    for (int b = 0; b < 4; b++) {
        SVPublisher_destroy(pubs[b]);
    }
    free(dataset);
    return EXIT_SUCCESS;
}