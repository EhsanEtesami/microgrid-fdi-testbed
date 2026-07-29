/*
 * =============================================================================
 * sv_subscriber_advanced.c
 * IEC 61850-9-2LE Sampled Values subscriber for the microgrid cyber-physical
 * testbed: the receiving end of the operational-technology (OT) link.
 * =============================================================================
 *
 * Role in the testbed
 * -------------------
 * This process is the counterpart of `sv_publisher_advanced.c`. It listens on
 * the process-bus interface, decodes the Sampled Values (SV) frames of ALL four
 * measuring units (MU0..MU3), reverse-scales the integer samples back to
 * engineering units, and exposes the reconstructed instantaneous measurements
 * through a POSIX shared-memory region guarded by a semaphore.
 *
 * This shared-memory region is the zero-copy IPC bridge to the analysis /
 * attack layer (a separate Python process in later project phases): the C side
 * performs only fast, deterministic packet reception and decoding, while the
 * higher-level logic reads the shared memory when signalled. Keeping the C
 * subscriber thin preserves its timing behaviour and cleanly separates the
 * real-time OT path from the analysis path.
 *
 * Per-MU reconstruction
 * ----------------------
 * Each measuring unit is identified by its svID and written into a dedicated
 * per-MU slot, so the full four-bus system state is reconstructed rather than a
 * single aliased stream.
 *
 * Wire format (must match the publisher, 64-byte ASDU payload)
 * -----------------------------------------------------------
 * Per ASDU: four currents (A,B,C,N) then four voltages (A,B,C,N); each channel
 * is an INT32 sample followed by a 32-bit quality field. Byte offsets:
 *     I_A  0   I_B  8   I_C 16   I_N 24     (quality at +4 of each)
 *     V_A 32   V_B 40   V_C 48   V_N 56     (quality at +4 of each)
 * Currents are encoded in mA (divide by 1000), voltages in 10 mV units
 * (divide by 100).
 *
 * Build & run
 * -----------
 *     make                          # from examples/sv_subscriber
 *     sudo ./sv_subscriber_advanced [interface] [--debug] [--tap <file> [--tap-seconds <n>]]
 *
 * With --debug the subscriber prints one health line per second. With
 * --tap <file> it records the decoded samples to a CSV (default 20 s) so the
 * closed-loop validation can compare received against published values.
 * Without either flag the process is silent and simply maintains the bridge.
 *
 * The Python bridge attaches to the shared memory "/iec61850_grid_shm" and the
 * semaphore "/iec61850_grid_sem".
 *
 * Authors
 * -------
 * Ehsan Etesami and Mahsa Mirzaei, University of Genoa. Licensed under MIT.
 * =============================================================================
 */

#include "sv_subscriber.h"
#include "hal_thread.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <signal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <semaphore.h>
#include <unistd.h>

/* Sample scaling, inverse of the publisher's INT32 encoding. */
#define I_SCALE 1000.0f     /* mA      -> A */
#define V_SCALE 100.0f      /* 10 mV   -> V */

/* Byte offsets of the eight channels within the ASDU payload. */
#define OFF_IA 0
#define OFF_IB 8
#define OFF_IC 16
#define OFF_IN 24
#define OFF_VA 32
#define OFF_VB 40
#define OFF_VC 48
#define OFF_VN 56
#define MIN_PAYLOAD 64

/* Per-MU reconstructed measurement slot, published into shared memory. */
typedef struct {
    float    v_a, v_b, v_c, v_n;
    float    i_a, i_b, i_c, i_n;
    uint32_t q_v, q_i;
    uint16_t smp_cnt;
    uint8_t  fresh;             /* set to 1 on each update */
} MuSlot;

/* The full four-bus reconstructed state shared with the analysis layer. */
typedef struct {
    MuSlot   mu[4];
    uint64_t update_count;     /* total ASDUs decoded, for freshness checks */
} SharedGrid;

static const char* SVID[4] = { "MU0_Grid", "MU1_PV", "MU2_BESS", "MU3_Load" };

static volatile int running = 1;
static SharedGrid* shm_ptr = NULL;
static sem_t*      sync_sem = NULL;

/* -------------------------------------------------------------------------
 * Optional validation tap.
 * When a tap file is given, every decoded sample is also stored in an in-RAM
 * buffer and written to CSV on exit. This records what the subscriber
 * reconstructs from the wire, so a closed-loop validation can compare the
 * received samples against the published ground truth. Disabled by default;
 * the shared-memory bridge behaviour is unchanged when no tap is requested.
 * The buffer is filled only from the single receiver callback thread, and is
 * flushed after the receiver has stopped, so no locking is required.
 * ------------------------------------------------------------------------- */
typedef struct {
    uint16_t smp_cnt;
    uint8_t  mu;
    int32_t  va, vb, vc;
    int32_t  ia, ib, ic;
} SubTapRow;

static SubTapRow* tap_buf = NULL;
static uint64_t   tap_cap = 0;
static uint64_t   tap_len = 0;

static void sigint_handler(int signalId) { (void)signalId; running = 0; }

/* Map an svID string to its MU slot index, or -1 if it is not one of ours. */
static int mu_index_of(const char* svid) {
    if (svid == NULL) return -1;
    for (int i = 0; i < 4; i++)
        if (strcmp(svid, SVID[i]) == 0) return i;
    return -1;
}

/* SV callback: decode one ASDU and update the corresponding MU slot. */
static void svUpdateListener(SVSubscriber subscriber, void* parameter, SVSubscriber_ASDU asdu) {
    (void)subscriber; (void)parameter;

    if (SVSubscriber_ASDU_getDataSize(asdu) < MIN_PAYLOAD)
        return;

    int idx = mu_index_of(SVSubscriber_ASDU_getSvId(asdu));
    if (idx < 0 || shm_ptr == NULL)
        return;

    MuSlot* s = &shm_ptr->mu[idx];
    s->i_a = (float)SVSubscriber_ASDU_getINT32(asdu, OFF_IA) / I_SCALE;
    s->i_b = (float)SVSubscriber_ASDU_getINT32(asdu, OFF_IB) / I_SCALE;
    s->i_c = (float)SVSubscriber_ASDU_getINT32(asdu, OFF_IC) / I_SCALE;
    s->i_n = (float)SVSubscriber_ASDU_getINT32(asdu, OFF_IN) / I_SCALE;
    s->v_a = (float)SVSubscriber_ASDU_getINT32(asdu, OFF_VA) / V_SCALE;
    s->v_b = (float)SVSubscriber_ASDU_getINT32(asdu, OFF_VB) / V_SCALE;
    s->v_c = (float)SVSubscriber_ASDU_getINT32(asdu, OFF_VC) / V_SCALE;
    s->v_n = (float)SVSubscriber_ASDU_getINT32(asdu, OFF_VN) / V_SCALE;
    s->q_i = (uint32_t)SVSubscriber_ASDU_getINT32(asdu, OFF_IA + 4);
    s->q_v = (uint32_t)SVSubscriber_ASDU_getINT32(asdu, OFF_VA + 4);
    s->smp_cnt = SVSubscriber_ASDU_getSmpCnt(asdu);
    s->fresh = 1;

    shm_ptr->update_count++;

    /* Validation tap: store the raw decoded INT32 samples (pre-scaling) so the
     * closed-loop check can reconstruct RMS and compare against the publisher. */
    if (tap_buf && tap_len < tap_cap) {
        SubTapRow* r = &tap_buf[tap_len++];
        r->smp_cnt = s->smp_cnt;
        r->mu = (uint8_t)idx;
        r->va = SVSubscriber_ASDU_getINT32(asdu, OFF_VA);
        r->vb = SVSubscriber_ASDU_getINT32(asdu, OFF_VB);
        r->vc = SVSubscriber_ASDU_getINT32(asdu, OFF_VC);
        r->ia = SVSubscriber_ASDU_getINT32(asdu, OFF_IA);
        r->ib = SVSubscriber_ASDU_getINT32(asdu, OFF_IB);
        r->ic = SVSubscriber_ASDU_getINT32(asdu, OFF_IC);
    }

    /* Signal the analysis/attack layer that fresh data is available, without
     * letting the semaphore value grow unbounded if no reader is attached. */
    int sem_val = 0;
    if (sem_getvalue(sync_sem, &sem_val) == 0 && sem_val == 0)
        sem_post(sync_sem);
}

int main(int argc, char** argv) {
    /* Optional args (any order after the program name):
     *   <interface>        process-bus interface (default "lo")
     *   --debug            print one MU's reconstructed values once per second
     *   --tap <file>       record decoded samples to <file> for closed-loop check
     *   --tap-seconds <n>  seconds of samples to record (default 20) */
    const char* interface = "lo";
    const char* tap_path = NULL;
    int tap_seconds = 20;
    int debug = 0;
    for (int a = 1; a < argc; a++) {
        if (strcmp(argv[a], "--debug") == 0) debug = 1;
        else if (strcmp(argv[a], "--tap") == 0 && a + 1 < argc) tap_path = argv[++a];
        else if (strcmp(argv[a], "--tap-seconds") == 0 && a + 1 < argc) tap_seconds = atoi(argv[++a]);
        else interface = argv[a];
    }
    if (tap_seconds < 1) tap_seconds = 1;
    printf("[i] IEC 61850-9-2LE subscriber starting on '%s' (POSIX shared-memory bridge)...\n", interface);

    /* Pre-allocate the tap buffer (if requested) before receiving, so the hot
     * callback path performs no allocation. Size = seconds * 4000 * 4 MUs. */
    if (tap_path) {
        tap_cap = (uint64_t)tap_seconds * 4000 * 4;
        tap_buf = (SubTapRow*)calloc(tap_cap, sizeof(SubTapRow));
        if (!tap_buf) { fprintf(stderr, "[!] WARNING: tap allocation failed; continuing without tap.\n"); tap_cap = 0; }
        else printf("[i] Validation tap enabled: up to %d s -> '%s'.\n", tap_seconds, tap_path);
    }

    /* POSIX shared memory for the reconstructed four-bus state. */
    int shm_fd = shm_open("/iec61850_grid_shm", O_CREAT | O_RDWR, 0666);
    if (shm_fd == -1) { perror("shm_open"); return EXIT_FAILURE; }
    if (ftruncate(shm_fd, sizeof(SharedGrid)) != 0) { perror("ftruncate"); return EXIT_FAILURE; }
    shm_ptr = (SharedGrid*)mmap(0, sizeof(SharedGrid), PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (shm_ptr == MAP_FAILED) { perror("mmap"); return EXIT_FAILURE; }
    memset(shm_ptr, 0, sizeof(SharedGrid));

    /* Semaphore used to notify the reader of fresh data. */
    sync_sem = sem_open("/iec61850_grid_sem", O_CREAT, 0666, 0);
    if (sync_sem == SEM_FAILED) { perror("sem_open"); return EXIT_FAILURE; }

    signal(SIGINT, sigint_handler);

    /* Receiver bound to the process-bus interface; appId 0x4000 is the SV
     * default and matches the publisher. */
    SVReceiver receiver = SVReceiver_create();
    SVReceiver_setInterfaceId(receiver, interface);

    SVSubscriber subscriber = SVSubscriber_create(NULL, 0x4000);
    SVSubscriber_setListener(subscriber, svUpdateListener, NULL);
    SVReceiver_addSubscriber(receiver, subscriber);
    SVReceiver_start(receiver);

    printf("[i] Subscribed to MU0..MU3. Bridge: /iec61850_grid_shm, /iec61850_grid_sem. Ctrl+C to stop.\n");
    if (debug)
        printf("[debug] printing reconstructed RMS-scale values once per second "
               "(expect V ~ 230 V line-to-neutral).\n");

    uint64_t last_count = 0;
    while (running) {
        Thread_sleep(1000);
        if (debug) {
            /* One-line health readout per MU: the instantaneous decoded sample
             * (not an RMS average) plus per-second ASDU throughput, so a human
             * can confirm plausible engineering values are arriving. */
            uint64_t now_count = shm_ptr->update_count;
            printf("[debug] ASDUs/s=%llu | ",
                   (unsigned long long)(now_count - last_count));
            for (int i = 0; i < 4; i++) {
                MuSlot* s = &shm_ptr->mu[i];
                printf("%s: Va=%.1f Ia=%.2f smp=%u | ",
                       SVID[i], s->v_a, s->i_a, s->smp_cnt);
            }
            printf("\n");
            last_count = now_count;
        }
    }

    printf("\n[i] Stopping subscriber and releasing IPC resources...\n");
    SVReceiver_stop(receiver);
    SVReceiver_destroy(receiver);

    /* Flush the tap after the receiver thread has stopped (no concurrent
     * writers), so disk I/O never touches the decode path. */
    if (tap_buf) {
        printf("[i] Writing %llu decoded samples to '%s'...\n",
               (unsigned long long)tap_len, tap_path);
        FILE* tf = fopen(tap_path, "w");
        if (tf) {
            fprintf(tf, "smp_cnt,mu,va,vb,vc,ia,ib,ic\n");
            for (uint64_t k = 0; k < tap_len; k++) {
                SubTapRow* r = &tap_buf[k];
                fprintf(tf, "%u,%u,%d,%d,%d,%d,%d,%d\n",
                        r->smp_cnt, r->mu, r->va, r->vb, r->vc, r->ia, r->ib, r->ic);
            }
            fclose(tf);
            printf("[+] Tap written.\n");
        } else {
            fprintf(stderr, "[!] WARNING: could not open tap file for writing.\n");
        }
        free(tap_buf);
    }

    munmap(shm_ptr, sizeof(SharedGrid));
    shm_unlink("/iec61850_grid_shm");
    sem_close(sync_sem);
    sem_unlink("/iec61850_grid_sem");
    printf("[+] Clean shutdown complete.\n");
    return EXIT_SUCCESS;
}
