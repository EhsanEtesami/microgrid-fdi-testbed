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

/* Corrected: Additive White Gaussian Noise (AWGN) based on thermodynamic principles */
static inline float inject_thermal_noise(float signal_value, float base_amplitude, float std_dev) {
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
    if (argc != 3) {
        printf("Usage: sudo chrt 98 %s <interface> <dataset.csv>\n", argv[0]);
        return EXIT_FAILURE;
    }

    /* mlockall MUST be called before calloc/malloc to prevent lazy page-faults */
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("[!] WARNING: mlockall failed. Kernel may page-fault.");
    }

    const char* interface = argv[1];
    preload_massive_dataset(argv[2]);
    signal(SIGINT, sigint_handler);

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
    float integrated_phase[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    printf("[!] Starting 4kHz Multi-MU Real-Time Streaming on %s...\n", interface);

    while (running && current_second < (total_seconds - 1)) {
        clock_gettime(CLOCK_MONOTONIC, &now);
        bool deadline_missed = (now.tv_sec > next_wakeup.tv_sec || 
                               (now.tv_sec == next_wakeup.tv_sec && now.tv_nsec > next_wakeup.tv_nsec));

        float fraction = (float)smpCnt / (float)SAMPLES_PER_SEC;

        for (int b = 0; b < 4; b++) {
            SVPublisher_ASDU_setSmpSynch(asdus[b], deadline_missed ? 0 : 1);

            float v_pu_interp = dataset[current_second].v_pu[b] + 
                               (dataset[current_second+1].v_pu[b] - dataset[current_second].v_pu[b]) * fraction;
            
            float prev_rad = dataset[current_second].theta_deg[b] * (float)(M_PI / 180.0);
            float next_rad = dataset[current_second+1].theta_deg[b] * (float)(M_PI / 180.0);
            float delta_theta = next_rad - prev_rad;
            
            if (delta_theta > (float)M_PI)  delta_theta -= 2.0f * (float)M_PI;
            if (delta_theta < (float)-M_PI) delta_theta += 2.0f * (float)M_PI;
            
            integrated_phase[b] += delta_theta * (1.0f / (float)SAMPLES_PER_SEC);

            /* Corrected: Mapping network branches to corresponding nodes */
            int line_idx;
            if (b == 0) line_idx = 0;      
            else if (b == 1) line_idx = 1; 
            else line_idx = 2;             

            float i_ka_interp = dataset[current_second].i_ka[line_idx] + 
                               (dataset[current_second+1].i_ka[line_idx] - dataset[current_second].i_ka[line_idx]) * fraction;

            /* Additive White Gaussian Noise injected properly */
            float v_mag = inject_thermal_noise(v_pu_interp * V_BASE_LN_PEAK, V_BASE_LN_PEAK, VOLTAGE_NOISE_STD);
            float i_mag = inject_thermal_noise(i_ka_interp * I_BASE_PEAK, I_BASE_PEAK, CURRENT_NOISE_STD);

            float omega_t_nominal = 2.0f * (float)M_PI * FREQUENCY * fraction;
            float total_phase = omega_t_nominal + integrated_phase[b];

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
    for (int b = 0; b < 4; b++) {
        SVPublisher_destroy(pubs[b]);
    }
    free(dataset);
    return EXIT_SUCCESS;
}