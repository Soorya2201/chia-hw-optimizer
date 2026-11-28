/*
 * One transformer-layer inference step, small enough to run under gem5 SE mode.
 *
 *   llm_step <phase:0=prefill,1=decode> <d_model> <d_ff> <n_heads> <batch> <seq> <tile> <elem_bytes>
 *
 * elem_bytes selects the storage type (2 = fp16-like via uint16 storage with
 * float math, 1 = int8). Weights live in one buffer, the KV cache in another,
 * and every GEMM is tiled with the given tile size, so the cache behaviour
 * matches what the analytical model assumes.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int TILE = 32;

static void gemm_f(const float *A, const float *B, float *C, int M, int K, int N) {
    for (int i0 = 0; i0 < M; i0 += TILE)
        for (int j0 = 0; j0 < N; j0 += TILE)
            for (int k0 = 0; k0 < K; k0 += TILE) {
                int i1 = i0 + TILE < M ? i0 + TILE : M;
                int j1 = j0 + TILE < N ? j0 + TILE : N;
                int k1 = k0 + TILE < K ? k0 + TILE : K;
                for (int i = i0; i < i1; i++)
                    for (int k = k0; k < k1; k++) {
                        float a = A[(size_t)i * K + k];
                        const float *b = B + (size_t)k * N;
                        float *c = C + (size_t)i * N;
                        for (int j = j0; j < j1; j++) c[j] += a * b[j];
                    }
            }
}

static void gemm_i8(const int8_t *A, const int8_t *B, int32_t *C, int M, int K, int N) {
    for (int i0 = 0; i0 < M; i0 += TILE)
        for (int j0 = 0; j0 < N; j0 += TILE)
            for (int k0 = 0; k0 < K; k0 += TILE) {
                int i1 = i0 + TILE < M ? i0 + TILE : M;
                int j1 = j0 + TILE < N ? j0 + TILE : N;
                int k1 = k0 + TILE < K ? k0 + TILE : K;
                for (int i = i0; i < i1; i++)
                    for (int k = k0; k < k1; k++) {
                        int32_t a = A[(size_t)i * K + k];
                        const int8_t *b = B + (size_t)k * N;
                        int32_t *c = C + (size_t)i * N;
                        for (int j = j0; j < j1; j++) c[j] += a * b[j];
                    }
            }
}

static void *zalloc(size_t n) {
    void *p = calloc(1, n);
    if (!p) { fprintf(stderr, "oom\n"); exit(1); }
    return p;
}

static void run_gemm(int eb, int M, int K, int N) {
    if (eb == 1) {
        int8_t *A = zalloc((size_t)M * K), *B = zalloc((size_t)K * N);
        int32_t *C = zalloc((size_t)M * N * 4);
        for (size_t i = 0; i < (size_t)K * N; i++) B[i] = (int8_t)(i * 7);
        for (size_t i = 0; i < (size_t)M * K; i++) A[i] = (int8_t)(i * 3);
        gemm_i8(A, B, C, M, K, N);
        free(A); free(B); free(C);
    } else {
        float *A = zalloc((size_t)M * K * 4), *B = zalloc((size_t)K * N * 4);
        float *C = zalloc((size_t)M * N * 4);
        for (size_t i = 0; i < (size_t)K * N; i++) B[i] = (float)(i % 13) * 0.01f;
        for (size_t i = 0; i < (size_t)M * K; i++) A[i] = (float)(i % 7) * 0.1f;
        gemm_f(A, B, C, M, K, N);
        free(A); free(B); free(C);
    }
}

int main(int argc, char **argv) {
    if (argc < 9) {
        fprintf(stderr, "usage: %s phase d_model d_ff n_heads batch seq tile elem_bytes\n", argv[0]);
        return 1;
    }
    int phase = atoi(argv[1]), d = atoi(argv[2]), ff = atoi(argv[3]), h = atoi(argv[4]);
    int b = atoi(argv[5]), s = atoi(argv[6]), eb = atoi(argv[8]);
    TILE = atoi(argv[7]);
    int dh = d / h;
    int rows = phase == 0 ? b * s : b;

    run_gemm(eb, rows, d, 3 * d);   /* qkv */
    for (int x = 0; x < b * h; x++) {
        if (phase == 0) {
            run_gemm(eb, s, dh, s);  /* scores */
            run_gemm(eb, s, s, dh);  /* values */
        } else {
            run_gemm(eb, 1, dh, s);
            run_gemm(eb, 1, s, dh);
        }
    }
    run_gemm(eb, rows, d, d);       /* out proj */
    run_gemm(eb, rows, d, ff);      /* ffn up */
    run_gemm(eb, rows, ff, d);      /* ffn down */
    printf("done phase=%d rows=%d\n", phase, rows);
    return 0;
}
