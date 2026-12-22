// One fused time step on the CPU, written so the compiler can use SIMD
// instructions (several cells per core at once).
#pragma once

#include "lbm_cell.h"

inline void cpu_row(const float* __restrict from, float* __restrict to,
                    const unsigned char* __restrict solid, int nx, int ny, int y,
                    float omega, float u_in) {
    const int n = nx * ny;
    const int row = y * nx, below = wrap(y - 1, ny) * nx, above = wrap(y + 1, ny) * nx;

    // The 9 streams of arriving packets. Written out by hand because the
    // compiler does not vectorise the generic loop over directions.
    const float *f0 = from + row,               *f1 = from + n + row - 1,
                *f2 = from + 2 * n + below,     *f3 = from + 3 * n + row + 1,
                *f4 = from + 4 * n + above,     *f5 = from + 5 * n + below - 1,
                *f6 = from + 6 * n + below + 1, *f7 = from + 7 * n + above + 1,
                *f8 = from + 8 * n + above - 1;
    float *t0 = to + row,         *t1 = t0 + n,     *t2 = t0 + 2 * n,
          *t3 = t0 + 3 * n,       *t4 = t0 + 4 * n, *t5 = t0 + 5 * n,
          *t6 = t0 + 6 * n,       *t7 = t0 + 7 * n, *t8 = t0 + 8 * n;
    const unsigned char* wall = solid + row;

    #pragma omp simd
    for (int x = 1; x < nx - 1; ++x) {
        const float g0 = f0[x], g1 = f1[x], g2 = f2[x], g3 = f3[x], g4 = f4[x],
                    g5 = f5[x], g6 = f6[x], g7 = f7[x], g8 = f8[x];
        const float rho = g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7 + g8;
        const float ux = (g1 + g5 + g8 - g3 - g6 - g7) / rho;
        const float uy = (g2 + g5 + g6 - g4 - g7 - g8) / rho;
        const float base = 1.f - 1.5f * (ux * ux + uy * uy);
        const float a = 3.f * ux, b = 3.f * uy, p = a + b, m = b - a;
        const float w0 = omega * rho * (4.f / 9), w1 = omega * rho * (1.f / 9),
                    w5 = omega * rho * (1.f / 36), keep = 1.f - omega;
        const bool s = wall[x];
        t0[x] = s ? g0 : keep * g0 + w0 * base;
        t1[x] = s ? g3 : keep * g1 + w1 * (base + a + 0.5f * a * a);
        t2[x] = s ? g4 : keep * g2 + w1 * (base + b + 0.5f * b * b);
        t3[x] = s ? g1 : keep * g3 + w1 * (base - a + 0.5f * a * a);
        t4[x] = s ? g2 : keep * g4 + w1 * (base - b + 0.5f * b * b);
        t5[x] = s ? g7 : keep * g5 + w5 * (base + p + 0.5f * p * p);
        t6[x] = s ? g8 : keep * g6 + w5 * (base + m + 0.5f * m * m);
        t7[x] = s ? g5 : keep * g7 + w5 * (base - p + 0.5f * p * p);
        t8[x] = s ? g6 : keep * g8 + w5 * (base - m + 0.5f * m * m);
    }
    for (int i = 0; i < 9; ++i) {
        to[i * n + row] = equilibrium(i, 1.f, u_in, 0.f);
        to[i * n + row + nx - 1] = to[i * n + row + nx - 2];
    }
}
