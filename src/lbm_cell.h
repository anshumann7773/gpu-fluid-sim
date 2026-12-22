// The physics of ONE grid cell. No loops over the grid in here.
//
// The C++ solver calls these functions from an ordinary loop. The CUDA solvers
// call them from kernels, where each GPU thread handles one cell. Sharing the
// code means every version does the same arithmetic.
#pragma once

#ifdef __CUDACC__
#define HD __host__ __device__ inline   // compile for the CPU and the GPU
#else
#define HD inline
#endif

// Where the packet "direction i of cell c" sits in memory, for n cells in total.
//
// Default: structure of arrays (SoA). All f[0] values of the grid come first,
// then all f[1] values, and so on. Neighbouring GPU threads then read
// neighbouring addresses, which the GPU fetches in one go.
// LAYOUT_AOS keeps the 9 values of a cell together instead. It exists only so
// that the benchmark can show how much slower that is.
HD int at(int i, int c, int n) {
#ifdef LAYOUT_AOS
    return c * 9 + i;
#else
    return i * n + c;
#endif
}

// The 9 directions. 0 = rest, 1-4 = straight, 5-8 = diagonal.
HD int dir_x(int i) {
    constexpr int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    return cx[i];
}

HD int dir_y(int i) {
    constexpr int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    return cy[i];
}

HD int opposite(int i) {
    constexpr int opp[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
    return opp[i];
}

// The balanced state a cell relaxes towards.
HD float equilibrium(int i, float rho, float ux, float uy) {
    constexpr float w[9] = {4.f / 9,  1.f / 9,  1.f / 9,  1.f / 9, 1.f / 9,
                            1.f / 36, 1.f / 36, 1.f / 36, 1.f / 36};
    const float cu = 3.f * (dir_x(i) * ux + dir_y(i) * uy);
    return w[i] * rho * (1.f + cu + 0.5f * cu * cu - 1.5f * (ux * ux + uy * uy));
}

// Step a: density and velocity from the 9 numbers.
HD void moments(const float g[9], float& rho, float& ux, float& uy) {
    rho = g[0] + g[1] + g[2] + g[3] + g[4] + g[5] + g[6] + g[7] + g[8];
    ux = (g[1] + g[5] + g[8] - g[3] - g[6] - g[7]) / rho;
    uy = (g[2] + g[5] + g[6] - g[4] - g[7] - g[8]) / rho;
}

// Steps a-d. Fluid cells collide; solid cells send every packet back.
HD void collide(float g[9], bool is_solid, float omega) {
    if (is_solid) {
        float old[9];
        for (int i = 0; i < 9; ++i) old[i] = g[i];
        for (int i = 0; i < 9; ++i) g[i] = old[opposite(i)];
        return;
    }
    float rho, ux, uy;
    moments(g, rho, ux, uy);
    for (int i = 0; i < 9; ++i) g[i] += omega * (equilibrium(i, rho, ux, uy) - g[i]);
}

// Step e at the left edge: fresh fluid flowing in.
HD void inlet(float g[9], float u_in) {
    for (int i = 0; i < 9; ++i) g[i] = equilibrium(i, 1.f, u_in, 0.f);
}

// Rows wrap around: above the top row comes the bottom row.
HD int wrap(int y, int ny) {
    return y < 0 ? y + ny : (y >= ny ? y - ny : y);
}

// ---- Building blocks of the fused solvers -----------------------------------
//
// The naive solver repeats  collide, boundaries, stream.  The fused solvers do
// the same chain cut at a different point:  stream, collide, boundaries.  Then
// one visit to a cell is enough: fetch the 9 arriving packets, collide, store.

// One whole time step for cell (x, y), result in g. Valid for x < nx - 1.
HD void fused_update(const float* from, const unsigned char* solid, int nx, int ny,
                     int x, int y, float omega, float u_in, float g[9]) {
    if (x == 0) {
        inlet(g, u_in);
        return;
    }
    const int n = nx * ny;
    for (int i = 0; i < 9; ++i)
        g[i] = from[at(i, wrap(y - dir_y(i), ny) * nx + x - dir_x(i), n)];
    collide(g, solid[y * nx + x], omega);
}

// Write a finished cell. The outlet column is a copy of the column before it, so
// the cell at x = nx - 2 writes both, and nobody needs to compute x = nx - 1.
HD void fused_store(float* to, const float g[9], int nx, int ny, int x, int y) {
    const int n = nx * ny;
    const int c = y * nx + x;
    for (int i = 0; i < 9; ++i) to[at(i, c, n)] = g[i];
    if (x == nx - 2)
        for (int i = 0; i < 9; ++i) to[at(i, c + 1, n)] = g[i];
}
