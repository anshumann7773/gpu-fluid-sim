// Stage 2: the first CUDA version. One GPU thread per grid cell, one kernel per
// step of the algorithm. Simple on purpose; stage 3 makes it faster.
//
// The physics is in lbm_cell.h. This file holds the GPU parts.
#include "cuda_common.h"

// Kernel 1 (steps a-d). Every thread works out which cell it owns, then updates
// that cell. The "if" is needed because the grid is rounded up to whole blocks,
// so a few threads at the edge have no cell.
__global__ void collide_kernel(float* f, const unsigned char* solid, int nx, int ny,
                               float omega) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;

    const int n = nx * ny;
    const int c = y * nx + x;
    float g[9];
    for (int i = 0; i < 9; ++i) g[i] = f[at(i, c, n)];
    collide(g, solid[c], omega);
    for (int i = 0; i < 9; ++i) f[at(i, c, n)] = g[i];
}

// Kernel 2 (step e). Only the left and right edges change: one thread per row.
__global__ void boundary_kernel(float* f, int nx, int ny, float u_in) {
    const int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= ny) return;

    const int n = nx * ny;
    const int first = y * nx;
    const int last = first + nx - 1;
    float g[9];
    inlet(g, u_in);
    for (int i = 0; i < 9; ++i) {
        f[at(i, first, n)] = g[i];
        f[at(i, last, n)] = f[at(i, last - 1, n)];
    }
}

// Kernel 3 (step f), written as "pull": each cell fetches the packets that are
// about to arrive. Threads read their neighbours' values, so the result goes
// into a second array. Writing in place would overwrite values that other
// threads have not read yet (a race condition).
__global__ void stream_kernel(const float* from, float* to, int nx, int ny) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx || y >= ny) return;

    const int n = nx * ny;
    for (int i = 0; i < 9; ++i) {
        const int source = wrap(y - dir_y(i), ny) * nx + wrap(x - dir_x(i), nx);
        to[at(i, y * nx + x, n)] = from[at(i, source, n)];
    }
}

int main(int argc, char** argv) {
    const Config c = parse_args(argc, argv, "results/cuda_naive.bin");
    const float omega = c.omega();
    const std::vector<unsigned char> solid = make_cylinder(c);
    const std::vector<float> initial = initial_state(c);

    // Everything is copied to the GPU once and stays there during the run.
    GpuArray<float> f(initial), f_new(initial);
    GpuArray<unsigned char> wall(solid);

    const dim3 block(32, 8);           // 256 threads
    const dim3 grid(blocks_for(c.nx, 32), blocks_for(c.ny, 8));
    const dim3 row_block(128);
    const dim3 row_grid(blocks_for(c.ny, 128));

    GpuTimer timer;
    for (int t = 0; t < c.steps; ++t) {
        collide_kernel<<<grid, block>>>(f.data(), wall.data(), c.nx, c.ny, omega);
        boundary_kernel<<<row_grid, row_block>>>(f.data(), c.nx, c.ny, c.u_in);
        stream_kernel<<<grid, block>>>(f.data(), f_new.data(), c.nx, c.ny);
        f.swap(f_new);
    }
    const double seconds = timer.seconds();

    save_fields(c, f.download(), solid);
    report("cuda_naive", c, seconds);
}
