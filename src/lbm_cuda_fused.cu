// Stage 3a: one kernel instead of three.
//
// The naive version reads and writes every value twice per time step (once to
// collide, once to stream). The arithmetic is cheap; those trips to GPU memory
// are what takes the time. Fetching the arriving packets, colliding and storing
// in a single visit halves the traffic to 9 reads + 9 writes = 72 bytes per cell.
//
// Built a second time with -DLAYOUT_AOS to measure the effect of memory layout.
#include "cuda_common.h"

__global__ void fused_kernel(const float* from, float* to, const unsigned char* solid,
                             int nx, int ny, float omega, float u_in) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= nx - 1 || y >= ny) return;    // x = nx - 1 is written by its neighbour

    float g[9];
    fused_update(from, solid, nx, ny, x, y, omega, u_in, g);
    fused_store(to, g, nx, ny, x, y);
}

int main(int argc, char** argv) {
#ifdef LAYOUT_AOS
    const char* name = "cuda_fused_aos";
#else
    const char* name = "cuda_fused";
#endif
    const Config c = parse_args(argc, argv, "results/cuda_fused.bin");
    const float omega = c.omega();
    const std::vector<unsigned char> solid = make_cylinder(c);
    const std::vector<float> initial = to_fused(c, initial_state(c));

    GpuArray<float> f(initial), f_new(initial);
    GpuArray<unsigned char> wall(solid);

    const dim3 block(32, 8);
    const dim3 grid(blocks_for(c.nx, 32), blocks_for(c.ny, 8));

    GpuTimer timer;
    for (int t = 0; t < c.steps; ++t) {
        fused_kernel<<<grid, block>>>(f.data(), f_new.data(), wall.data(), c.nx, c.ny,
                                      omega, c.u_in);
        f.swap(f_new);
    }
    const double seconds = timer.seconds();

    save_fields(c, from_fused(c, f.download()), solid);
    report(name, c, seconds);
}
