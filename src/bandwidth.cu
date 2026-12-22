// Measures how fast this GPU can really move data: every thread reads 9 floats
// and writes 9 floats, like the fused solver, but without any physics.
//
// Dividing the result by the 72 bytes a cell needs per time step gives the best
// speed any one-step-at-a-time solver could reach on this GPU.
#include "cuda_common.h"

__global__ void copy_kernel(const float* from, float* to, int n) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int i = 0; i < 9; ++i) to[i * n + c] = from[i * n + c];
}

int main() {
    const int n = 4096 * 1024, repeats = 200;     // 151 MB per array, far above any cache
    const std::vector<float> source(9 * static_cast<size_t>(n), 1.f);
    GpuArray<float> a(source), b(source);

    GpuTimer timer;
    for (int t = 0; t < repeats; ++t) {
        copy_kernel<<<blocks_for(n, 256), 256>>>(a.data(), b.data(), n);
        a.swap(b);
    }
    const double bytes_per_second = 72.0 * n * repeats / timer.seconds();
    std::printf("version=bandwidth gb_per_s=%.1f mlups_limit=%.0f\n",
                bytes_per_second / 1e9, bytes_per_second / 72 / 1e6);
}
