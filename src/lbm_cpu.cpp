// Optimised C++ solver: all CPU cores (OpenMP), SIMD, fused steps.
//
// "X times faster than NumPy" says little about a GPU, because NumPy is a weak
// opponent. This version is the fair CPU baseline.
#include <chrono>

#include "common.h"
#include "cpu_step.h"

int main(int argc, char** argv) {
    const Config c = parse_args(argc, argv, "results/cpp.bin");
    const float omega = c.omega();
    const std::vector<unsigned char> solid = make_cylinder(c);
    std::vector<float> f = to_fused(c, initial_state(c)), f_new(f.size());

    const auto start = std::chrono::steady_clock::now();
    #pragma omp parallel
    for (int t = 0; t < c.steps; ++t) {
        #pragma omp for schedule(static)
        for (int y = 0; y < c.ny; ++y)
            cpu_row(f.data(), f_new.data(), solid.data(), c.nx, c.ny, y, omega, c.u_in);
        #pragma omp single
        f.swap(f_new);
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

    save_fields(c, from_fused(c, f), solid);
    report("cpp", c, elapsed.count());
}
