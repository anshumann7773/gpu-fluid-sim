// Setup and file output shared by all C++ and CUDA programs. Runs on the CPU.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "lbm_cell.h"

struct Config {
    int nx = 400, ny = 100, steps = 24000;
    float re = 100.f, u_in = 0.1f;
    std::string out;

    int cells() const { return nx * ny; }
    // Relaxation rate that gives the requested Reynolds number.
    float omega() const {
        const float diameter = 2.f * (ny / 10);
        const float nu = u_in * diameter / re;
        return 1.f / (3.f * nu + 0.5f);
    }
};

inline Config parse_args(int argc, char** argv, const char* default_out) {
    Config c;
    c.out = default_out;
    for (int k = 1; k < argc; k += 2) {
        const std::string key = argv[k];
        if (k + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", key.c_str());
            std::exit(1);
        }
        const char* v = argv[k + 1];
        if (key == "--nx") c.nx = std::atoi(v);
        else if (key == "--ny") c.ny = std::atoi(v);
        else if (key == "--steps") c.steps = std::atoi(v);
        else if (key == "--re") c.re = std::atof(v);
        else if (key == "--u") c.u_in = std::atof(v);
        else if (key == "--out") c.out = v;
        else {
            std::fprintf(stderr, "unknown option %s\n", key.c_str());
            std::exit(1);
        }
    }
    if (c.nx < 10 || c.ny < 10 || c.steps < 1 || c.re <= 0) {
        std::fprintf(stderr, "need nx, ny >= 10, steps >= 1, re > 0\n");
        std::exit(1);
    }
    return c;
}

// A circle of radius ny/10, one fifth of the way in.
inline std::vector<unsigned char> make_cylinder(const Config& c) {
    std::vector<unsigned char> solid(c.cells());
    const int r = c.ny / 10;
    for (int y = 0; y < c.ny; ++y)
        for (int x = 0; x < c.nx; ++x) {
            const int dx = x - c.nx / 5, dy = y - c.ny / 2;
            solid[y * c.nx + x] = dx * dx + dy * dy <= r * r;
        }
    return solid;
}

// Uniform flow plus a tiny sideways wiggle that gets the vortices started.
inline std::vector<float> initial_state(const Config& c) {
    const int n = c.cells();
    std::vector<float> f(9 * static_cast<size_t>(n));
    for (int y = 0; y < c.ny; ++y) {
        const float uy = 0.01f * c.u_in * std::sin(float(2 * M_PI / c.ny) * y);
        for (int x = 0; x < c.nx; ++x)
            for (int i = 0; i < 9; ++i)
                f[at(i, y * c.nx + x, n)] = equilibrium(i, 1.f, c.u_in, uy);
    }
    return f;
}

// The fused solvers start with the streaming half of a step, the naive solver ends
// with it. Moving every packet one cell backwards before the run and one cell
// forwards after it makes both compute exactly the same thing.
inline std::vector<float> shift_packets(const Config& c, const std::vector<float>& f,
                                        int sign) {
    const int n = c.cells();
    std::vector<float> moved(f.size());
    for (int i = 0; i < 9; ++i)
        for (int y = 0; y < c.ny; ++y)
            for (int x = 0; x < c.nx; ++x) {
                const int to_x = wrap(x + sign * dir_x(i), c.nx);
                const int to_y = wrap(y + sign * dir_y(i), c.ny);
                moved[at(i, to_y * c.nx + to_x, n)] = f[at(i, y * c.nx + x, n)];
            }
    return moved;
}
inline std::vector<float> to_fused(const Config& c, const std::vector<float>& f) {
    return shift_packets(c, f, -1);
}
inline std::vector<float> from_fused(const Config& c, const std::vector<float>& f) {
    return shift_packets(c, f, +1);
}

// Same file format as save_fields() in lbm_cpu.py.
inline void save_fields(const Config& c, const std::vector<float>& f,
                        const std::vector<unsigned char>& solid) {
    const int n = c.cells();
    std::vector<float> fields(3 * static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) {
        float g[9], rho, ux, uy;
        for (int i = 0; i < 9; ++i) g[i] = f[at(i, k, n)];
        moments(g, rho, ux, uy);
        fields[k] = rho;
        fields[n + k] = solid[k] ? 0.f : ux;
        fields[2 * n + k] = solid[k] ? 0.f : uy;
    }
    std::FILE* file = std::fopen(c.out.c_str(), "wb");
    if (!file) {
        std::fprintf(stderr, "cannot write %s\n", c.out.c_str());
        std::exit(1);
    }
    const std::int32_t size[2] = {c.nx, c.ny};
    std::fwrite(size, sizeof(std::int32_t), 2, file);
    std::fwrite(fields.data(), sizeof(float), fields.size(), file);
    std::fclose(file);
}

inline void report(const char* version, const Config& c, double seconds) {
    const double mlups = double(c.cells()) * c.steps / seconds / 1e6;
    std::printf("version=%s nx=%d ny=%d steps=%d seconds=%.4f mlups=%.1f\n",
                version, c.nx, c.ny, c.steps, seconds, mlups);
}
