// Creates training data for the surrogate: many small simulations of the flow
// around random obstacles. Every CPU core works on its own simulation.
//
//   build/make_dataset --count 200 --seed 1 --shapes basic --out data/samples.bin
//
// basic = ellipses and rectangles, polygon = irregular shapes with 4 to 7 corners.
//
// Input of a sample:  the obstacle and the Reynolds number.
// Output of a sample: time-averaged ux and uy, and the strength of the
//                     fluctuations around that average (where the wake shakes).
#include <chrono>
#include <cmath>
#include <random>

#include "common.h"
#include "cpu_step.h"

constexpr int NX = 256, NY = 64, N = NX * NY;
constexpr float U_IN = 0.1f;
constexpr int WARM_UP = 24000;     // steps until the wake has settled
constexpr int AVERAGE = 16000;     // steps to average over
constexpr int SAMPLE_EVERY = 10;

struct Sample {
    float reynolds;
    std::vector<unsigned char> solid;
    std::vector<float> fields;     // ux, uy, fluctuation
};

using Random = std::mt19937;
float between(Random& random, float low, float high) {
    return std::uniform_real_distribution<float>(low, high)(random);
}

// Is the point (dx, dy), measured from the centre, inside the shape?
bool inside(char shape, float dx, float dy, float a, float b, float angle) {
    const float u = std::cos(angle) * dx + std::sin(angle) * dy;
    const float v = -std::sin(angle) * dx + std::cos(angle) * dy;
    if (shape == 'e') return u * u / (a * a) + v * v / (b * b) <= 1.f;       // ellipse
    if (shape == 'r') return std::fabs(u) <= a && std::fabs(v) <= b;         // rectangle
    return u >= -a && u <= a && std::fabs(v) <= b * (a - u) / (2.f * a);     // triangle
}

struct Point { float x, y; };

// A closed outline around (0, 0): 4 to 7 corners at random angles and distances.
// It has no symmetry at all, unlike ellipses and rectangles.
std::vector<Point> random_polygon(Random& random) {
    const int corners = 4 + int(random() % 4);
    const float turn = between(random, 0.f, 2.f * float(M_PI));
    std::vector<Point> polygon;
    for (int k = 0; k < corners; ++k) {
        const float angle = turn + (k + between(random, -0.35f, 0.35f)) * 2.f * float(M_PI) / corners;
        const float radius = between(random, 5.f, 12.f);
        polygon.push_back({radius * std::cos(angle), radius * std::sin(angle)});
    }
    return polygon;
}

// Count how often a ray to the right crosses the outline: odd means inside.
bool inside_polygon(const std::vector<Point>& polygon, float x, float y) {
    bool inside = false;
    for (size_t k = 0, j = polygon.size() - 1; k < polygon.size(); j = k++) {
        const Point p = polygon[k], q = polygon[j];
        if ((p.y > y) != (q.y > y) && x < (q.x - p.x) * (y - p.y) / (q.y - p.y) + p.x)
            inside = !inside;
    }
    return inside;
}

std::vector<unsigned char> random_obstacle(Random& random, const std::string& kind) {
    std::vector<unsigned char> solid(N);
    if (kind == "polygon") {
        const std::vector<Point> polygon = random_polygon(random);
        const float cx = between(random, 40.f, 64.f), cy = NY / 2;
        for (int y = 0; y < NY; ++y)
            for (int x = 0; x < NX; ++x)
                solid[y * NX + x] = inside_polygon(polygon, x - cx, y - cy);
        return solid;
    }

    const char shape = kind == "triangle" ? 't' : (random() % 2 ? 'e' : 'r');
    const float a = between(random, 4.f, 10.f), b = between(random, 4.f, 10.f);
    const float angle = between(random, 0.f, 2.f * float(M_PI));
    const float cx = between(random, 40.f, 64.f), cy = NY / 2;
    for (int y = 0; y < NY; ++y)
        for (int x = 0; x < NX; ++x)
            solid[y * NX + x] = inside(shape, x - cx, y - cy, a, b, angle);
    return solid;
}

// Height of the obstacle as the flow sees it: the "D" in the Reynolds number.
int height_of(const std::vector<unsigned char>& solid) {
    int rows = 0;
    for (int y = 0; y < NY; ++y) {
        bool any = false;
        for (int x = 0; x < NX; ++x) any |= solid[y * NX + x] != 0;
        rows += any;
    }
    return rows;
}

void simulate(Sample& s) {
    Config c;
    c.nx = NX;
    c.ny = NY;
    c.u_in = U_IN;
    const float nu = U_IN * height_of(s.solid) / s.reynolds;
    const float omega = 1.f / (3.f * nu + 0.5f);
    std::vector<float> f = to_fused(c, initial_state(c)), f_new(f.size());
    std::vector<double> sum_x(N), sum_y(N), sum_sq(N);

    for (int t = 1; t <= WARM_UP + AVERAGE; ++t) {
        for (int y = 0; y < NY; ++y)
            cpu_row(f.data(), f_new.data(), s.solid.data(), NX, NY, y, omega, U_IN);
        f.swap(f_new);
        if (t <= WARM_UP || t % SAMPLE_EVERY != 0) continue;
        for (int k = 0; k < N; ++k) {
            float g[9], rho, ux, uy;
            for (int i = 0; i < 9; ++i) g[i] = f[at(i, k, N)];
            moments(g, rho, ux, uy);
            sum_x[k] += ux;
            sum_y[k] += uy;
            sum_sq[k] += ux * ux + uy * uy;
        }
    }
    const double count = AVERAGE / SAMPLE_EVERY;
    s.fields.resize(3 * N);
    for (int k = 0; k < N; ++k) {
        const double mx = sum_x[k] / count, my = sum_y[k] / count;
        const double variance = sum_sq[k] / count - mx * mx - my * my;
        const bool wall = s.solid[k];
        // Everything in units of the inlet speed.
        s.fields[k] = wall ? 0.f : float(mx / U_IN);
        s.fields[N + k] = wall ? 0.f : float(my / U_IN);
        s.fields[2 * N + k] = wall ? 0.f : float(std::sqrt(std::fmax(variance, 0.)) / U_IN);
        // std::fmax hides NaN, so mark simulations that blew up explicitly.
        if (!std::isfinite(variance)) s.fields[2 * N + k] = NAN;
    }
}

int main(int argc, char** argv) {
    int count = 100, seed = 1;
    std::string out = "data/samples.bin", shapes = "basic";
    for (int k = 1; k + 1 < argc; k += 2) {
        const std::string key = argv[k], value = argv[k + 1];
        if (key == "--count") count = std::stoi(value);
        else if (key == "--seed") seed = std::stoi(value);
        else if (key == "--shapes") shapes = value;
        else if (key == "--out") out = value;
        else {
            std::fprintf(stderr, "unknown option %s\n", key.c_str());
            return 1;
        }
    }
    if (shapes != "basic" && shapes != "polygon" && shapes != "triangle") {
        std::fprintf(stderr, "--shapes must be basic, polygon or triangle\n");
        return 1;
    }

    // Draw all random numbers first, so the result does not depend on the
    // number of cores.
    Random random(seed);
    std::vector<Sample> samples(count);
    for (Sample& s : samples) {
        s.reynolds = between(random, 20.f, 150.f);
        s.solid = random_obstacle(random, shapes);
    }

    const auto start = std::chrono::steady_clock::now();
    int done = 0;
    #pragma omp parallel for schedule(dynamic)
    for (int k = 0; k < count; ++k) {
        simulate(samples[k]);
        #pragma omp critical
        if (++done % 100 == 0) {
            std::printf("%d / %d\n", done, count);
            std::fflush(stdout);
        }
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::printf("simulations=%d seconds=%.1f seconds_per_simulation=%.3f\n", count,
                elapsed.count(), elapsed.count() / count);

    // File: nx, ny, count, then all Reynolds numbers, all masks, all fields.
    std::FILE* file = std::fopen(out.c_str(), "wb");
    if (!file) {
        std::fprintf(stderr, "cannot write %s\n", out.c_str());
        return 1;
    }
    const std::int32_t header[3] = {NX, NY, count};
    std::fwrite(header, sizeof(std::int32_t), 3, file);
    for (const Sample& s : samples) std::fwrite(&s.reynolds, sizeof(float), 1, file);
    for (const Sample& s : samples) std::fwrite(s.solid.data(), 1, N, file);
    for (const Sample& s : samples) std::fwrite(s.fields.data(), sizeof(float), 3 * N, file);
    std::fclose(file);
}
