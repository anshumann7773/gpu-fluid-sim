// Compares the cylinder with published values: drag, lift and vortex rhythm.
//
//   build/drag
//
// Our standard channel is only 5 diameters tall and wraps around, so the flow
// feels a whole row of cylinders. This program repeats the run in taller and
// taller channels. The numbers should approach those of a cylinder standing alone.
#include "common.h"
#include "cpu_step.h"

constexpr int RADIUS = 16, DIAMETER = 2 * RADIUS + 1;   // in cells
constexpr float U_IN = 0.1f, REYNOLDS = 100.f;
constexpr int SETTLE = 40000, MEASURE = 14000;          // time steps

// A packet that enters the cylinder and is sent back pushes the cylinder twice:
// once when it arrives, once when it leaves. Adding up all these pushes gives the
// force. This is called momentum exchange.
struct Link {
    int cell;        // solid cell that received the packet
    int direction;   // direction in which it arrived
};

std::vector<Link> surface_links(const Config& c, const std::vector<unsigned char>& solid) {
    std::vector<Link> links;
    for (int y = 0; y < c.ny; ++y)
        for (int x = 1; x < c.nx - 1; ++x)
            for (int i = 1; i < 9; ++i) {
                const int from = wrap(y - dir_y(i), c.ny) * c.nx + x - dir_x(i);
                if (solid[y * c.nx + x] && !solid[from]) links.push_back({y * c.nx + x, i});
            }
    return links;
}

struct Result {
    double drag, lift, strouhal;   // mean drag, largest lift, shedding frequency
};

Result measure(int height_in_diameters) {
    Config c;
    c.ny = height_in_diameters * DIAMETER;
    c.nx = 30 * DIAMETER;
    c.u_in = U_IN;
    const int n = c.cells(), cx = 10 * DIAMETER, cy = c.ny / 2;
    const float omega = 1.f / (3.f * U_IN * DIAMETER / REYNOLDS + 0.5f);

    std::vector<unsigned char> solid(n);
    for (int y = 0; y < c.ny; ++y)
        for (int x = 0; x < c.nx; ++x)
            solid[y * c.nx + x] =
                (x - cx) * (x - cx) + (y - cy) * (y - cy) <= (RADIUS + 0.5) * (RADIUS + 0.5);
    const std::vector<Link> links = surface_links(c, solid);

    std::vector<float> f = to_fused(c, initial_state(c)), f_new(f.size());
    std::vector<double> drag, lift;
    #pragma omp parallel
    for (int t = 0; t < SETTLE + MEASURE; ++t) {
        #pragma omp for schedule(static)
        for (int y = 0; y < c.ny; ++y)
            cpu_row(f.data(), f_new.data(), solid.data(), c.nx, c.ny, y, omega, U_IN);
        #pragma omp single
        {
            f.swap(f_new);
            if (t >= SETTLE) {
                // After the step, the cell holds the packet already turned around.
                double fx = 0, fy = 0;
                for (const Link& link : links) {
                    const double packet = f[at(opposite(link.direction), link.cell, n)];
                    fx += 2 * packet * dir_x(link.direction);
                    fy += 2 * packet * dir_y(link.direction);
                }
                const double scale = 0.5 * U_IN * U_IN * DIAMETER;
                drag.push_back(fx / scale);
                lift.push_back(fy / scale);
            }
        }
    }

    // The lift swings once per pair of vortices. Average over whole periods only.
    std::vector<double> crossings;
    for (size_t t = 1; t < lift.size(); ++t)
        if (lift[t - 1] < 0 && lift[t] >= 0)
            crossings.push_back(t - lift[t] / (lift[t] - lift[t - 1]));
    if (crossings.size() < 3) {
        std::fprintf(stderr, "no regular vortex shedding found\n");
        std::exit(1);
    }
    const double periods = crossings.size() - 1;
    const double period = (crossings.back() - crossings.front()) / periods;
    Result r{0, 0, DIAMETER / (period * U_IN)};
    int count = 0;
    for (size_t t = size_t(crossings.front()); t < size_t(crossings.back()); ++t, ++count) {
        r.drag += drag[t];
        r.lift = std::fmax(r.lift, std::fabs(lift[t]));
    }
    r.drag /= count;
    return r;
}

int main(int argc, char** argv) {
    std::vector<int> heights = {5, 10, 20, 30};
    if (argc > 1) heights = {std::atoi(argv[1])};
    std::printf("%-22s %8s %8s %10s\n", "channel height", "drag", "lift", "Strouhal");
    for (int h : heights) {
        const Result r = measure(h);
        std::printf("%-3d diameters          %8.3f %8.3f %10.3f\n", h, r.drag, r.lift, r.strouhal);
        std::fflush(stdout);
    }
}
