// Stage 3b: two time steps per trip to GPU memory ("temporal blocking").
//
// The fused kernel is limited by memory speed, so the only way forward is to
// move less data. Each block here takes a tile of the grid, computes step 1 into
// fast on-chip shared memory, and computes step 2 from there. The result between
// the two steps never travels to GPU memory.
//
// The price: step 2 needs the neighbours of the tile after step 1, so each block
// also computes a one-cell border that the next block computes too.
//
//      +----------------+   32 x 16 threads compute step 1 (tile + border)
//      | . . . . . . .  |
//      | . +--------+ . |   30 x 14 threads compute step 2 (tile only)
//      | . |  tile  | . |
//      | . +--------+ . |   traffic per cell for 2 steps:
//      | . . . . . . .  |   9 * 512/420 reads + 9 writes, instead of 18 + 18
//      +----------------+
#include "cuda_common.h"

constexpr int BLOCK_X = 32, BLOCK_Y = 16;                  // threads
constexpr int TILE_X = BLOCK_X - 2, TILE_Y = BLOCK_Y - 2;  // cells finished per block

__global__ void twostep_kernel(const float* from, float* to, const unsigned char* solid,
                               int nx, int ny, float omega, float u_in) {
    __shared__ float middle[9][BLOCK_Y][BLOCK_X];   // the grid after step 1

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x = blockIdx.x * TILE_X + tx - 1;     // can be -1 or beyond the edge
    const int row = blockIdx.y * TILE_Y + ty - 1;
    const int y = wrap(row, ny);
    float g[9];

    // Step 1: tile and border, from GPU memory into shared memory.
    if (x >= 0 && x < nx && row <= ny) {
        // The outlet column is a copy of the column before it.
        const int source_x = x == nx - 1 ? nx - 2 : x;
        fused_update(from, solid, nx, ny, source_x, y, omega, u_in, g);
        for (int i = 0; i < 9; ++i) middle[i][ty][tx] = g[i];
    }

    // Wait until every thread of the block has finished step 1.
    __syncthreads();

    // Step 2: tile only, from shared memory into GPU memory.
    const bool in_tile = tx > 0 && tx < BLOCK_X - 1 && ty > 0 && ty < BLOCK_Y - 1;
    if (!in_tile || x >= nx - 1 || row >= ny) return;
    if (x == 0) {
        inlet(g, u_in);
    } else {
        for (int i = 0; i < 9; ++i) g[i] = middle[i][ty - dir_y(i)][tx - dir_x(i)];
        collide(g, solid[y * nx + x], omega);
    }
    fused_store(to, g, nx, ny, x, y);
}

int main(int argc, char** argv) {
    const Config c = parse_args(argc, argv, "results/cuda_twostep.bin");
    if (c.steps % 2 != 0) {
        std::fprintf(stderr, "this version needs an even number of steps\n");
        return 1;
    }
    const float omega = c.omega();
    const std::vector<unsigned char> solid = make_cylinder(c);
    const std::vector<float> initial = to_fused(c, initial_state(c));

    GpuArray<float> f(initial), f_new(initial);
    GpuArray<unsigned char> wall(solid);

    const dim3 block(BLOCK_X, BLOCK_Y);
    const dim3 grid(blocks_for(c.nx, TILE_X), blocks_for(c.ny, TILE_Y));

    GpuTimer timer;
    for (int t = 0; t < c.steps; t += 2) {
        twostep_kernel<<<grid, block>>>(f.data(), f_new.data(), wall.data(), c.nx, c.ny,
                                        omega, c.u_in);
        f.swap(f_new);
    }
    const double seconds = timer.seconds();

    save_fields(c, from_fused(c, f.download()), solid);
    report("cuda_twostep", c, seconds);
}
