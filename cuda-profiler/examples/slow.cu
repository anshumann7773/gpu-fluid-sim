// Kernels that are each slow for one known reason, to test the profiler: it has to
// name the right reason without being told. `build/slow` runs all of them, and
// `build/slow scattered_reads` only one.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call)                                                             \
    do {                                                                        \
        const cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(err));                              \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

constexpr int N = 1 << 25;           // numbers in each array: 128 MB
constexpr int BLOCK = 256;           // threads per block

__device__ int thread_number() { return blockIdx.x * blockDim.x + threadIdx.x; }

// Moves 12 bytes per thread and computes almost nothing.
__global__ void memory_speed(float* a, const float* b, const float* c) {
    const int i = thread_number();
    a[i] = b[i] + 2.f * c[i];
}

// Neighbouring threads read numbers that are far apart. The GPU fetches 32 bytes
// for each of them and uses 4.
__global__ void scattered_reads(float* a, const float* b) {
    const unsigned i = thread_number();
    a[i] = b[(i * 40503u) % N];
}

// A long calculation without any memory access in between.
__global__ void arithmetic(float* a, int rounds) {
    const int i = thread_number();
    float x = i * 1e-9f, y = 0.5f;
    for (int k = 0; k < rounds; ++k) {
        x = x * y + 0.3f;
        y = y * x + 0.1f;
    }
    a[i] = x + y;
}

// The same with double precision, which this kind of GPU does 32 times slower.
__global__ void double_precision(float* a, int rounds) {
    const int i = thread_number();
    double x = i * 1e-9, y = 0.5;
    for (int k = 0; k < rounds; ++k) {
        x = x * y + 0.3;
        y = y * x + 0.1;
    }
    a[i] = float(x + y);
}

// One thread in 32 has a lot to do. The 31 others in its warp wait for it.
__global__ void different_paths(float* a, int rounds) {
    const int i = thread_number();
    const int mine = i % 32 == 0 ? rounds : 1;
    float x = i * 1e-9f;
    for (int k = 0; k < mine; ++k) x = x * x + 0.3f;
    a[i] = x;
}

// Follows a chain through memory with only a few threads: each step has to wait
// for the one before, and most of the GPU has nothing to do.
__global__ void few_threads(int* a, const int* next, int steps) {
    int place = thread_number() * 4099;
    for (int k = 0; k < steps; ++k) place = next[place];
    a[thread_number()] = place;
}

// The first block has far more to do than all the others.
__global__ void uneven_blocks(float* a, int rounds) {
    const int i = thread_number();
    const int mine = blockIdx.x == 0 ? rounds : rounds / 2000;
    float x = i * 1e-9f;
    for (int k = 0; k < mine; ++k) x = x * x + 0.3f;
    a[i] = x;
}

// Every thread adds to the same number, so they have to take turns.
__global__ void one_counter(int* total, const int* b) {
    atomicAdd(total, b[thread_number()] + 1);
}

// The threads of a block wait for each other after every small step.
__global__ void many_barriers(float* a, int rounds) {
    __shared__ float x[BLOCK];
    x[threadIdx.x] = threadIdx.x;
    for (int k = 0; k < rounds; ++k) {
        __syncthreads();
        const float next = x[(threadIdx.x + 1) % BLOCK];
        __syncthreads();
        x[threadIdx.x] = next * 0.5f;
    }
    a[thread_number()] = x[threadIdx.x];
}

// The array is too big for registers, so it ends up in slow memory.
__global__ void big_local_array(float* a, int rounds) {
    float table[512];
    const int i = thread_number();
    for (int k = 0; k < 512; ++k) table[k] = i + k;
    for (int k = 0; k < rounds; ++k) table[(i + k * 7) & 511] += table[(k * 13) & 511];
    a[i] = table[i & 511];
}

// Does almost nothing. Starting it takes longer than running it.
__global__ void tiny(float* a) { a[thread_number()] += 1.f; }

int main(int argc, char** argv) {
    const auto chosen = [&](const char* name) {
        for (int i = 1; i < argc; ++i)
            if (!std::strcmp(argv[i], name)) return true;
        return argc == 1;
    };
    float *a, *b, *c;
    CHECK(cudaMalloc(&a, N * sizeof(float)));
    CHECK(cudaMalloc(&b, N * sizeof(float)));
    CHECK(cudaMalloc(&c, N * sizeof(float)));
    CHECK(cudaMemset(b, 0, N * sizeof(float)));
    CHECK(cudaMemset(c, 0, N * sizeof(float)));
    int* ints = reinterpret_cast<int*>(b);
    int* result = reinterpret_cast<int*>(a);

    for (int repeat = 0; repeat < 8; ++repeat) {
        if (chosen("memory_speed")) memory_speed<<<N / BLOCK, BLOCK>>>(a, b, c);
        if (chosen("scattered_reads")) scattered_reads<<<N / BLOCK, BLOCK>>>(a, b);
        if (chosen("arithmetic")) arithmetic<<<N / BLOCK, BLOCK>>>(a, 256);
        if (chosen("double_precision")) double_precision<<<N / BLOCK / 32, BLOCK>>>(a, 256);
        if (chosen("different_paths")) different_paths<<<N / BLOCK, BLOCK>>>(a, 512);
        if (chosen("uneven_blocks")) uneven_blocks<<<1024, BLOCK>>>(a, 1 << 20);
        if (chosen("one_counter")) one_counter<<<N / BLOCK / 8, BLOCK>>>(result, ints);
        if (chosen("many_barriers")) many_barriers<<<4096, BLOCK>>>(a, 1000);
        if (chosen("big_local_array")) big_local_array<<<4096, BLOCK>>>(a, 512);
    }
    CHECK(cudaDeviceSynchronize());

    if (chosen("few_threads")) {
        std::vector<int> next(N);
        for (int i = 0; i < N; ++i) next[i] = int((i * 1103515245ll + 12345) % N);
        CHECK(cudaMemcpy(b, next.data(), N * sizeof(int), cudaMemcpyHostToDevice));
        for (int repeat = 0; repeat < 8; ++repeat) few_threads<<<4, 32>>>(result, ints, 20000);
    }
    if (chosen("tiny")) {
        std::vector<float> back(BLOCK);
        for (int repeat = 0; repeat < 2000; ++repeat) {
            tiny<<<1, BLOCK>>>(a);
            // The program waits for every single launch.
            CHECK(cudaMemcpy(back.data(), a, sizeof(float), cudaMemcpyDeviceToHost));
        }
    }
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaGetLastError());
}
