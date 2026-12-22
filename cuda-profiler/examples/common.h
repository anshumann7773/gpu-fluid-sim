// Shared by the two example programs.
#pragma once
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
constexpr int REPEATS = 8;

__device__ int thread_number() { return blockIdx.x * blockDim.x + threadIdx.x; }

// The arrays a, b and c in GPU memory, and which kernels to run.
struct Example {
    Example(int argc, char** argv) : argc(argc), argv(argv) {
        for (float** array : {&a, &b, &c}) {
            CHECK(cudaMalloc(array, N * sizeof(float)));
            CHECK(cudaMemset(*array, 0, N * sizeof(float)));
        }
    }
    ~Example() {
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaGetLastError());           // catches a kernel that could not start
        for (float* array : {a, b, c}) cudaFree(array);
    }

    // Without arguments, every kernel runs.
    bool chosen(const char* name) const {
        for (int i = 1; i < argc; ++i)
            if (!std::strcmp(argv[i], name)) return true;
        return argc == 1;
    }

    // Each number in b says where to go next, in one long chain through the array.
    int* chain() {
        std::vector<int> next(N);
        for (int i = 0; i < N; ++i) next[i] = int((i * 1103515245ll + 12345) % N);
        CHECK(cudaMemcpy(b, next.data(), N * sizeof(int), cudaMemcpyHostToDevice));
        return reinterpret_cast<int*>(b);
    }

    int argc;
    char** argv;
    float *a, *b, *c;
};
