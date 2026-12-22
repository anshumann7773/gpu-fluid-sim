// Small helpers shared by the CUDA programs: error checks, GPU arrays, timing.
#pragma once

#include <cuda_runtime.h>

#include <utility>

#include "common.h"

// CUDA calls report problems through a return code that is easy to ignore.
// This wrapper stops the program at the first failure and says where it was.
#define CHECK(call)                                                             \
    do {                                                                        \
        const cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,             \
                         cudaGetErrorString(err));                              \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

// An array in GPU memory, filled from a CPU array and freed automatically.
template <class T>
class GpuArray {
public:
    explicit GpuArray(const std::vector<T>& source) : count_(source.size()) {
        CHECK(cudaMalloc(&data_, bytes()));
        CHECK(cudaMemcpy(data_, source.data(), bytes(), cudaMemcpyHostToDevice));
    }
    ~GpuArray() { cudaFree(data_); }
    GpuArray(const GpuArray&) = delete;
    GpuArray& operator=(const GpuArray&) = delete;

    T* data() { return data_; }
    std::vector<T> download() const {
        std::vector<T> result(count_);
        CHECK(cudaMemcpy(result.data(), data_, bytes(), cudaMemcpyDeviceToHost));
        return result;
    }
    // Exchanges the two pointers. No data is copied.
    void swap(GpuArray& other) { std::swap(data_, other.data_); }

private:
    size_t bytes() const { return count_ * sizeof(T); }
    size_t count_;
    T* data_ = nullptr;
};

// Kernel launches return immediately and the GPU works through them in order.
// Events are timestamps taken on the GPU itself, so they measure the real work
// and not just the time the CPU needed to submit it.
class GpuTimer {
public:
    GpuTimer() {
        CHECK(cudaEventCreate(&start_));
        CHECK(cudaEventCreate(&stop_));
        CHECK(cudaEventRecord(start_));
    }
    ~GpuTimer() {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
    double seconds() {
        CHECK(cudaEventRecord(stop_));
        CHECK(cudaEventSynchronize(stop_));
        CHECK(cudaGetLastError());     // catches a failed kernel launch
        float ms = 0.f;
        CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        return ms / 1000.0;
    }

private:
    cudaEvent_t start_, stop_;
};

// Number of blocks needed to cover `cells` cells, rounded up.
inline unsigned blocks_for(int cells, int per_block) {
    return (cells + per_block - 1) / per_block;
}
