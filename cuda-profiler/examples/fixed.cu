// The kernels of slow.cu after following the profiler's advice. Each does the same
// amount of useful work as before. memory_speed and arithmetic are missing, because
// they already use the GPU as well as they can.
#include "common.h"

// Neighbouring threads read neighbouring numbers.
__global__ void scattered_reads(float* a, const float* b) {
    const int i = thread_number();
    a[i] = b[i];
}

// Single precision.
__global__ void double_precision(float* a, int rounds) {
    const int i = thread_number();
    float x = i * 1e-9f, y = 0.5f;
    for (int k = 0; k < rounds; ++k) {
        x = x * y + 0.3f;
        y = y * x + 0.1f;
    }
    a[i] = x + y;
}

// The threads with a lot to do are next to each other, so they fill whole warps.
__global__ void different_paths(float* a, int rounds) {
    const int i = thread_number();
    const int mine = i < N / 32 ? rounds : 1;
    float x = i * 1e-9f;
    for (int k = 0; k < mine; ++k) x = x * x + 0.3f;
    a[i] = x;
}

// The same number of steps, by a thousand times more threads.
__global__ void few_threads(int* a, const int* next, int steps) {
    int place = unsigned(thread_number()) * 4099u % N;
    for (int k = 0; k < steps; ++k) place = next[place];
    a[thread_number()] = place;
}

// Every block does the same share.
__global__ void uneven_blocks(float* a, int rounds) {
    const int i = thread_number();
    float x = i * 1e-9f;
    for (int k = 0; k < rounds; ++k) x = x * x + 0.3f;
    a[i] = x;
}

// Each thread adds up 16 numbers and each block its threads' sums, in pairs. Only then
// does one thread per block add to the total.
__global__ void one_counter(int* total, const int* b) {
    __shared__ int sum[BLOCK];
    const int t = threadIdx.x;
    int mine = 0;
    for (int k = 0; k < 16; ++k) mine += b[(blockIdx.x * 16 + k) * BLOCK + t] + 1;
    sum[t] = mine;
    for (int half = BLOCK / 2; half > 0; half /= 2) {
        __syncthreads();
        if (t < half) sum[t] += sum[t + half];
    }
    if (t == 0) atomicAdd(total, sum[0]);
}

// After k rounds, a thread has the number that was k places further. So it can fetch
// that number at once, and wait for the others only once.
__global__ void many_barriers(float* a, int rounds) {
    __shared__ float x[BLOCK];
    x[threadIdx.x] = threadIdx.x;
    __syncthreads();
    float mine = x[(threadIdx.x + rounds) % BLOCK];
    for (int k = 0; k < rounds; ++k) mine *= 0.5f;
    a[thread_number()] = mine;
}

// One load brings four bytes.
__global__ void small_loads(float* a, const signed char* bytes) {
    const int i = thread_number();
    const char4* words = reinterpret_cast<const char4*>(bytes);
    int sum = 0;
    for (int k = 0; k < 16; ++k) {
        const char4 four = words[(i + k * BLOCK) % N];
        sum += four.x + four.y + four.z + four.w;
    }
    a[i] = sum;
}

// Calculates each number when it is needed instead of keeping a table.
__global__ void big_local_array(float* a, int rounds) {
    const int i = thread_number();
    float sum = 0;
    for (int k = 0; k < rounds; ++k) sum += float(i + ((i + k * 7) & 511));
    a[i] = sum;
}

// All rounds in one launch.
__global__ void tiny(float* a, int rounds) {
    float x = a[thread_number()];
    for (int k = 0; k < rounds; ++k) x += 1.f;
    a[thread_number()] = x;
}

int main(int argc, char** argv) {
    Example run(argc, argv);
    float *a = run.a, *b = run.b;
    int* ints = reinterpret_cast<int*>(b);
    int* result = reinterpret_cast<int*>(a);

    // In slow.cu, 256 threads did 2^20 rounds and the others 524.
    const int same_share = (256ll * (1 << 20) + 1023ll * 256 * 524) / (1024 * 256);
    for (int repeat = 0; repeat < REPEATS; ++repeat) {
        if (run.chosen("scattered_reads")) scattered_reads<<<N / BLOCK, BLOCK>>>(a, b);
        if (run.chosen("double_precision")) double_precision<<<N / BLOCK / 32, BLOCK>>>(a, 256);
        if (run.chosen("different_paths")) different_paths<<<N / BLOCK, BLOCK>>>(a, 512);
        if (run.chosen("uneven_blocks")) uneven_blocks<<<1024, BLOCK>>>(a, same_share);
        if (run.chosen("one_counter")) one_counter<<<N / BLOCK / 8 / 16, BLOCK>>>(result, ints);
        if (run.chosen("many_barriers")) many_barriers<<<4096, BLOCK>>>(a, 1000);
        if (run.chosen("small_loads")) small_loads<<<N / BLOCK / 4, BLOCK>>>(a, reinterpret_cast<signed char*>(b));
        if (run.chosen("big_local_array")) big_local_array<<<1024, BLOCK>>>(a, 64);
    }
    if (run.chosen("few_threads")) {
        const int* next = run.chain();
        for (int repeat = 0; repeat < REPEATS; ++repeat) few_threads<<<500, BLOCK>>>(result, next, 20);
    }
    if (run.chosen("tiny")) {
        tiny<<<1, BLOCK>>>(a, 500);
        float back = 0;
        CHECK(cudaMemcpy(&back, a, sizeof(float), cudaMemcpyDeviceToHost));
    }
}
