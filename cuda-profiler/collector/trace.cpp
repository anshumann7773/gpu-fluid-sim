// Mode "trace": when every kernel, copy and CUDA call began and ended. CUPTI fills
// buffers in the background, so this changes the program's speed very little.
#include "collector.h"

#include <cstring>

namespace {

std::FILE* output = nullptr;        // CUPTI's buffer functions have no user pointer

const char* memory_kind(int kind) {
    switch (kind) {
        case CUPTI_ACTIVITY_MEMORY_KIND_PAGEABLE: return "pageable";
        case CUPTI_ACTIVITY_MEMORY_KIND_PINNED: return "pinned";
        case CUPTI_ACTIVITY_MEMORY_KIND_DEVICE:
        case CUPTI_ACTIVITY_MEMORY_KIND_DEVICE_STATIC: return "gpu";
        case CUPTI_ACTIVITY_MEMORY_KIND_MANAGED:
        case CUPTI_ACTIVITY_MEMORY_KIND_MANAGED_STATIC: return "managed";
        default: return "other";
    }
}

void write(const CUpti_Activity* record) {
    switch (record->kind) {
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL: {
            const auto& k = *reinterpret_cast<const CUpti_ActivityKernel10*>(record);
            Line(output, "kernel").add("name", readable(k.name)).add("start", k.start).add("end", k.end)
                .add("grid", k.gridX, k.gridY, k.gridZ).add("block", k.blockX, k.blockY, k.blockZ)
                .add("registers", k.registersPerThread)
                .add("shared_bytes", k.staticSharedMemory + k.dynamicSharedMemory)
                .add("stack_bytes", k.localMemoryPerThread)
                .add("stream", k.streamId).add("id", k.correlationId);
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMCPY: {
            const auto& c = *reinterpret_cast<const CUpti_ActivityMemcpy6*>(record);
            Line(output, "copy").add("from", memory_kind(c.srcKind)).add("to", memory_kind(c.dstKind))
                .add("bytes", c.bytes).add("start", c.start).add("end", c.end)
                .add("stream", c.streamId).add("id", c.correlationId);
            break;
        }
        case CUPTI_ACTIVITY_KIND_MEMSET: {
            const auto& m = *reinterpret_cast<const CUpti_ActivityMemset4*>(record);
            Line(output, "memset").add("bytes", m.bytes).add("start", m.start).add("end", m.end)
                .add("stream", m.streamId).add("id", m.correlationId);
            break;
        }
        case CUPTI_ACTIVITY_KIND_RUNTIME: {
            const auto& call = *reinterpret_cast<const CUpti_ActivityAPI*>(record);
            const char* name = nullptr;
            cuptiGetCallbackName(CUPTI_CB_DOMAIN_RUNTIME_API, call.cbid, &name);
            Line(output, "call").add("name", name).add("start", call.start).add("end", call.end)
                .add("thread", call.threadId).add("id", call.correlationId);
            break;
        }
        case CUPTI_ACTIVITY_KIND_DEVICE: {
            const auto& d = *reinterpret_cast<const CUpti_ActivityDevice5*>(record);
            Line(output, "gpu").add("name", d.name).add("processors", d.numMultiprocessors)
                .add("warps_per_processor", d.maxWarpsPerMultiprocessor)
                .add("clock_khz", d.coreClockRate).add("memory_bytes", d.globalMemorySize)
                .add("memory_kbytes_per_s", d.globalMemoryBandwidth).add("l2_bytes", d.l2CacheSize);
            break;
        }
        case CUPTI_ACTIVITY_KIND_ENVIRONMENT: {
            const auto& e = *reinterpret_cast<const CUpti_ActivityEnvironment*>(record);
            if (e.environmentKind == CUPTI_ACTIVITY_ENVIRONMENT_SPEED)
                Line(output, "clock").add("time", e.timestamp).add("mhz", e.data.speed.smClock)
                    .add("memory_mhz", e.data.speed.memoryClock)
                    .add("slowed_by", int(e.data.speed.clocksThrottleReasons));
            break;
        }
        default: break;
    }
}

void CUPTIAPI give_buffer(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = 4 << 20;
    *buffer = static_cast<uint8_t*>(std::aligned_alloc(8, *size));
    *max_records = 0;
}

void CUPTIAPI take_buffer(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t used) {
    CUpti_Activity* record = nullptr;
    while (cuptiActivityGetNextRecord(buffer, used, &record) == CUPTI_SUCCESS) write(record);
    std::free(buffer);
}

class Trace : public Collector {
public:
    using Collector::Collector;

    void start() override {
        output = file_;
        TRY(cuptiActivityRegisterCallbacks(give_buffer, take_buffer));
        for (CUpti_ActivityKind kind : {CUPTI_ACTIVITY_KIND_DEVICE, CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                                        CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET,
                                        CUPTI_ACTIVITY_KIND_RUNTIME, CUPTI_ACTIVITY_KIND_ENVIRONMENT})
            TRY(cuptiActivityEnable(kind));
        mark("begin");
    }

    void finish() override {
        mark("finish");
        TRY(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
        // Buffers CUPTI still holds are written while the program shuts down.
        std::fflush(file_);
    }

private:
    void mark(const char* moment) {
        uint64_t now = 0;
        cuptiGetTimestamp(&now);
        Line(file_, moment).add("time", now);
    }
};

}  // namespace

Collector* make_trace(std::FILE* file) { return new Trace(file); }
