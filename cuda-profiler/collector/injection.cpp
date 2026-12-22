// The entry point. CUDA loads this library into any program that starts with
// CUDA_INJECTION64_PATH set, and calls InitializeInjection before anything else.
// So the profiled program does not have to be changed or compiled again.
//
//   PROFILER_MODE   trace, counters or samples
//   PROFILER_OUT    start of the file name for the results. The process number and
//                   ".jsonl" are added, because a program can start others.
#include "collector.h"

#include <unistd.h>

#include <cstring>
#include <mutex>

namespace {

Collector* collector = nullptr;
std::recursive_mutex lock;       // programs may launch kernels from several threads

uint64_t threads_of(CUpti_CallbackId id, const void* params) {
    const auto product = [](const auto& p) {
        return uint64_t(p.gridDimX) * p.gridDimY * p.gridDimZ * p.blockDimX * p.blockDimY * p.blockDimZ;
    };
    switch (id) {
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
            return product(*static_cast<const cuLaunchKernel_params*>(params));
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
        case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz:
            return product(*static_cast<const cuLaunchKernelEx_params*>(params)->config);
        default:
            return 0;
    }
}

void CUPTIAPI on_event(void*, CUpti_CallbackDomain domain, CUpti_CallbackId id, const void* data) {
    std::lock_guard<std::recursive_mutex> guard(lock);
    if (!collector) return;
    if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
        const auto& resource = *static_cast<const CUpti_ResourceData*>(data);
        if (id == CUPTI_CBID_RESOURCE_CONTEXT_CREATED) collector->context_created(resource.context);
        if (id == CUPTI_CBID_RESOURCE_MODULE_LOADED)
            collector->module_loaded(
                *static_cast<const CUpti_ModuleResourceData*>(resource.resourceDescriptor));
    } else if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
        const auto& call = *static_cast<const CUpti_CallbackData*>(data);
        const Launch launch{call.context, call.symbolName, threads_of(id, call.functionParams)};
        if (call.callbackSite == CUPTI_API_ENTER) collector->before_launch(launch);
        else collector->after_launch(launch);
    }
}

void finish() {
    std::lock_guard<std::recursive_mutex> guard(lock);
    if (collector) collector->finish();
    collector = nullptr;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int InitializeInjection() {
    const char* mode = std::getenv("PROFILER_MODE");
    const char* out = std::getenv("PROFILER_OUT");
    if (!mode || !out) return 1;
    const std::string path = std::string(out) + "." + std::to_string(getpid()) + ".jsonl";
    std::FILE* file = std::fopen(path.c_str(), "w");
    if (!file) {
        std::fprintf(stderr, "[profiler] cannot write to %s\n", path.c_str());
        return 1;
    }
    if (!std::strcmp(mode, "trace")) collector = make_trace(file);
    if (!std::strcmp(mode, "counters")) collector = make_counters(file);
    if (!std::strcmp(mode, "samples")) collector = make_samples(file);
    if (!collector) {
        std::fprintf(stderr, "[profiler] unknown mode %s\n", mode);
        return 1;
    }

    CUpti_SubscriberHandle subscriber;
    if (!TRY(cuptiSubscribe(&subscriber, on_event, nullptr))) return 1;
    cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED);
    cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED);
    if (std::strcmp(mode, "trace"))                 // the trace sees launches by itself
        for (CUpti_CallbackId id : {CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel,
                                    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                                    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx,
                                    CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz})
            cuptiEnableCallback(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API, id);
    collector->start();
    // CUDA registered its own clean-up earlier, so this runs first, while the GPU
    // can still be asked for results.
    std::atexit(finish);
    return 1;
}
