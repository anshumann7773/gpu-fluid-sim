// Mode "counters": reads the GPU's hardware counters around single launches.
//
// The GPU can count only a few things at once, so CUPTI runs a measured launch
// several times, restoring its memory in between. That is slow. A kernel that is
// launched often is therefore measured at its 1st, 4th, 16th, 64th, ... launch only.
#include "collector.h"

#include <cupti_profiler_host.h>
#include <cupti_profiler_target.h>
#include <cupti_range_profiler.h>
#include <cupti_target.h>

#include <map>
#include <set>
#include <sstream>
#include <vector>

namespace {

class Counters : public Collector {
public:
    using Collector::Collector;

    void context_created(CUcontext context) override {
        if (context_) return;                          // one GPU is enough for now
        if (prepare(context)) context_ = context;
    }

    void before_launch(const Launch& launch) override {
        measuring_ = launch.context == context_ && context_ && worth_measuring(launch) && begin();
    }

    void after_launch(const Launch& launch) override {
        if (!measuring_) return;
        measuring_ = false;
        if (!end()) context_ = nullptr;                // give up after the first problem
        else write(launch);
    }

    void finish() override { std::fflush(file_); }

private:
    // Launches of one kernel can differ a lot in size, so each doubling of the
    // number of threads counts as a kernel of its own.
    bool worth_measuring(const Launch& launch) {
        int size = 0;
        while (launch.threads >> (size + 1)) ++size;
        uint64_t count = ++launches_[{launch.name, size}];
        while (count % 4 == 0) count /= 4;
        return count == 1;                             // a power of four
    }

    bool prepare(CUcontext context) {
        SIZED(CUpti_Profiler_Initialize_Params, initialize);
        if (!TRY(cuptiProfilerInitialize(&initialize))) return false;
        CUdevice device;
        cuCtxGetDevice(&device);
        SIZED(CUpti_Device_GetChipName_Params, chip);
        chip.deviceIndex = size_t(device);
        if (!TRY(cuptiDeviceGetChipName(&chip))) return false;

        // Which counters this driver lets us read.
        SIZED(CUpti_Profiler_GetCounterAvailability_Params, available);
        available.ctx = context;
        if (!TRY(cuptiProfilerGetCounterAvailability(&available))) return false;
        availability_.resize(available.counterAvailabilityImageSize);
        available.pCounterAvailabilityImage = availability_.data();
        if (!TRY(cuptiProfilerGetCounterAvailability(&available))) return false;

        SIZED(CUpti_Profiler_Host_Initialize_Params, host);
        host.profilerType = CUPTI_PROFILER_TYPE_RANGE_PROFILER;
        host.pChipName = chip.pChipName;
        host.pCounterAvailabilityImage = availability_.data();
        if (!TRY(cuptiProfilerHostInitialize(&host))) return false;
        host_ = host.pHostObject;

        // profiler/metrics.py chooses the metrics. Some exist only on some chips, and
        // asking for an unknown one would make CUPTI refuse all that follow.
        const std::set<std::string> known = known_metrics();
        const char* wanted = std::getenv("PROFILER_METRICS");
        std::istringstream names(wanted ? wanted : "gpu__time_duration.sum");
        for (std::string name; std::getline(names, name, ',');) {
            if (!known.count(name.substr(0, name.find('.')))) {
                Line(file_, "missing").add("metric", name);
                continue;
            }
            const char* pointer = name.c_str();
            SIZED(CUpti_Profiler_Host_ConfigAddMetrics_Params, add);
            add.pHostObject = host_;
            add.ppMetricNames = &pointer;
            add.numMetrics = 1;
            if (!TRY(cuptiProfilerHostConfigAddMetrics(&add))) return false;
            metrics_.push_back(name);
        }
        for (const std::string& name : metrics_) names_.push_back(name.c_str());

        SIZED(CUpti_Profiler_Host_GetConfigImageSize_Params, size);
        size.pHostObject = host_;
        if (!TRY(cuptiProfilerHostGetConfigImageSize(&size))) return false;
        config_.resize(size.configImageSize);
        SIZED(CUpti_Profiler_Host_GetConfigImage_Params, image);
        image.pHostObject = host_;
        image.configImageSize = config_.size();
        image.pConfigImage = config_.data();
        if (!TRY(cuptiProfilerHostGetConfigImage(&image))) return false;
        SIZED(CUpti_Profiler_Host_GetNumOfPasses_Params, passes);
        passes.configImageSize = config_.size();
        passes.pConfigImage = config_.data();
        if (!TRY(cuptiProfilerHostGetNumOfPasses(&passes))) return false;
        Line(file_, "counting").add("chip", chip.pChipName).add("passes", passes.numOfPasses);

        SIZED(CUpti_RangeProfiler_Enable_Params, enable);
        enable.ctx = context;
        if (!TRY(cuptiRangeProfilerEnable(&enable))) return false;
        profiler_ = enable.pRangeProfilerObject;

        SIZED(CUpti_RangeProfiler_GetCounterDataSize_Params, data);
        data.pRangeProfilerObject = profiler_;
        data.pMetricNames = names_.data();
        data.numMetrics = names_.size();
        data.maxNumOfRanges = data.maxNumRangeTreeNodes = 1;
        if (!TRY(cuptiRangeProfilerGetCounterDataSize(&data))) return false;
        data_.resize(data.counterDataSize);
        return true;
    }

    std::set<std::string> known_metrics() {
        std::set<std::string> known;
        for (int type = 0; type < CUPTI_METRIC_TYPE__COUNT; ++type) {
            SIZED(CUpti_Profiler_Host_GetBaseMetrics_Params, base);
            base.pHostObject = host_;
            base.metricType = CUpti_MetricType(type);
            if (cuptiProfilerHostGetBaseMetrics(&base) != CUPTI_SUCCESS) continue;
            known.insert(base.ppMetricNames, base.ppMetricNames + base.numMetrics);
        }
        return known;
    }

    bool begin() {
        SIZED(CUpti_RangeProfiler_CounterDataImage_Initialize_Params, clear);
        clear.pRangeProfilerObject = profiler_;
        clear.counterDataSize = data_.size();
        clear.pCounterData = data_.data();
        SIZED(CUpti_RangeProfiler_SetConfig_Params, config);
        config.pRangeProfilerObject = profiler_;
        config.configSize = config_.size();
        config.pConfig = config_.data();
        config.counterDataImageSize = data_.size();
        config.pCounterDataImage = data_.data();
        config.range = CUPTI_AutoRange;                // one range for each launch
        config.replayMode = CUPTI_KernelReplay;
        config.maxRangesPerPass = 1;
        config.numNestingLevels = config.minNestingLevel = config.targetNestingLevel = 1;
        SIZED(CUpti_RangeProfiler_Start_Params, start);
        start.pRangeProfilerObject = profiler_;
        return TRY(cuptiRangeProfilerCounterDataImageInitialize(&clear))
               && TRY(cuptiRangeProfilerSetConfig(&config)) && TRY(cuptiRangeProfilerStart(&start));
    }

    bool end() {
        SIZED(CUpti_RangeProfiler_Stop_Params, stop);
        stop.pRangeProfilerObject = profiler_;
        SIZED(CUpti_RangeProfiler_DecodeData_Params, decode);
        decode.pRangeProfilerObject = profiler_;
        return TRY(cuptiRangeProfilerStop(&stop)) && TRY(cuptiRangeProfilerDecodeData(&decode));
    }

    void write(const Launch& launch) {
        std::vector<double> values(names_.size());
        SIZED(CUpti_Profiler_Host_EvaluateToGpuValues_Params, evaluate);
        evaluate.pHostObject = host_;
        evaluate.pCounterDataImage = data_.data();
        evaluate.counterDataImageSize = data_.size();
        evaluate.ppMetricNames = names_.data();
        evaluate.numMetrics = names_.size();
        evaluate.pMetricValues = values.data();
        if (!TRY(cuptiProfilerHostEvaluateToGpuValues(&evaluate))) return;
        int stack = 0;                                 // what each thread keeps in slow memory
        cuFuncGetAttribute(&stack, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, launch.kernel);
        Line line(file_, "counters");
        line.add("name", readable(launch.name)).add("threads", launch.threads).add("stack_bytes", stack);
        for (size_t i = 0; i < values.size(); ++i) line.add(names_[i], values[i]);
    }

    CUcontext context_ = nullptr;
    bool measuring_ = false;
    std::map<std::pair<std::string, int>, uint64_t> launches_;
    std::vector<uint8_t> availability_, config_, data_;
    std::vector<std::string> metrics_;
    std::vector<const char*> names_;
    CUpti_Profiler_Host_Object* host_ = nullptr;
    CUpti_RangeProfiler_Object* profiler_ = nullptr;
};

}  // namespace

Collector* make_counters(std::FILE* file) { return new Counters(file); }
