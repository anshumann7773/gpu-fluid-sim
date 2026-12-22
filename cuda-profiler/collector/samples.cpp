// Mode "samples": every few thousand clock cycles, the GPU notes for one warp of
// each processor which instruction it is at and why it is not moving on. Many such
// notes show which source line the time goes to, and what it is waiting for.
#include "collector.h"

#include <cupti_pcsampling.h>

#include <map>
#include <tuple>
#include <vector>

namespace {

constexpr size_t MAX_PLACES = 8192;            // instructions per read-out
constexpr int LAUNCHES_PER_READ = 256;

class Samples : public Collector {
public:
    using Collector::Collector;

    void context_created(CUcontext context) override {
        if (!context_ && prepare(context)) context_ = context;
    }

    // Keeps the machine code, to find out later which source line it came from.
    void module_loaded(const CUpti_ModuleResourceData& module) override {
        CUpti_GetCubinCrcParams crc{};
        crc.size = CUpti_GetCubinCrcParamsSize;
        crc.cubin = module.pCubin;
        crc.cubinSize = module.cubinSize;
        if (cuptiGetCubinCrc(&crc) == CUPTI_SUCCESS)
            code_[crc.cubinCrc].assign(module.pCubin, module.pCubin + module.cubinSize);
    }

    void after_launch(const Launch& launch) override {
        if (context_ && launch.context == context_ && ++launches_ % LAUNCHES_PER_READ == 0) read();
    }

    void finish() override {
        if (!context_) return;
        cuCtxSynchronize();
        CUpti_PCSamplingDisableParams disable{};
        disable.size = CUpti_PCSamplingDisableParamsSize;
        disable.ctx = context_;
        TRY(cuptiPCSamplingDisable(&disable));       // moves the last samples into data_
        add_up();
        write();
        std::fflush(file_);
    }

private:
    using Place = std::tuple<uint64_t, std::string, uint64_t>;       // code, kernel, instruction

    bool prepare(CUcontext context) {
        CUpti_PCSamplingEnableParams enable{};
        enable.size = CUpti_PCSamplingEnableParamsSize;
        enable.ctx = context;
        if (!TRY(cuptiPCSamplingEnable(&enable))) return false;

        size_t reasons = 0;
        CUpti_PCSamplingGetNumStallReasonsParams count{};
        count.size = CUpti_PCSamplingGetNumStallReasonsParamsSize;
        count.ctx = context;
        count.numStallReasons = &reasons;
        if (!TRY(cuptiPCSamplingGetNumStallReasons(&count))) return false;
        std::vector<uint32_t> numbers(reasons);
        std::vector<char> text(reasons * CUPTI_STALL_REASON_STRING_SIZE);
        std::vector<char*> names(reasons);
        for (size_t i = 0; i < reasons; ++i) names[i] = &text[i * CUPTI_STALL_REASON_STRING_SIZE];
        CUpti_PCSamplingGetStallReasonsParams get{};
        get.size = CUpti_PCSamplingGetStallReasonsParamsSize;
        get.ctx = context;
        get.numStallReasons = reasons;
        get.stallReasonIndex = numbers.data();
        get.stallReasons = names.data();
        if (!TRY(cuptiPCSamplingGetStallReasons(&get))) return false;
        for (size_t i = 0; i < reasons; ++i) reasons_[numbers[i]] = names[i];

        places_.resize(MAX_PLACES);
        stalls_.resize(MAX_PLACES * reasons);
        for (size_t i = 0; i < MAX_PLACES; ++i) {
            places_[i] = {};
            places_[i].size = sizeof(CUpti_PCSamplingPCData);
            places_[i].stallReason = &stalls_[i * reasons];
        }
        data_.size = sizeof(CUpti_PCSamplingData);
        data_.collectNumPcs = MAX_PLACES;
        data_.pPcData = places_.data();

        CUpti_PCSamplingConfigurationInfo settings[4] = {};
        settings[0].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE;
        settings[0].attributeData.collectionModeData.collectionMode = CUPTI_PC_SAMPLING_COLLECTION_MODE_CONTINUOUS;
        settings[1].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_STALL_REASON;
        settings[1].attributeData.stallReasonData.stallReasonCount = reasons;
        settings[1].attributeData.stallReasonData.pStallReasonIndex = numbers.data();
        settings[2].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
        settings[2].attributeData.samplingDataBufferData.samplingDataBuffer = &data_;
        settings[3].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD;
        settings[3].attributeData.samplingPeriodData.samplingPeriod = 12;      // 2^12 cycles
        CUpti_PCSamplingConfigurationInfoParams configure{};
        configure.size = CUpti_PCSamplingConfigurationInfoParamsSize;
        configure.ctx = context;
        configure.numAttributes = 4;
        configure.pPCSamplingConfigurationInfo = settings;
        return TRY(cuptiPCSamplingSetConfigurationAttribute(&configure));
    }

    void read() {
        CUpti_PCSamplingGetDataParams get{};
        get.size = CUpti_PCSamplingGetDataParamsSize;
        get.ctx = context_;
        get.pcSamplingData = &data_;
        do {
            if (!TRY(cuptiPCSamplingGetData(&get))) return;
            add_up();
        } while (data_.remainingNumPcs > 0);
    }

    void add_up() {
        for (size_t i = 0; i < data_.totalNumPcs; ++i) {
            const CUpti_PCSamplingPCData& place = places_[i];
            auto& totals = totals_[{place.cubinCrc, place.functionName, place.pcOffset}];
            for (size_t k = 0; k < place.stallReasonCount; ++k)
                totals[place.stallReason[k].pcSamplingStallReasonIndex] += place.stallReason[k].samples;
        }
        dropped_ += data_.droppedSamples;
        data_.totalNumPcs = 0;
    }

    // Adds up the instructions of each source line. Every sample has a second version
    // that counts only cycles in which no warp at all could start an instruction.
    void write() {
        std::map<std::tuple<std::string, std::string, uint32_t, uint32_t>, uint64_t> lines;
        for (const auto& [place, totals] : totals_) {
            const auto& [crc, name, offset] = place;
            const auto [file, number] = source_line(crc, name, offset);
            for (const auto& [reason, samples] : totals) lines[{name, file, number, reason}] += samples;
        }
        const std::string start = "smsp__pcsamp_warps_issue_stalled_", idle = "_not_issued";
        for (const auto& [key, samples] : lines) {
            const auto& [name, file, number, index] = key;
            std::string reason = reasons_[index];
            if (reason.rfind(start, 0) != 0) continue;
            reason.erase(0, start.size());
            const bool stuck = reason.size() > idle.size()
                               && reason.compare(reason.size() - idle.size(), idle.size(), idle) == 0;
            if (stuck) reason.resize(reason.size() - idle.size());
            Line(file_, "samples").add("name", readable(name.c_str())).add("file", file)
                .add("line", number).add("reason", reason).add("stuck", int(stuck))
                .add("samples", samples);
        }
        Line(file_, "sampling").add("dropped", dropped_);
    }

    // Works only if the program was compiled with -lineinfo.
    std::pair<std::string, uint32_t> source_line(uint64_t crc, const std::string& name, uint64_t offset) {
        const auto code = code_.find(crc);
        if (code == code_.end()) return {"", 0};
        CUpti_GetSassToSourceCorrelationParams find{};
        find.size = CUpti_GetSassToSourceCorrelationParamsSize;
        find.cubin = code->second.data();
        find.cubinSize = code->second.size();
        find.functionName = name.c_str();
        find.pcOffset = offset;
        if (cuptiGetSassToSourceCorrelation(&find) != CUPTI_SUCCESS || !find.fileName) return {"", 0};
        std::string file = find.fileName;
        if (find.dirName && *find.dirName && file[0] != '/') file = std::string(find.dirName) + "/" + file;
        std::free(find.fileName);
        std::free(find.dirName);
        return {file, find.lineNumber};
    }

    CUcontext context_ = nullptr;
    std::map<uint64_t, std::vector<char>> code_;
    std::map<uint32_t, std::string> reasons_;
    std::vector<CUpti_PCSamplingPCData> places_;
    std::vector<CUpti_PCSamplingStallReason> stalls_;
    CUpti_PCSamplingData data_{};
    std::map<Place, std::map<uint32_t, uint64_t>> totals_;
    uint64_t launches_ = 0, dropped_ = 0;
};

}  // namespace

Collector* make_samples(std::FILE* file) { return new Samples(file); }
