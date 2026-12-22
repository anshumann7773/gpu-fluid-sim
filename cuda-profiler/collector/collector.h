// What every collector shares: error checks, kernel names and the output file.
#pragma once
#include <cuda.h>
#include <cupti.h>
#include <cxxabi.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

// CUPTI fills structs whose first field says how large the caller thinks they are.
// `Sized<X_Params> p(X_Params_STRUCT_SIZE)` starts one with everything else at zero.
template <class Params>
struct Sized : Params {
    explicit Sized(size_t size) : Params{} { this->structSize = size; }
};
#define SIZED(type, name) Sized<type> name(type##_STRUCT_SIZE)

inline std::string error_text(CUptiResult result) {
    const char* text = nullptr;
    cuptiGetResultString(result, &text);
    return text ? text : "unknown error";
}

// A failing profiler must not stop the program it is watching. This reports the
// problem and returns false, and the collector then switches itself off.
#define TRY(call) succeeded((call), #call)
inline bool succeeded(CUptiResult result, const char* call) {
    if (result == CUPTI_SUCCESS) return true;
    std::fprintf(stderr, "[profiler] %.*s: %s\n", int(std::string(call).find('(')), call,
                 error_text(result).c_str());
    return false;
}

// "_Z6matmulPfi" becomes "matmul(float*, int)".
inline std::string readable(const char* name) {
    int status = 0;
    char* text = abi::__cxa_demangle(name, nullptr, nullptr, &status);
    std::string result = status == 0 ? text : name;
    std::free(text);
    return result;
}

// Writes one JSON object per line:
//     Line(file, "copy").add("bytes", 4096).add("start", 17);
class Line {
public:
    Line(std::FILE* file, const char* type) : file_(file) { add("type", type); }
    ~Line() { std::fprintf(file_, "%s}\n", text_.c_str()); }
    Line(const Line&) = delete;
    Line& operator=(const Line&) = delete;

    Line& add(const char* key, const std::string& value) {
        std::string quoted = "\"";
        for (char c : value) {
            if (c == '"' || c == '\\') quoted += '\\';
            quoted += c >= 0 && c < 32 ? ' ' : c;
        }
        return raw(key, quoted + "\"");
    }
    Line& add(const char* key, const char* value) { return add(key, std::string(value ? value : "")); }
    Line& add(const char* key, double value) {
        char text[32];
        std::snprintf(text, sizeof text, "%.9g", value);
        // JSON has no way to write infinity or "not a number".
        return raw(key, value - value == 0 ? text : "null");
    }
    template <class Integer>
    Line& add(const char* key, Integer value) { return raw(key, std::to_string(value)); }
    Line& add(const char* key, int64_t x, int64_t y, int64_t z) {
        return raw(key, "[" + std::to_string(x) + "," + std::to_string(y) + "," + std::to_string(z) + "]");
    }

private:
    Line& raw(const char* key, const std::string& value) {
        text_ += std::string(text_.empty() ? "{\"" : ",\"") + key + "\":" + value;
        return *this;
    }
    std::FILE* file_;
    std::string text_;
};

// One kernel launch, seen from the CPU at the moment of the call.
struct Launch {
    CUcontext context;
    CUfunction kernel;
    const char* name;
    uint64_t threads;
};

// One way of measuring. Each needs its own run of the program, because they would
// disturb each other.
class Collector {
public:
    explicit Collector(std::FILE* file) : file_(file) {}
    virtual ~Collector() = default;
    virtual void start() {}                          // before CUDA does anything
    virtual void context_created(CUcontext) {}
    virtual void module_loaded(const CUpti_ModuleResourceData&) {}
    virtual void before_launch(const Launch&) {}
    virtual void after_launch(const Launch&) {}
    virtual void finish() {}                         // when the program ends

protected:
    std::FILE* const file_;
};

Collector* make_trace(std::FILE* file);
Collector* make_counters(std::FILE* file);
Collector* make_samples(std::FILE* file);
