CXX  ?= g++
NVCC ?= nvcc
CUDA ?= /usr/local/cuda

# CUPTI is NVIDIA's library for profilers. It usually comes with CUDA. Colab leaves it
# out, and there `pip install nvidia-cuda-cupti` with CUDA's version number adds it.
CUPTI ?= $(patsubst %/include/cupti_range_profiler.h,%,$(firstword \
           $(wildcard $(CUDA)/extras/CUPTI/include/cupti_range_profiler.h) \
           $(wildcard $(shell python3 -c "import nvidia; print(*nvidia.__path__)" 2>/dev/null)/cu13/include/cupti_range_profiler.h)))
CUPTI_LIB := $(firstword $(wildcard $(CUPTI)/lib64 $(CUPTI)/lib))

CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
CXXFLAGS += -fPIC -fvisibility=hidden -isystem $(CUDA)/include -isystem $(CUPTI)/include
LDFLAGS  += -shared -L$(CUPTI_LIB) -l:libcupti.so.13 -l:libnvperf_host.so -L$(CUDA)/lib64/stubs -lcuda -Wl,-rpath,$(CUPTI_LIB)
NVFLAGS  ?= -O3 -std=c++17 -lineinfo

.PHONY: all collector examples check clean
all: collector examples
collector: build/libcollector.so
examples: $(patsubst examples/%.cu,build/%,$(wildcard examples/*.cu))

build/libcollector.so: $(wildcard collector/*.cpp) collector/collector.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(wildcard collector/*.cpp) $(LDFLAGS) -o $@

build/%: examples/%.cu examples/common.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $< -o $@

check:
	python -m pytest -q

clean:
	rm -rf build
