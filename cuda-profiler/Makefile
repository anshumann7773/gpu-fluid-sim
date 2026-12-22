CXX  ?= g++
NVCC ?= nvcc
CUDA ?= /usr/local/cuda

# CUPTI is NVIDIA's library for profilers. It comes with CUDA, in one of two places.
CUPTI ?= $(firstword $(wildcard $(CUDA)/extras/CUPTI) $(CUDA))
CUPTI_LIB := $(firstword $(wildcard $(CUPTI)/lib64 $(CUPTI)/lib))

CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
CXXFLAGS += -fPIC -fvisibility=hidden -isystem $(CUDA)/include -isystem $(CUPTI)/include
LDFLAGS  += -shared -L$(CUPTI_LIB) -lcupti -lnvperf_host -L$(CUDA)/lib64/stubs -lcuda -Wl,-rpath,$(CUPTI_LIB)
NVFLAGS  ?= -O3 -std=c++17 -lineinfo

.PHONY: all collector examples check clean
all: collector examples
collector: build/libcollector.so
examples: $(patsubst examples/%.cu,build/%,$(wildcard examples/*.cu))

build/libcollector.so: $(wildcard collector/*.cpp) collector/collector.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(wildcard collector/*.cpp) $(LDFLAGS) -o $@

build/%: examples/%.cu
	@mkdir -p build
	$(NVCC) $(NVFLAGS) $< -o $@

check:
	python -m pytest -q

clean:
	rm -rf build
