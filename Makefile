CXX      ?= g++
NVCC     ?= nvcc
PYTHON   ?= python3
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
NVFLAGS  ?= -O3 -std=c++17

HEADERS := $(wildcard src/*.h)
CUDA    := $(addprefix build/,lbm_cuda_naive lbm_cuda_fused lbm_cuda_fused_aos \
             lbm_cuda_twostep bandwidth)

.PHONY: cpu cuda check clean
cpu: build/lbm_cpu
cuda: $(CUDA)

build results:
	mkdir -p $@

build/%: src/%.cpp $(HEADERS) | build results
	$(CXX) $(CXXFLAGS) $< -o $@

build/%: src/%.cu $(HEADERS) | build results
	$(NVCC) $(NVFLAGS) $< -o $@

build/make_dataset: surrogate/make_dataset.cpp $(HEADERS) | build results
	mkdir -p data
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

build/lbm_cuda_fused_aos: src/lbm_cuda_fused.cu $(HEADERS) | build results
	$(NVCC) $(NVFLAGS) -DLAYOUT_AOS $< -o $@

# Runs without a GPU.
check: cpu
	$(PYTHON) tests/check_cuda_logic.py
	$(PYTHON) tests/check_physics.py

clean:
	rm -rf build
