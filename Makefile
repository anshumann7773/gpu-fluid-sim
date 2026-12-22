CXX      ?= g++
NVCC     ?= nvcc
PYTHON   ?= python3
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
NVFLAGS  ?= -O3 -std=c++17

HEADERS := $(wildcard src/*.h)
CUDA    := $(addprefix build/,lbm_cuda_naive lbm_cuda_fused lbm_cuda_fused_aos \
             lbm_cuda_twostep bandwidth)

# Simulated flows for the surrogate, 200 per file. Seeds 11-17 are for training,
# 18 for validation, 19 for the final test. "unseen" has shapes never trained on.
DATA := $(patsubst %,data/seen_%.bin,11 12 13 14 15 16 17 18 19) data/unseen.bin

.PHONY: cpu cuda data check clean
cpu: build/lbm_cpu
cuda: $(CUDA)
data: $(DATA)

build results:
	mkdir -p $@

build/%: src/%.cpp $(HEADERS) | build results
	$(CXX) $(CXXFLAGS) $< -o $@

build/%: src/%.cu $(HEADERS) | build results
	$(NVCC) $(NVFLAGS) $< -o $@

build/make_dataset: surrogate/make_dataset.cpp $(HEADERS) | build results
	@mkdir -p data
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

data/seen_%.bin: build/make_dataset
	build/make_dataset --count 200 --seed $* --shapes train --out $@

data/unseen.bin: build/make_dataset
	build/make_dataset --count 200 --seed 2 --shapes unseen --out $@

build/lbm_cuda_fused_aos: src/lbm_cuda_fused.cu $(HEADERS) | build results
	$(NVCC) $(NVFLAGS) -DLAYOUT_AOS $< -o $@

# Runs without a GPU.
check: cpu
	$(PYTHON) tests/check_cuda_logic.py
	$(PYTHON) tests/check_physics.py

clean:
	rm -rf build
