CXX      ?= g++
NVCC     ?= nvcc
PYTHON   ?= python3
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
NVFLAGS  ?= -O3 -std=c++17

HEADERS := $(wildcard src/*.h)
CUDA    := $(addprefix build/,lbm_cuda_naive lbm_cuda_fused lbm_cuda_fused_aos \
             lbm_cuda_twostep bandwidth)

# Simulated flows for the surrogate, 200 per file. In each kind, the last two seeds
# are for validation and testing. Triangles are never used for training.
DATA := $(patsubst %,data/basic_%.bin,11 12 13 14 15 16 17 18 19) \
        $(patsubst %,data/polygon_%.bin,31 32 33 34 35 36 37 38 39) data/triangle_2.bin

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

# The name says what is in the file: data/<kind>_<seed>.bin
data/%.bin: build/make_dataset
	build/make_dataset --count 200 --shapes $(word 1,$(subst _, ,$*)) \
	  --seed $(word 2,$(subst _, ,$*)) --out $@

build/lbm_cuda_fused_aos: src/lbm_cuda_fused.cu $(HEADERS) | build results
	$(NVCC) $(NVFLAGS) -DLAYOUT_AOS $< -o $@

# Runs without a GPU.
check: cpu
	$(PYTHON) tests/check_cuda_logic.py
	$(PYTHON) tests/check_physics.py

clean:
	rm -rf build
