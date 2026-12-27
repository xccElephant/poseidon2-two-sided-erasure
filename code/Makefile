# Makefile for Unified Poseidon2-64 & Poseidon2-31 Two-Sided Full-Round Erasure Verification Suite
# Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)

SHELL      := /bin/bash
CXX        ?= g++
CXXFLAGS   ?= -O3 -std=c++17 -fopenmp -Wall -Wextra
PYTHON     ?= python3
PYTEST     ?= pytest
BUILD_DIR  ?= /tmp/poseidon2_erasure_bin

CPP_TARGETS := \
	$(BUILD_DIR)/solve_rf4_goldilocks \
	$(BUILD_DIR)/solve_poseidon2_31 \
	$(BUILD_DIR)/solve_poseidon2_64 \
	$(BUILD_DIR)/solve_m31_16 \
	$(BUILD_DIR)/solve_poseidon2_bls3

.PHONY: all test verify-witnesses build-cpp verify-cpp-rf4 paper clean

# Fast deterministic CI verification (pure-Python tests + all 42 witness entries + C++17 build check)
all: test verify-witnesses build-cpp

test:
	cd .. && $(PYTEST)

verify-witnesses:
	cd .. && $(PYTHON) scripts/verify_witnesses.py data/witnesses.json
	cd .. && $(PYTHON) scripts/ingest_witnesses.py --check-only
	cd .. && $(PYTHON) -O verify_pqpok_ci.py
	cd .. && $(PYTHON) -O verify_poseidon2_bls3.py

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/solve_rf4_goldilocks: solve_rf4_goldilocks.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

# Note: compile solve_poseidon2_31 with -O2 to avoid GCC 11.4 -O3 auto-vectorization bug on kb24
$(BUILD_DIR)/solve_poseidon2_31: solve_poseidon2_31.cpp | $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -fopenmp $< -o $@

$(BUILD_DIR)/solve_poseidon2_64: solve_poseidon2_64.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -fopenmp $< -o $@

$(BUILD_DIR)/solve_m31_16: solve_m31_16.cpp | $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -fopenmp $< -o $@

$(BUILD_DIR)/solve_poseidon2_bls3: solve_poseidon2_bls3.cpp rc3_bls12.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

build-cpp: $(CPP_TARGETS)

verify-cpp-rf4: $(BUILD_DIR)/solve_rf4_goldilocks
	$(BUILD_DIR)/solve_rf4_goldilocks

paper:
	cd ../paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

clean:
	rm -rf $(BUILD_DIR)
	rm -rf ../__pycache__ ../poseidon2_erasure/__pycache__ ../tests/__pycache__ ../scripts/__pycache__ ../.pytest_cache
