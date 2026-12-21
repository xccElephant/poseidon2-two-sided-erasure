# Makefile for Poseidon2-64 Two-Sided Full-Round Erasure Verification Suite
# Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)

SHELL    := /bin/bash
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fopenmp -Wall -Wextra
PYTHON   ?= python3
BUILD_BIN ?= /tmp/solve_rf4_goldilocks

.PHONY: all verify-py verify-cpp clean

all: verify-py verify-cpp

verify-py:
	$(PYTHON) verify_all.py

$(BUILD_BIN): solve_rf4_goldilocks.cpp
	$(CXX) $(CXXFLAGS) solve_rf4_goldilocks.cpp -o $(BUILD_BIN)

verify-cpp: $(BUILD_BIN)
	$(BUILD_BIN)

verify-log: $(BUILD_BIN)
	set -euo pipefail; { $(PYTHON) verify_all.py; echo ""; $(BUILD_BIN); } | tee verify_output.txt

clean:
	rm -f $(BUILD_BIN)
	rm -rf __pycache__
