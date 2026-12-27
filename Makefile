PYTHON ?= python
BUILD_DIR ?= build
CMAKE_FLAGS ?= -DLATTICE_OPENMP=ON -DLATTICE_CUDA=OFF -DLATTICE_TESTS=ON -DLATTICE_BENCHMARKS=ON -DLATTICE_PYTHON_BINDINGS=ON

.PHONY: help build test bench snapshot figures lint format clean

help:
	@echo "Targets:"
	@echo "  build     Configure and compile C++/CUDA targets in $(BUILD_DIR)/"
	@echo "  test      Run pytest suite (and CTest when compiled)"
	@echo "  bench     Run Python/C++/CUDA benchmarks"
	@echo "  snapshot  Capture evening US option chains, prices, rates, and dividends"
	@echo "  figures   Generate README charts from collected data and results"
	@echo "  lint      Run ruff linter"
	@echo "  format    Format Python code with ruff"
	@echo "  clean     Remove build artifacts and caches"

build:
	cmake -S . -B $(BUILD_DIR) $(CMAKE_FLAGS)
	cmake --build $(BUILD_DIR) --config Release --parallel

test:
	$(PYTHON) -m pytest -v
	@if [ -f "$(BUILD_DIR)/CTestTestfile.cmake" ]; then ctest --test-dir $(BUILD_DIR) --output-on-failure; fi

bench:
	$(PYTHON) benchmarks/bench_convergence.py
	$(PYTHON) benchmarks/bench_memory.py
	$(PYTHON) benchmarks/bench_python.py

snapshot:
	$(PYTHON) scripts/snapshot.py

figures:
	$(PYTHON) scripts/make_figures.py

lint:
	ruff check python tests scripts benchmarks

format:
	ruff format python tests scripts benchmarks

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ('$(BUILD_DIR)', '.pytest_cache', '.ruff_cache') if pathlib.Path(p).exists()]"
