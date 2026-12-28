CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Iinclude
.PHONY: all test demo clean
all: build/tensorforge build/tests
build:
	mkdir -p build
build/tensorforge: src/main.cpp src/tensorforge.cpp include/tensorforge.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/main.cpp src/tensorforge.cpp -o $@
build/tests: tests/test_tensorforge.cpp src/tensorforge.cpp include/tensorforge.hpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_tensorforge.cpp src/tensorforge.cpp -o $@
test: all
	./build/tests
demo: all
	./build/tensorforge train --epochs 12 --checkpoint build/demo.ckpt --report artifacts/training.json
	./build/tensorforge infer --checkpoint build/demo.ckpt --prefix "BOS S0 V6 S1 V1 S2 V3 ASK S0"
clean:
	rm -rf build
.PHONY: test-cli report
test-cli: all
	python3 tests/test_cli.py
report:
	python3 tools/render_report.py
