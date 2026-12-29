CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
.PHONY: test bench clean
vision: vision.cpp filters.hpp
	$(CXX) $(CXXFLAGS) $(ARCH) -fopenmp vision.cpp -o vision

test: vision
	./vision test

bench: vision
	./vision

clean:
	rm -f vision stages.pgm
