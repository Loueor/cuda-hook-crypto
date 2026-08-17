# uva_probe Makefile — self-contained, sm_89
GPU_ARCH ?= sm_89

uva_probe: uva_probe.cu
	nvcc -arch=$(GPU_ARCH) -O2 -o $@ $< -lcuda -lcudart

clean:
	rm -f uva_probe
