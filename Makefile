NVCC     := /usr/local/cuda/bin/nvcc
CXX      := g++
ARCH     := -arch=sm_87
NVFLAGS  := -O3 -std=c++17 $(ARCH) --use_fast_math -lineinfo -Xcompiler "-O3 -march=native -pthread"
CXXFLAGS := -O3 -std=c++17 -march=native -pthread

all: orin-pack orin-q2k-convert orin-qwen4 orin-server

orin-pack: orin_packer.cpp orin_types.hpp
	$(CXX) $(CXXFLAGS) orin_packer.cpp -o orin-pack

orin-q2k-convert: orin_q2k_convert.cpp orin_types.hpp
	$(CXX) $(CXXFLAGS) -ffast-math orin_q2k_convert.cpp -o orin-q2k-convert

kernels_quant.o: kernels_quant.cu kernels_quant.cuh orin_types.hpp
	$(NVCC) $(NVFLAGS) -c kernels_quant.cu -o kernels_quant.o

kernels_ops.o: kernels_ops.cu kernels_ops.cuh orin_types.hpp
	$(NVCC) $(NVFLAGS) -c kernels_ops.cu -o kernels_ops.o

expert_cache.o: expert_cache.cpp expert_cache.hpp orin_types.hpp
	$(CXX) $(CXXFLAGS) -I/usr/local/cuda/include -c expert_cache.cpp -o expert_cache.o

main.o: main.cu engine.cu kernels_quant.cuh kernels_ops.cuh expert_cache.hpp tokenizer.hpp orin_types.hpp
	$(NVCC) $(NVFLAGS) -c main.cu -o main.o

server.o: server.cu engine.cu mini_json.hpp qwen4_chat.hpp kernels_quant.cuh kernels_ops.cuh expert_cache.hpp tokenizer.hpp orin_types.hpp
	$(NVCC) $(NVFLAGS) -c server.cu -o server.o

orin-qwen4: main.o kernels_quant.o kernels_ops.o expert_cache.o
	$(NVCC) $(NVFLAGS) main.o kernels_quant.o kernels_ops.o expert_cache.o -o orin-qwen4 -lpthread

orin-server: server.o kernels_quant.o kernels_ops.o expert_cache.o
	$(NVCC) $(NVFLAGS) server.o kernels_quant.o kernels_ops.o expert_cache.o -o orin-server -lpthread

clean:
	rm -f *.o orin-pack orin-qwen4 orin-server orin-q2k-convert
