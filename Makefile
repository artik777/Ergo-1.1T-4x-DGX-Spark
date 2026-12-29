NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= -gencode=arch=compute_121a,code=sm_121a
NVCCFLAGS := -O3 -std=c++17 $(ARCH) --expt-relaxed-constexpr -Xcompiler=-fPIC -Iinclude -Icomm -Ikernels -Ipack -Iengine
LDFLAGS := -libverbs -lpthread -lcudart -lcuda -lcublas -lcublasLt

all: build/libergo_fast.so build/test_rdma_1hop build/test_ops_unit build/test_generate_cli

build:
	mkdir -p build

build/rdma_fabric.o: comm/rdma_fabric.cu comm/rdma_fabric.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/ergo_ops.o: kernels/ergo_ops.cu kernels/ergo_ops.cuh | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/decode_attn_fp8.o: kernels/decode_attn_fp8.cu kernels/decode_attn_fp8.cuh | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/ergo_weights.o: engine/ergo_weights.cu engine/ergo_weights.h pack/ergo_pack_format.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/dspark.o: engine/dspark.cu engine/dspark.h comm/rdma_fabric.h kernels/ergo_ops.cuh kernels/dspark_2stage_lm.cuh kernels/dspark_exl3_4bit_sm121.cuh kernels/dspark_drafter_v4.cuh pack/ergo_pack_format.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/eagle3.o: engine/eagle3.cu engine/eagle3.h engine/dspark.h comm/rdma_fabric.h kernels/fp8_gemv_fast_sm121.cuh kernels/dspark_drafter_v4.cuh pack/ergo_pack_format.h | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/ergo_engine.o: engine/ergo_engine.cu include/ergo_fast.h engine/ergo_weights.h engine/dspark.h engine/eagle3.h engine/sam_drafter.h engine/prefill_fast_ops.cuh comm/rdma_fabric.h kernels/ergo_ops.cuh kernels/decode_attn_fp8.cuh kernels/fp8_tc_gemm_sm121.cuh kernels/fp8_gemv_fast_sm121.cuh kernels/decode_fused_sharded_ops.cuh kernels/gumbel.cuh kernels/wo_lora.cuh kernels/wo_file.hpp kernels/cert_lm_head_sm121.cuh kernels/dspark_drafter_v4.cuh kernels/dense_fp8_fused_sm121.cuh kernels/int8_lm_head_fused_sm121.cuh kernels/exl3_v2_dense_sm121.cuh kernels/router_mma_sm121.cuh kernels/kv_q5_hadamard.cuh kernels/hstripe_combine_ops.cuh | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/libergo_fast.so: build/ergo_engine.o build/ergo_weights.o build/dspark.o build/eagle3.o build/rdma_fabric.o build/ergo_ops.o build/decode_attn_fp8.o | build
	$(NVCC) -shared $(ARCH) $^ $(LDFLAGS) -ldl -o $@

lib:
	mkdir -p lib

lib/libdecode_moe_sm121.so: kernels/decode_moe_sm121_v4.cu | lib
	$(NVCC) -O3 -std=c++17 $(ARCH) --use_fast_math -Xcompiler=-fPIC -shared $< -o $@

lib/libdecode_moe_v2_25bpw_sm121.so: kernels/decode_moe_v2_25bpw_sm121.cu | lib
	$(NVCC) -O3 -std=c++17 $(ARCH) --use_fast_math -Xcompiler=-fPIC -shared $< -o $@

lib/libdecode_moe_v2_hstripe_sm121.so: kernels/decode_moe_v2_hstripe_sm121.cu | lib
	$(NVCC) -O3 -std=c++17 $(ARCH) --use_fast_math -Xcompiler=-fPIC -shared $< -o $@

lib/libgrouped_prefill_fp8_v5.so: kernels/grouped_prefill_fp8_v5.cu | lib
	$(NVCC) -O3 -std=c++17 $(ARCH) --use_fast_math -Xcompiler=-fPIC -shared $< -o $@

lib/libgrouped_prefill_fp8_v6.so: kernels/grouped_prefill_fp8_v6.cu | lib
	$(NVCC) -O3 -std=c++17 $(ARCH) --use_fast_math -Xcompiler=-fPIC -shared $< -o $@

lib/libgrouped_prefill_fp8_v6_v2.so: kernels/grouped_prefill_fp8_v6_v2.cu | lib
	$(NVCC) -O3 -std=c++17 $(ARCH) --use_fast_math -Xcompiler=-fPIC -shared $< -o $@

lib/libgrouped_prefill_fp8_v7.so: kernels/grouped_prefill_fp8_v7.cu | lib
	$(NVCC) -O3 -std=c++17 $(ARCH) --use_fast_math -Xcompiler=-fPIC -shared $< -o $@

lib/libgrouped_prefill_fp8_v7_v2.so: kernels/grouped_prefill_fp8_v7_v2.cu | lib
	$(NVCC) -O3 -std=c++17 $(ARCH) --expt-relaxed-constexpr --use_fast_math -Xcompiler=-fPIC -shared $< -o $@

lib/libgrouped_prefill_fp8_v7_v2_hstripe.so: kernels/grouped_prefill_fp8_v7_v2_hstripe.cu | lib
	$(NVCC) -O3 -std=c++17 $(ARCH) --expt-relaxed-constexpr --use_fast_math -Xcompiler=-fPIC -shared $< -o $@

kernels: lib/libdecode_moe_sm121.so lib/libdecode_moe_v2_25bpw_sm121.so lib/libdecode_moe_v2_hstripe_sm121.so lib/libgrouped_prefill_fp8_v5.so lib/libgrouped_prefill_fp8_v6.so lib/libgrouped_prefill_fp8_v6_v2.so lib/libgrouped_prefill_fp8_v7.so lib/libgrouped_prefill_fp8_v7_v2.so lib/libgrouped_prefill_fp8_v7_v2_hstripe.so

build/test_rdma_1hop: tests/test_rdma_1hop.cu build/rdma_fabric.o | build
	$(NVCC) $(NVCCFLAGS) $^ $(LDFLAGS) -o $@

build/test_ops_unit: tests/test_ops_unit.cu build/ergo_ops.o | build
	$(NVCC) $(NVCCFLAGS) $^ -lcudart -o $@

build/test_generate_cli: tests/test_generate_cli.cpp build/libergo_fast.so | build
	g++ -O3 -std=c++17 -Iinclude $< -Lbuild -lergo_fast -Wl,-rpath,'$$ORIGIN' -o $@

clean:
	rm -rf build

.PHONY: all clean
