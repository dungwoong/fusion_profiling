#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_0(half_t* __restrict__ dtensor10000009_ptr, half_t* __restrict__ dtensor10000010_ptr, half_t const* __restrict__ dtensor10000006_ptr, half_t const* __restrict__ dtensor10000007_ptr, half_t const* __restrict__ dtensor10000008_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  half_t *stensor20000041_ptr = (half_t*)(buf + 256);
  half_t *stensor20000043_ptr = (half_t*)(buf + 128);
  half_t *stensor20000039_ptr = (half_t*)(buf + 49280);
  half_t *stensor30000036_ptr = (half_t*)(buf + 41088);
  half_t *stensor20000036_ptr = (half_t*)(buf + 32896);
  half_t *stensor20000037_ptr = (half_t*)(buf + 24704);
  half_t *stensor20000042_ptr = (half_t*)(buf + 16512);
  half_t *stensor30000037_ptr = (half_t*)(buf + 8320);
  half_t *stensor20000035_ptr = (half_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000006 -> stensor 20000035
  const half_t *dtensor10000006_tile_ptr = dtensor10000006_ptr  + blockIdx.x*1*16384 + blockIdx.z*64*64;
  using DTensor10000006TileLayout = Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<64>, Int<16384>>>;
  using STensor20000035InputAtom = tb::InputChunkedSyncCopy<half_t, decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<64>, Int<4096>>>{})), DTensor10000006TileLayout, NUM_THREADS>;
  // Copy for G->S: dtensor 10000007 -> stensor 20000036
  const half_t *dtensor10000007_tile_ptr = dtensor10000007_ptr  + blockIdx.x*1*262144 + blockIdx.y*256*1;
  using DTensor10000007TileLayout = Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<4096>, Int<262144>>>;
  using STensor20000036InputAtom = tb::InputChunkedAsyncCopy<half_t, decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<64>, Int<4096>>>{})), DTensor10000007TileLayout, NUM_THREADS>;
  half_t *stensor20000036_async_copy_buf = stensor30000036_ptr;
  // Copy for G->S: dtensor 10000008 -> stensor 20000037
  const half_t *dtensor10000008_tile_ptr = dtensor10000008_ptr  + blockIdx.x*1*262144 + blockIdx.y*256*64;
  using DTensor10000008TileLayout = Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<64>, Int<262144>>>;
  using STensor20000037InputAtom = tb::InputChunkedAsyncCopy<half_t, decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<64>, Int<4096>>>{})), DTensor10000008TileLayout, NUM_THREADS>;
  half_t *stensor20000037_async_copy_buf = stensor30000037_ptr;
  
  STensor20000035InputAtom::run(stensor20000035_ptr, dtensor10000006_tile_ptr, thread_idx);
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000041 -> dtensor 10000009
  half_t *dtensor10000009_tile_ptr = dtensor10000009_ptr  + blockIdx.x*1*262144 + blockIdx.y*64*256 + blockIdx.z*64*1;
  using DTensor10000009TileLayout = Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<256>, Int<262144>>>;
  using STensor20000041OutputAtom = tb::OutputChunkedSyncCopy<half_t, DTensor10000009TileLayout, decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<64>, Int<4096>>>{})), NUM_THREADS>;
  // Copy for S->G: stensor 20000043 -> dtensor 10000010
  half_t *dtensor10000010_tile_ptr = dtensor10000010_ptr  + blockIdx.x*1*4096 + blockIdx.y*1*256 + blockIdx.z*64*1;
  using DTensor10000010TileLayout = Layout<Shape<Int<64>, Int<1>, Int<1>>, Stride<Int<1>, Int<256>, Int<4096>>>;
  using STensor20000043OutputAtom = tb::OutputChunkedSyncCopy<half_t, DTensor10000010TileLayout, Layout<Shape<Int<64>, Int<1>, Int<1>>, Stride<Int<1>, Int<64>, Int<64>>>, NUM_THREADS>;
  
  tb::ClearAccumlatorKernel<half_t, 4096, NUM_THREADS>::run(stensor20000042_ptr, thread_idx);
  
  
  using Matmul20000039LayoutA = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20000039LayoutB = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20000039LayoutC = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20000039LayoutAAligned = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20000039LayoutBAligned = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20000039Kernel = tb::Matmul<half_t, SM80_16x8x16_F16F16F16F16_TN, Layout<Shape<Int<2>, Int<2>, _1>>, true, false, Matmul20000039LayoutA, Matmul20000039LayoutB, Matmul20000039LayoutC, Matmul20000039LayoutAAligned, Matmul20000039LayoutBAligned,NUM_THREADS, 1, false>;
  
  using Matmul20000041LayoutA = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20000041LayoutB = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20000041LayoutC = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<64>, Int<1>>>{}));
  using Matmul20000041LayoutAAligned = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20000041LayoutBAligned = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20000041Kernel = tb::Matmul<half_t, SM80_16x8x16_F16F16F16F16_TN, Layout<Shape<Int<2>, Int<2>, _1>>, true, false, Matmul20000041LayoutA, Matmul20000041LayoutB, Matmul20000041LayoutC, Matmul20000041LayoutAAligned, Matmul20000041LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20000041_accum = Matmul20000041Kernel::get_mma_rC(thread_idx);
  
  __syncthreads();
  
  {
    STensor20000037InputAtom::run(stensor20000037_async_copy_buf, dtensor10000008_tile_ptr, thread_idx);
    STensor20000036InputAtom::run(stensor20000036_async_copy_buf, dtensor10000007_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 4; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 4) {
        STensor20000037InputAtom::run(stensor20000037_ptr, dtensor10000008_tile_ptr + 4096*(for_idx+1), thread_idx);
        STensor20000036InputAtom::run(stensor20000036_ptr, dtensor10000007_tile_ptr + 64*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20000037_ptr, stensor20000037_async_copy_buf);
      SWAP(stensor20000036_ptr, stensor20000036_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      auto mma_rC = Matmul20000039Kernel::get_mma_rC(thread_idx);
      Matmul20000039Kernel::run(mma_rC, stensor20000035_ptr, stensor20000036_ptr, (char*)(buf+0), thread_idx);
      Matmul20000039Kernel::write_back_mma_rC(stensor20000039_ptr, mma_rC, thread_idx);
    }
    __syncthreads();
    {
      // OP type: tb_matmul_op
      Matmul20000041Kernel::run(matmul_20000041_accum, stensor20000039_ptr, stensor20000037_ptr, (char*)(buf+0), thread_idx);
    }
    {
      // OP type: tb_forloop_accum_nored_op
      using Kernel = tb::ForloopAccumKernel<half_t, Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<64>, Int<4096>>>, decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<64>, Int<1>, Int<4096>>>{})), NUM_THREADS>;
      Kernel::run(stensor20000042_ptr, stensor20000039_ptr, thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20000041Kernel::write_back_mma_rC(stensor20000041_ptr, matmul_20000041_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_reduction_2_op
    using InLayout = Layout<Shape<Int<64>, Int<64>, Int<1>>, Stride<Int<1>, Int<64>, Int<4096>>>;
    using OutLayout = Layout<Shape<Int<64>, Int<1>, Int<1>>, Stride<Int<1>, Int<64>, Int<64>>>;
    using Kernel = tb::ReductionKernel<half_t, OutLayout, InLayout, 1, NUM_THREADS, tb::EpilogueStore<half_t>>;
    const float scalars[] = {0.0f};
    Kernel::run(stensor20000043_ptr, stensor20000042_ptr, thread_idx, scalars);
  }
  {
    // OP type: tb_output_op
    STensor20000041OutputAtom::run(dtensor10000009_tile_ptr, stensor20000041_ptr, thread_idx);
  }
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000043OutputAtom::run(dtensor10000010_tile_ptr, stensor20000043_ptr, thread_idx);
  }
}

__global__ void __launch_bounds__(128) custom_kernel_1(half_t* __restrict__ dtensor10000011_ptr, half_t const* __restrict__ dtensor10000009_ptr, half_t const* __restrict__ dtensor10000010_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  half_t *stensor20000057_ptr = (half_t*)(buf + 2208);
  half_t *stensor20000056_ptr = (half_t*)(buf + 2176);
  half_t *stensor20000054_ptr = (half_t*)(buf + 128);
  half_t *stensor20000055_ptr = (half_t*)(buf + 66176);
  half_t *stensor20000053_ptr = (half_t*)(buf + 33408);
  half_t *stensor20000052_ptr = (half_t*)(buf + 32896);
  half_t *stensor20000051_ptr = (half_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10000009 -> stensor 20000051
  const half_t *dtensor10000009_tile_ptr = dtensor10000009_ptr  + blockIdx.x*1*262144 + blockIdx.y*16*1;
  using DTensor10000009TileLayout = Layout<Shape<Int<16>, Int<1024>, Int<1>>, Stride<Int<1>, Int<256>, Int<262144>>>;
  using STensor20000051InputAtom = tb::InputChunkedSyncCopy<half_t, Layout<Shape<Int<16>, Int<1024>, Int<1>>, Stride<Int<1>, Int<16>, Int<16384>>>, DTensor10000009TileLayout, NUM_THREADS>;
  // Copy for G->S: dtensor 10000010 -> stensor 20000052
  const half_t *dtensor10000010_tile_ptr = dtensor10000010_ptr  + blockIdx.x*1*4096 + blockIdx.y*16*1;
  using DTensor10000010TileLayout = Layout<Shape<Int<16>, Int<16>, Int<1>>, Stride<Int<1>, Int<256>, Int<4096>>>;
  using STensor20000052InputAtom = tb::InputChunkedSyncCopy<half_t, Layout<Shape<Int<16>, Int<16>, Int<1>>, Stride<Int<1>, Int<16>, Int<256>>>, DTensor10000010TileLayout, NUM_THREADS>;
  
  STensor20000051InputAtom::run(stensor20000051_ptr, dtensor10000009_tile_ptr, thread_idx);
  STensor20000052InputAtom::run(stensor20000052_ptr, dtensor10000010_tile_ptr, thread_idx);
  
  // S->G copy atoms
  // Copy for S->G: stensor 20000057 -> dtensor 10000011
  half_t *dtensor10000011_tile_ptr = dtensor10000011_ptr  + blockIdx.x*1*16384 + blockIdx.y*16*1;
  using DTensor10000011TileLayout = Layout<Shape<Int<16>, Int<64>, Int<1>>, Stride<Int<1>, Int<256>, Int<16384>>>;
  using STensor20000057OutputAtom = tb::OutputChunkedSyncCopy<half_t, DTensor10000011TileLayout, Layout<Shape<Int<16>, Int<64>, Int<1>>, Stride<Int<1>, Int<16>, Int<1024>>>, NUM_THREADS>;
  
  tb::ClearAccumlatorKernel<half_t, 16384, NUM_THREADS>::run(stensor20000053_ptr, thread_idx);
  tb::ClearAccumlatorKernel<half_t, 256, NUM_THREADS>::run(stensor20000055_ptr, thread_idx);
  
  
  __syncthreads();
  
  // The main loop
  for (int for_idx = 0; for_idx < 1; for_idx++) {
    {
      // OP type: tb_forloop_accum_nored_op
      using Kernel = tb::ForloopAccumKernel<half_t, Layout<Shape<Int<16>, Int<1024>, Int<1>>, Stride<Int<1>, Int<16>, Int<16384>>>, Layout<Shape<Int<16>, Int<1024>, Int<1>>, Stride<Int<1>, Int<16>, Int<16384>>>, NUM_THREADS>;
      Kernel::run(stensor20000053_ptr, stensor20000051_ptr, thread_idx);
    }
    {
      // OP type: tb_forloop_accum_nored_op
      using Kernel = tb::ForloopAccumKernel<half_t, Layout<Shape<Int<16>, Int<16>, Int<1>>, Stride<Int<1>, Int<16>, Int<256>>>, Layout<Shape<Int<16>, Int<16>, Int<1>>, Stride<Int<1>, Int<16>, Int<256>>>, NUM_THREADS>;
      Kernel::run(stensor20000055_ptr, stensor20000052_ptr, thread_idx);
    }
  }
  
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_reduction_2_to_dimx_op
    using InLayout = Layout<Shape<Int<16>, Int<1024>, Int<1>>, Stride<Int<1>, Int<16>, Int<16384>>>;
    using OutLayout = Layout<Shape<Int<16>, Int<64>, Int<1>>, Stride<Int<1>, Int<16>, Int<1024>>>;
    using Kernel = tb::ReductionKernel<half_t, OutLayout, InLayout, 1, NUM_THREADS, tb::EpilogueStore<half_t>>;
    const float scalars[] = {0.0f};
    Kernel::run(stensor20000054_ptr, stensor20000053_ptr, thread_idx, scalars);
  }
  {
    // OP type: tb_reduction_2_op
    using InLayout = Layout<Shape<Int<16>, Int<16>, Int<1>>, Stride<Int<1>, Int<16>, Int<256>>>;
    using OutLayout = Layout<Shape<Int<16>, Int<1>, Int<1>>, Stride<Int<1>, Int<16>, Int<16>>>;
    using Kernel = tb::ReductionKernel<half_t, OutLayout, InLayout, 1, NUM_THREADS, tb::EpilogueStore<half_t>>;
    const float scalars[] = {0.0f};
    Kernel::run(stensor20000056_ptr, stensor20000055_ptr, thread_idx, scalars);
  }
  __syncthreads();
  {
    // OP type: tb_div_op
    using In0Layout = Layout<Shape<Int<16>, Int<64>, Int<1>>, Stride<Int<1>, Int<16>, Int<1024>>>;
    using In1Layout = Layout<Shape<Int<16>, Int<1>, Int<1>>, Stride<Int<1>, Int<16>, Int<16>>>;
    using OutLayout = Layout<Shape<Int<16>, Int<64>, Int<1>>, Stride<Int<1>, Int<16>, Int<1024>>>;
    using Kernel = tb::ElementBinaryKernel<half_t, tb::ElementBinaryOpType::DIV, OutLayout, In0Layout, In1Layout, NUM_THREADS, tb::EpilogueStore<half_t>>;
    const float scalars[] = {0.0f};
    Kernel::run(stensor20000057_ptr, stensor20000054_ptr, stensor20000056_ptr, thread_idx, scalars);
  }
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20000057OutputAtom::run(dtensor10000011_tile_ptr, stensor20000057_ptr, thread_idx);
  }
}


static void _init() {
}


static void _execute_mugraph(std::vector<void const *> input_tensors, std::vector<void*> output_tensors, void* buf, cudaStream_t stream, void * profiler_buffer){
  {
    // OP type: kn_input_op
  }
  {
    // OP type: kn_input_op
  }
  {
    // OP type: kn_input_op
  }
  {
    // OP type: kn_customized_op
    half_t *dtensor10000009 = (half_t*)((char*)buf + 0);
    half_t *dtensor10000010 = (half_t*)((char*)buf + 1048576);
    half_t *dtensor10000006 = (half_t*)input_tensors.at(0);
    half_t *dtensor10000007 = (half_t*)input_tensors.at(1);
    half_t *dtensor10000008 = (half_t*)input_tensors.at(2);
    dim3 grid_dim(2, 16, 4);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 57472;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_0, cudaFuncAttributeMaxDynamicSharedMemorySize, 57472);
    custom_kernel_0<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000009, dtensor10000010, dtensor10000006, dtensor10000007, dtensor10000008);
  }
  {
    // OP type: kn_customized_op
    half_t *dtensor10000011 = (half_t*)output_tensors.at(0);
    half_t *dtensor10000009 = (half_t*)((char*)buf + 0);
    half_t *dtensor10000010 = (half_t*)((char*)buf + 1048576);
    dim3 grid_dim(2, 16, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 66688;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_1, cudaFuncAttributeMaxDynamicSharedMemorySize, 66688);
    custom_kernel_1<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10000011, dtensor10000009, dtensor10000010);
  }
  {
    // OP type: kn_output_op
  }
}

