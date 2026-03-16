#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;

__global__ void __launch_bounds__(128) custom_kernel_22(bfloat16_t* __restrict__ dtensor10149711_ptr, bfloat16_t const* __restrict__ dtensor10149709_ptr, bfloat16_t const* __restrict__ dtensor10149710_ptr) {
  int thread_idx = threadIdx.x;
  static constexpr int NUM_THREADS = 128;
  // STensors
  extern __shared__ char buf[];
  bfloat16_t *stensor20414165_ptr = (bfloat16_t*)(buf + 128);
  bfloat16_t *stensor20414162_ptr = (bfloat16_t*)(buf + 10368);
  bfloat16_t *stensor20414164_ptr = (bfloat16_t*)(buf + 8320);
  bfloat16_t *stensor30414157_ptr = (bfloat16_t*)(buf + 57472);
  bfloat16_t *stensor20414157_ptr = (bfloat16_t*)(buf + 24704);
  bfloat16_t *stensor30414156_ptr = (bfloat16_t*)(buf + 16512);
  bfloat16_t *stensor20414156_ptr = (bfloat16_t*)(buf + 8320);
  bfloat16_t *stensor20414160_ptr = (bfloat16_t*)(buf + 128);
  *((uint128_t*)buf) = 0ul;
  
  // G->S copy atoms
  // Copy for G->S: dtensor 10149709 -> stensor 20414156
  const bfloat16_t *dtensor10149709_tile_ptr = dtensor10149709_ptr ;
  using DTensor10149709TileLayout = Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<1024>>>;
  using STensor20414156InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>{})), DTensor10149709TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20414156_async_copy_buf = stensor30414156_ptr;
  // Copy for G->S: dtensor 10149710 -> stensor 20414157
  const bfloat16_t *dtensor10149710_tile_ptr = dtensor10149710_ptr  + blockIdx.x*64*1;
  using DTensor10149710TileLayout = Layout<Shape<Int<64>, Int<256>>, Stride<Int<1>, Int<4096>>>;
  using STensor20414157InputAtom = tb::InputChunkedAsyncCopy<bfloat16_t, decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<256>>, Stride<Int<1>, Int<64>>>{})), DTensor10149710TileLayout, NUM_THREADS>;
  bfloat16_t *stensor20414157_async_copy_buf = stensor30414157_ptr;
  
  
  // S->G copy atoms
  // Copy for S->G: stensor 20414165 -> dtensor 10149711
  bfloat16_t *dtensor10149711_tile_ptr = dtensor10149711_ptr  + blockIdx.x*64*1;
  using DTensor10149711TileLayout = Layout<Shape<Int<64>, Int<16>>, Stride<Int<1>, Int<4096>>>;
  using STensor20414165OutputAtom = tb::OutputChunkedSyncCopy<bfloat16_t, DTensor10149711TileLayout, decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<16>>, Stride<Int<1>, Int<64>>>{})), NUM_THREADS>;
  
  tb::ClearAccumlatorKernel<bfloat16_t, 4096, NUM_THREADS>::run(stensor20414160_ptr, thread_idx);
  
  
  using Matmul20414164LayoutA = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>{}));
  using Matmul20414164LayoutB = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<256>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20414164LayoutC = decltype(composition(Swizzle<1, 3, 3>{}, Layout<Shape<Int<64>, Int<16>>, Stride<Int<16>, Int<1>>>{}));
  using Matmul20414164LayoutAAligned = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<256>, Int<16>>, Stride<Int<1>, Int<256>>>{}));
  using Matmul20414164LayoutBAligned = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<64>, Int<256>>, Stride<Int<1>, Int<64>>>{}));
  using Matmul20414164Kernel = tb::Matmul<bfloat16_t, SM80_16x8x16_F32BF16BF16F32_TN, Layout<Shape<Int<1>, Int<4>, _1>>, true, false, Matmul20414164LayoutA, Matmul20414164LayoutB, Matmul20414164LayoutC, Matmul20414164LayoutAAligned, Matmul20414164LayoutBAligned,NUM_THREADS, 0, false>;
  auto matmul_20414164_accum = Matmul20414164Kernel::get_mma_rC(thread_idx);
  
  __syncthreads();
  
  {
    STensor20414157InputAtom::run(stensor20414157_async_copy_buf, dtensor10149710_tile_ptr, thread_idx);
    STensor20414156InputAtom::run(stensor20414156_async_copy_buf, dtensor10149709_tile_ptr, thread_idx);
    cute::cp_async_fence();
  }
  
  // The main loop
  for (int for_idx = 0; for_idx < 4; for_idx++) {
    {
      // Issue async copies for the next round
      if (for_idx+1 != 4) {
        STensor20414157InputAtom::run(stensor20414157_ptr, dtensor10149710_tile_ptr + 1048576*(for_idx+1), thread_idx);
        STensor20414156InputAtom::run(stensor20414156_ptr, dtensor10149709_tile_ptr + 256*(for_idx+1), thread_idx);
      }
      cute::cp_async_fence();
      // Wait for the async copies in the last round to finish
      cute::cp_async_wait<1>();
      // Switch buffers
      SWAP(stensor20414157_ptr, stensor20414157_async_copy_buf);
      SWAP(stensor20414156_ptr, stensor20414156_async_copy_buf);
    }
    __syncthreads();
    {
      // OP type: tb_square_op
      using InLayout = decltype(composition(Swizzle<3, 3, 5>{}, Layout<Shape<Int<16>, Int<256>>, Stride<Int<256>, Int<1>>>{}));
      using OutLayout = Layout<Shape<Int<16>, Int<256>>, Stride<Int<1>, Int<16>>>;
      using Kernel = tb::ElementUnaryKernel<bfloat16_t, tb::ElementUnaryOpType::SQUARE, OutLayout, InLayout, NUM_THREADS, tb::EpilogueMulScalar<bfloat16_t, tb::EpilogueStoreAccum<bfloat16_t>>>;
      const float scalars[] = {0.000977f, 0.0f};
      Kernel::run(stensor20414160_ptr, stensor20414156_ptr, thread_idx, 0.000000, scalars);
    }
    {
      // OP type: tb_matmul_op
      Matmul20414164Kernel::run(matmul_20414164_accum, stensor20414156_ptr, stensor20414157_ptr, (char*)(buf+0), thread_idx);
    }
  }
  
  // Write back in-register accumulators
  __syncthreads();
  Matmul20414164Kernel::write_back_mma_rC(stensor20414164_ptr, matmul_20414164_accum, thread_idx);
  // The epilogue (kernels outside the loop)
  __syncthreads();
  {
    // OP type: tb_reduction_1_op
    using InLayout = Layout<Shape<Int<16>, Int<256>>, Stride<Int<1>, Int<16>>>;
    using OutLayout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>;
    using Kernel = tb::ReductionKernel<bfloat16_t, OutLayout, InLayout, 1, NUM_THREADS, tb::EpilogueSqrt<bfloat16_t, tb::EpilogueStore<bfloat16_t>>>;
    const float scalars[] = {0.000000f, 0.0f};
    Kernel::run(stensor20414162_ptr, stensor20414160_ptr, thread_idx, scalars);
  }
  __syncthreads();
  {
    // OP type: tb_div_op
    using In0Layout = decltype(composition(Swizzle<1, 3, 3>{}, Layout<Shape<Int<16>, Int<64>>, Stride<Int<1>, Int<16>>>{}));
    using In1Layout = Layout<Shape<Int<16>, Int<1>>, Stride<Int<1>, Int<16>>>;
    using OutLayout = decltype(composition(Swizzle<3, 3, 3>{}, Layout<Shape<Int<16>, Int<64>>, Stride<Int<64>, Int<1>>>{}));
    using Kernel = tb::ElementBinaryKernel<bfloat16_t, tb::ElementBinaryOpType::DIV, OutLayout, In0Layout, In1Layout, NUM_THREADS, tb::EpilogueStore<bfloat16_t>>;
    const float scalars[] = {0.0f};
    Kernel::run(stensor20414165_ptr, stensor20414164_ptr, stensor20414162_ptr, thread_idx, scalars);
  }
  __syncthreads();
  {
    // OP type: tb_output_op
    STensor20414165OutputAtom::run(dtensor10149711_tile_ptr, stensor20414165_ptr, thread_idx);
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
    // OP type: kn_customized_op
    bfloat16_t *dtensor10149711 = (bfloat16_t*)output_tensors.at(0);
    bfloat16_t *dtensor10149709 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10149710 = (bfloat16_t*)input_tensors.at(1);
    dim3 grid_dim(64, 1, 1);
    dim3 block_dim(128, 1, 1);
    size_t smem_size = 90240;
    
    // define tmas
    cudaFuncSetAttribute(custom_kernel_22, cudaFuncAttributeMaxDynamicSharedMemorySize, 90240);
    custom_kernel_22<<<grid_dim, block_dim, smem_size, stream>>>( dtensor10149711, dtensor10149709, dtensor10149710);
  }
  {
    // OP type: kn_output_op
  }
}

