#define NUM_GPUS 1
#define USE_NVSHMEM false
#include "runtime.h"
using namespace cute;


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
    // OP type: kn_matmul_op
    bfloat16_t *dtensor10000046 = (bfloat16_t*)input_tensors.at(1);
    bfloat16_t *dtensor10000045 = (bfloat16_t*)input_tensors.at(0);
    bfloat16_t *dtensor10000047 = (bfloat16_t*)output_tensors.at(0);
    kn::gemm<CUBLAS_COMPUTE_32F>(dtensor10000047,dtensor10000046,dtensor10000045, 4096,4096,4096, 4096,1, 4096,1, 4096,1, 1, 0,0,0);
  }
  {
    // OP type: kn_output_op
  }
}

