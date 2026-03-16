import mirage as mi
import numpy as np
import functools
import torch
from time import time
import torch.utils.benchmark as benchmark
from triton import runtime
import statistics
import torch.nn.functional as F
from triton.testing import do_bench

torch.manual_seed(42)

def profile_ms(op, repeats=10):
    clear_cache = functools.partial(
        runtime.driver.active.clear_cache,  # type: ignore[attr-defined]
        runtime.driver.active.get_empty_cache_for_benchmark(),  # type: ignore[attr-defined]
    )
    clear_cache()

    # warmup
    op()
    torch.cuda.synchronize()

    start = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]

    for i in range(repeats):
        clear_cache()
        start[i].record()
        op()
        end[i].record()

    torch.cuda.synchronize()
    return statistics.median([s.elapsed_time(e) for s, e in zip(start, end)])

def baseline_torch(x: torch.Tensor, weight: torch.Tensor, f: torch.Tensor, eps=1e-5):
    rms = F.rms_norm(x, weight=weight, normalized_shape=(x.shape[-1],), eps=eps)
    return rms.to(f.dtype) @ f

def get_errors(x: torch.Tensor, ref: torch.Tensor, rel_error=True):

    abs_err = (x - ref).abs()
    max_abs = abs_err.max().item()

    # avoid div-by-zero
    rel_err = abs_err / (ref.abs() + 1e-12)
    max_rel, max_rel_idx = rel_err.view(-1).max(0)
    ref_max_rel = ref.view(-1)[max_rel_idx]
    x_max_rel = x.view(-1)[max_rel_idx]

    abs_err = f"abs={max_abs}"
    rel_err = f"rel={max_rel}({x_max_rel} - {ref_max_rel} at idx {max_rel_idx})"
    return abs_err + (', ' + rel_err if rel_error else "")

def get_cuda(self, async_=False, **kwargs):
    input_tensors = kwargs.get("inputs", [])
    input_strides = []
    # Check that the input_strides match uGraph's specification
    dtensors = self.cygraph.get_input_dtensors()
    assert len(dtensors) == len(
        input_tensors
    ), "Given number of inputs do not match the uGraph's inputs"
    for i in range(len(dtensors)):
        dims, strides = self.cygraph.get_input_dtensor_shape_and_stride(dtensors[i])
        assert (
            dims == input_tensors[i].shape
        ), "Expected input dims {}, got input dims {}".format(
            dims, input_tensors[i].shape
        )
        assert (
            strides == input_tensors[i].stride()
        ), "Expected input strides {}, got input strides {}".format(
            strides, input_tensors[i].stride()
        )
        input_strides.append(strides)
    target_cc = kwargs.get(
        "target_cc",
        torch.cuda.get_device_properties(0).major * 10
        + torch.cuda.get_device_properties(0).minor,
    )
    num_warp_groups = kwargs.get("num_warp_groups", 2)
    pipeline_stages = kwargs.get("pipeline_stages", 2)
    # TODO, add profling for Ampere later to show gpu wave
    profiling = kwargs.get("profiling", False)
    enable_online_softmax = kwargs.get("enable_online_softmax", False)

    result = mi.generate_cuda_program(
        self.cygraph,
        target_cc=target_cc,
        input_strides=input_strides,
        num_warp_groups=num_warp_groups,
        pipeline_stages=pipeline_stages,
        profiling=profiling,
        enable_online_softmax=enable_online_softmax,
    )
    return result["code"]

if __name__ == "__main__":
    mi.set_gpu_device_id(0)
    mirage_dtype = mi.bfloat16
    torch_dtype = mi.convert_dtype_to_torch_type(mirage_dtype)
    graph = mi.new_kernel_graph()
    X = graph.new_input(dims=(16, 1024), dtype=mirage_dtype)
    # G = graph.new_input(dims=(1, 1024), dtype=mirage_dtype)
    W = graph.new_input(dims=(1024, 4096), dtype=mirage_dtype)
    D = graph.rms_norm(X, normalized_shape=(1024,))
    # D = graph.mul(D, G)
    O = graph.matmul(D, W)
    graph.mark_output(O)
    print('superoptimizing')
    optimized_graph = graph.superoptimize(config="mlp")


    x = torch.randn(16, 1024, dtype=torch.float32, device='cuda')
    f = torch.randn(1024, 4096, dtype=torch_dtype, device='cuda')
    input_tensors = [
        x.to(torch.bfloat16),
        f.to(torch.bfloat16),
        # torch.randn(1, 1024, dtype=torch_dtype, device='cuda'),
        
    ]

    with open('mirage.cu', 'w') as cu_file:
        cu_file.write(get_cuda(optimized_graph, inputs=input_tensors))

    outputs = optimized_graph(inputs=input_tensors)
    # mi.generate_cuda_program(optimized_graph.cygraph, target_cc=89)
    output = outputs[0]
    ref = baseline_torch(input_tensors[0], None, input_tensors[1])
    ref32 = baseline_torch(x, None, f)
    print('\n')
    print('Mirage vs torch_bf16', get_errors(output, ref))
    print('Mirage vs torch_fp32', get_errors(output, ref32))
    print(output)
    print(ref)

    # their benchmarking isn't too good, we can use triton do_bench for standard benchmarking
    # for _ in range(16):
    #     optimized_graph(inputs=input_tensors)
    

    

    # torch.cuda.synchronize()
    # starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # starter.record()
    # for _ in range(1000):
    #     optimized_graph(inputs=input_tensors)
    # ender.record()
    # torch.cuda.synchronize()
    # curr_time = starter.elapsed_time(ender)
    # mean_syn = curr_time / 1000

    # print("Best muGraph run time (ms): ", mean_syn)

    mirage_ms = do_bench(lambda: optimized_graph(inputs=input_tensors))
    torch_ms = do_bench(lambda: baseline_torch(input_tensors[0], None, input_tensors[1]))
    print(f'{mirage_ms=}, {torch_ms=}')
