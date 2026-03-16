import mirage as mi
import torch
from triton.testing import do_bench

mi.set_gpu_device_id(0)
MIRAGE_DTYPE = mi.bfloat16
TORCH_DTYPE = torch.bfloat16

def get_graph(m, n, k):
    graph = mi.new_kernel_graph()
    A = graph.new_input(dims=(m, k), dtype=MIRAGE_DTYPE)
    B = graph.new_input(dims=(k, n), dtype=MIRAGE_DTYPE)
    C = graph.matmul(A, B)
    graph.mark_output(C)
    print('superoptimizing')
    optimized_graph = graph.superoptimize()
    return optimized_graph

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

def get_diffs(a, b, eps=1e-8):
    """
    Calculates the maximum absolute and relative differences between two tensors.
    """
    # Ensure tensors are on the same device and have the same shape
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")

    # 1. Absolute Difference: |a - b|
    abs_diff = torch.abs(a - b)
    max_abs = torch.max(abs_diff).item()

    # 2. Relative Difference: |a - b| / (max(|a|, |b|) + eps)
    # Using the max of the absolute values of a and b as the denominator 
    # provides a more robust scaling factor.
    denominator = torch.max(torch.abs(a), torch.abs(b))
    rel_diff = abs_diff / (denominator + eps)
    max_rel = torch.max(rel_diff).item()

    return max_abs, max_rel

if __name__ == '__main__':
    flops = 2*4096*4096*4096
    m, n, k = 4096, 4096, 4096
    a = torch.randn((m, k), dtype=TORCH_DTYPE).to('cuda')
    b = torch.randn((n, k), dtype=TORCH_DTYPE).to('cuda')
    c = torch.empty((m, n), dtype=TORCH_DTYPE).to('cuda')
    graph = get_graph(m, n, k)
    outputs = graph(inputs=[a, b.t()])
    ref = a @ b.t()

    with open('matmul.cu', 'w') as cuda_file:
        # the code should just be a call to cublas gemm unfortunately
        cuda_file.write(get_cuda(graph, inputs=[a, b]))

    mirage_ms = do_bench(lambda: graph(inputs=[a, b]))
    torch_ms = do_bench(lambda: a @ b)
    speedup = torch_ms / mirage_ms


    # it's not even outputting the same things... I think it might be treating the layout of
    # one of the tensors as the opposite or something
    max_abs_diff, max_rel_diff = get_diffs(outputs[0], ref)
    # print(outputs[0])
    # print(ref)
    print(f'{max_abs_diff=}, {max_rel_diff=}')
    print(f'allclose: {torch.allclose(ref, outputs[0], rtol=1e-3, atol=1e-3)}')
    print(f'{torch_ms=} {mirage_ms=} {speedup=}')
    # print(outputs[0])