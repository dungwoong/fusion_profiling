import mirage as mi
import numpy as np
import torch
from triton.testing import do_bench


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

@torch.compile
def torch_ref(x, w, a, b):
    return (x @ w) + (x @ a @ b)


if __name__ == "__main__":
    graph = mi.new_kernel_graph()
    X = graph.new_input(dims=(1, 4096), dtype=mi.float16)
    W = graph.new_input(dims=(4096, 4096), dtype=mi.float16)
    A = graph.new_input(dims=(4096, 16), dtype=mi.float16)
    B = graph.new_input(dims=(16, 4096), dtype=mi.float16)
    D = graph.matmul(X, A)
    E = graph.matmul(D, B)
    C = graph.matmul(X, W)
    O = graph.add(C, E)
    graph.mark_output(O)
    optimized_graph = graph.superoptimize(config="lora")

    input_tensors = [
        torch.randn(1, 4096, dtype=torch.float16, device='cuda:0'),
        torch.randn(4096, 4096, dtype=torch.float16, device='cuda:0'),
        torch.randn(4096, 16, dtype=torch.float16, device='cuda:0'),
        torch.randn(16, 4096, dtype=torch.float16, device='cuda:0')
    ]

    with open('lora.cu', 'w') as lora_cu:
        lora_cu.write(get_cuda(optimized_graph, input_tensors))

    mirage_ms = do_bench(lambda: optimized_graph(input_tensors=input_tensors))
    torch_ms = do_bench(lambda: torch_ref(*input_tensors))


