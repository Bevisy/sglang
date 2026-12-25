import pytest
import torch

from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    can_pair_state_commit,
    fused_mamba_state_scatter_with_mask as scatter,
)
from sglang.srt.environ import envs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("dtype,width", [(torch.bfloat16, 524288), (torch.int32, 17)])
def test_commit(explicit, dtype, width):
    device = "cuda"
    src = torch.randint(-64, 64, (30, 2, 3, width + 1), dtype=dtype, device=device)
    src = src[..., :width]
    dst = torch.zeros((30, 4, width + 3), device=device, dtype=dtype)
    expected = dst.clone()
    idx, step, slot, other, row = [
        torch.ones(1, dtype=t, device=device)
        for t in [torch.int64, torch.int32, torch.int32, torch.int64, torch.int32]
    ]
    rows = row if explicit else None

    def paired():
        scatter(dst[..., :width], src, idx, step, rows, track=(slot, other))

    with envs.SGLANG_GB10_STATE_COMMIT.override(True):
        assert not can_pair_state_commit(dst, idx.repeat(2), step, slot, other, rows)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            paired()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            paired()
        for case in [
            (1, 2, 2, -1, 0), (0, 1, 3, 1, 1), (2, 1, 3, 0, 0),
            (1, -1, 2, 1, 0), (1, 3, 2, 2, 0), (-1, 0, 1, 0, 0),
            (1, 1, 1, 2, 0), (1, 1, 4, 2, 0), (1, 2, 2, 3, 0),
            (1, 0, 2, 0, -1), (1, 0, 2, 0, 2),
        ]:
            for tensor, value in zip((idx, step, slot, other, row), case):
                tensor.fill_(value)
            expected.fill_(77)
            scatter(expected[..., :width], src, idx, step, rows)
            scatter(expected[..., :width], src, slot, other, rows)
            for run in (paired, graph.replay):
                dst.fill_(77)
                run()
                assert torch.equal(dst, expected), case
