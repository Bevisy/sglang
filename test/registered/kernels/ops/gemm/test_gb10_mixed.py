# SPDX-License-Identifier: Apache-2.0
"""GB10 static Qwen4 target projection checks."""
import pytest
import torch

from sglang.srt.speculative.draft_lm_head_nvfp4 import (
    Nvfp4DraftLmHeadMethod,
    gb10_fp8_shapes,
    pack_gb10_fp8,
)


def test_groups():
    assert not gb10_fp8_shapes("")
    assert gb10_fp8_shapes("gdn,head") == {(12352, 2048), (248320, 2048)}
    with pytest.raises(ValueError):
        gb10_fp8_shapes("bad")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1),
    reason="requires GB10",
)
@pytest.mark.parametrize("group", ["qkv", "gdn", "out", "square", "head"])
@torch.inference_mode()
def test_marlin_fp8(group):
    ((n, k),) = gb10_fp8_shapes(group)
    gen = torch.Generator(device="cuda").manual_seed(604)
    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16, generator=gen)
    w.mul_(0.02)
    w[0].zero_()
    packed = pack_gb10_fp8(w)
    for m in (1, 3, 16, 128):
        x = torch.randn(m, k, device="cuda", dtype=w.dtype, generator=gen)
        y = Nvfp4DraftLmHeadMethod().apply(packed, x)
        # Check rows on both sides of the packing chunk boundary.
        idx = torch.tensor([0, 1, n // 2, n - 1, min(4096, n - 1)], device=w.device)
        rows = w[idx].float()
        s = (rows.abs().amax(1, keepdim=True) / 448).bfloat16().float()
        s = torch.where(s > 0, s, 1.0)
        ref = (rows / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
        torch.testing.assert_close(y[:, idx].float(), x.float() @ ref.T, atol=0.025, rtol=0.02)
        assert torch.isfinite(y).all() and not y[:, 0].any()


@pytest.mark.parametrize("zero", [False, True])
def test_fp4_mse(zero):
    from sglang.srt.speculative.draft_lm_head_nvfp4 import quantize_nvfp4

    w = torch.randn(31, 256, generator=torch.Generator().manual_seed(908)).bfloat16()
    w[0].zero_()
    if zero:
        w.zero_()

    def block_error(mse):
        data, scales, global_scale = quantize_nvfp4(w, chunk_rows=7, mse=mse)
        codes = torch.stack((data & 15, data >> 4), -1).reshape(31, -1, 16)
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
        weights = levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
        weights *= (scales.float() * global_scale).unsqueeze(-1)
        return (weights - w.float().view_as(weights)).square().sum(-1)

    old, new = block_error(False), block_error(True)
    assert (new <= old).all()
    if not zero:
        assert new.mean() < old.mean()
