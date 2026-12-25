"""Offline checks for GB10 phase boundaries. No GPU or model required."""

import unittest

from bench_gb10_nextn_trace import analyze, union_us


def kernels(names):
    return [dict(cat="kernel", name=n, ts=2 * i, dur=1) for i, n in enumerate(names)]


class TestTimeline(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(union_us([(3, 6), (1, 5), (2, 4), (7, 8)]), 6)
        self.assertEqual(union_us([]), 0)

    def test_boundaries(self):
        verify = "VerifyTreeGreedy"
        moe = ["nvfp4_moe_lowm::gate_up", "nvfp4_moe_lowm::sum_kernel"]
        for depth in (2, 4):
            names = (
                [
                    verify,
                    "_prepare_draft_extend_lengths_kernel",
                    "assign_draft_cache_locs_contiguous",
                ]
                + moe * depth
                + ["_build_chain_tree_kernel"]
                + moe * 40
                + ["::marlin::Marlin"] * 82
                + ["softcap_inplace_logits", verify]
            )
            (step,) = analyze(kernels(names))
            self.assertEqual(step["draft_moe_calls"], depth)
            self.assertEqual(step["body_moe"], 120)
            phases = (
                "accept_commit",
                "draft_extend",
                "draft_decode",
                "target_body",
                "target_head",
                "select",
            )
            self.assertEqual(step["step"], sum(step[k] for k in phases))
            for missing in (-1, 1, -3, -86):
                bad = names.copy()
                bad.pop(missing)
                with self.assertRaises(ValueError):
                    list(analyze(kernels(bad)))


if __name__ == "__main__":
    unittest.main()
