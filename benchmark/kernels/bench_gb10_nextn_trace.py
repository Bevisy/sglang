"""Summarize GB10 Qwen4 NEXTN greedy profiler traces, in microseconds.

Run python bench_gb10_nextn_trace.py trace.json.gz > steps.jsonl
Only complete intervals between consecutive verifier launches are counted.
The target forward includes verification of the proposed chain. Its low-M
MoE and projection spans are subsets, never add them to the forward time.
"""

import argparse
import gzip
import json


def union_us(events):
    """Union of kernel intervals across streams, including PDL overlap."""
    total = end = 0
    for start, stop in sorted(events):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def analyze(events):
    kernels = sorted(
        (e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"]
    )
    bounds = [
        i
        for i, e in enumerate(kernels)
        if "VerifyTreeGreedy" in e["name"] or "_chain_accept_kernel" in e["name"]
    ]
    if len(bounds) < 2:
        raise ValueError("Need at least two greedy verification launches")
    for a, b in zip(bounds, bounds[1:]):
        step = kernels[a:b]
        end = kernels[b]["ts"]

        def select(pattern, group):
            return [e for e in group if pattern in e["name"]]

        def one(pattern):
            matches = select(pattern, step)
            if len(matches) != 1:
                raise ValueError(f"Expected one {pattern}, got {len(matches)}")
            return matches[0]["ts"]

        start = step[0]["ts"]
        extend = one("_prepare_draft_extend_lengths_kernel")
        draft = one("assign_draft_cache_locs_contiguous")
        tree = one("_build_chain_tree_kernel")
        target = [e for e in step if e["ts"] > tree]
        linear = select("::marlin::Marlin", target)
        if len(linear) != 82:
            raise ValueError(
                f"Expected 81 target projections and head, got {len(linear)}"
            )
        head = linear[-1]["ts"]
        finish = select("softcap_inplace_logits", target)
        if len(finish) != 1:
            raise ValueError("Missing unique target softcap")
        cap = finish[0]["ts"]
        if not start < extend < draft < tree < head < cap < end:
            raise ValueError("Unexpected kernel order")

        gates = select("nvfp4_moe_lowm::gate_up", target)
        sums = select("nvfp4_moe_lowm::sum_kernel", target)
        if len(gates) != 40 or len(sums) != 40:
            raise ValueError("Expected exactly 40 target MoE layers")
        spans = [(g["ts"], s["ts"] + s["dur"]) for g, s in zip(gates, sums)]
        if not all(x < y <= head for x, y in spans):
            raise ValueError("Invalid MoE boundaries")
        active = union_us((e["ts"], min(end, e["ts"] + e["dur"])) for e in step)
        yield dict(
            step=end - start,
            accept_commit=extend - start,
            draft_extend=draft - extend,
            draft_decode=tree - draft,
            target_body=head - tree,
            target_head=cap - head,
            select=end - cap,
            body_moe=union_us(spans),
            body_linear=union_us((e["ts"], e["ts"] + e["dur"]) for e in linear[:-1]),
            body_hc=union_us(
                (e["ts"], e["ts"] + e["dur"]) for e in target if "::hc_" in e["name"]
            ),
            draft_moe_calls=len(select("nvfp4_moe_lowm::gate_up", step)) - len(gates),
            no_kernel=end - start - active,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    args = parser.parse_args()
    with gzip.open(args.trace, "rt") as f:
        for row in analyze(json.load(f)["traceEvents"]):
            print(json.dumps(row))
