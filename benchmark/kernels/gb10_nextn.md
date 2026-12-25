# GB10 Qwen4 single-request NEXTN comparison

Use the same static Qwen4-35B-A3B NVFP4 target, quantized draft experts,
65,536-row draft vocabulary, Marlin backend and maximum batch size 4.
Keep all other launch arguments unchanged. Replace the existing speculative
options as a group. Use two steps for mixed traffic. Four steps are an
opt-in experiment for traffic that accepts nearly every draft.

| Workload | Arguments |
| --- | --- |
| Mixed | `--speculative-algorithm NEXTN --speculative-eagle-topk 1 --speculative-num-steps 2 --speculative-num-draft-tokens 3` |
| High acceptance | `--speculative-algorithm NEXTN --speculative-eagle-topk 1 --speculative-num-steps 4 --speculative-num-draft-tokens 5` |

Run the following on an isolated host once per configuration. The chat
client flushes the cache between requests. Its forced output length measures
throughput only. Collect a separate SGLang GPU profile of a greedy request
covering at least two verification steps.

```sh
python bench_gb10_nextn_chat.py "$CONTAINER" > "$RUN.chat.jsonl"
python bench_gb10_nextn_trace.py "$TRACE" > "$RUN.phases.jsonl"
python test_gb10_nextn_trace.py
```

Compare total output tokens divided by total elapsed time on identical
prompt hashes. At fixed first-token cost, longer proposals pay off only if
the ratio of delivered tokens per step exceeds the ratio of step times.
Measure prompt latency, completion quality and natural stopping separately.
The trace parser is specific to this model and low-M kernel layout. A
count or boundary error requires checking the trace against the model.
