"""GB10 Qwen4 NEXTN single-client workload comparison.

Run only on an isolated benchmark host. Flushes the SGLang cache before
each request. Takes the local Docker container name as its only argument.
Requires the test container's /tmp/gb10-header and port 30000 on loopback.
The forced 512-token windows measure throughput, not completion quality.
"""

import hashlib
import json
import random
import subprocess
import sys
import time
import urllib.request

tasks = {
    "summary": "Summarize anomalies and explain a triage procedure for these logs.",
    "python": "Write a working Python log parser for these logs, with unit tests.",
    "json": "Convert each input row, in order, to a JSON object with three fields: id, task and ms. Use JSON Lines.",
}


def main(svc):
    for seed in (901, 902, 903):
        r = random.Random(seed)
        logs = "\n".join(
            f"{i} task {r.randrange(512)} elapsed {r.randrange(80)} ms"
            for i in range(110)
        )
        for kind, request in tasks.items():
            assert "Cache flushed" in subprocess.check_output(
                [
                    "docker",
                    "exec",
                    svc,
                    "curl",
                    "-fsS",
                    "-H",
                    "@/tmp/gb10-header",
                    "-X",
                    "POST",
                    "localhost:30000/flush_cache",
                ],
                text=True,
            )
            text = request + "\n" + logs
            data = dict(
                model="Qwen4-35B-A3B",
                messages=[dict(role="user", content=text)],
                chat_template_kwargs=dict(enable_thinking=False),
                temperature=0,
                max_tokens=512,
                ignore_eos=True,
                return_spec_tokens_details=True,
            )
            t = time.monotonic()
            req = urllib.request.Request(
                "http://localhost:30000/v1/chat/completions",
                json.dumps(data).encode(),
                {"Content-Type": "application/json"},
            )
            d = json.load(urllib.request.urlopen(req, timeout=240))
            dt = time.monotonic() - t
            body = d["choices"][0]["message"]["content"] or ""
            blocks = [body[i : i + 64] for i in range(len(body) - 63)]
            m = d.get("sglext", {}).get("spec_tokens_details") or {}
            if isinstance(m, list):
                m = m[0]
            assert d["usage"]["completion_tokens"] == 512
            print(
                json.dumps(
                    dict(
                        kind=kind,
                        seed=seed,
                        sha=hashlib.sha256(text.encode()).hexdigest(),
                        usage=d["usage"],
                        seconds=dt,
                        out=512 / dt,
                        unique64=len(set(blocks)) / max(1, len(blocks)),
                        **m,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
