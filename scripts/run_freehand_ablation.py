"""Run a paired, deterministic policy-screen shard on a local pinned model server."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from gaia_small_agent.agent.harness import HARNESS_MODES
from gaia_small_agent.agent.loop import AgentRuntime
from gaia_small_agent.model.openai_compat import OpenAICompatModel
from gaia_small_agent.tools import default_tools
from gaia_small_agent.training.oracle_policy_v3 import generate_oracle_policy_v3_dataset
from gaia_small_agent.training.policy_eval import evaluate_policy_tasks


def summarize(records: list[dict]) -> dict:
    by_mode = {mode: {} for mode in HARNESS_MODES}
    for row in records:
        bucket = by_mode[row["harness"]]
        if row["task_id"] in bucket:
            raise ValueError("duplicate task/mode")
        bucket[row["task_id"]] = row
    ids = set(by_mode["baseline"])
    if not ids or any(set(bucket) != ids for bucket in by_mode.values()):
        raise ValueError("incomplete paired cohort")
    baseline = by_mode["baseline"]
    result = {}
    for mode, bucket in by_mode.items():
        rows = list(bucket.values())
        result[mode] = {
            "total": len(rows),
            **{key: sum(row[key] for row in rows) for key in (
                "correct", "completed", "tool_calls", "tool_errors", "duplicate_calls_blocked",
                "required_tools_satisfied", "elapsed_seconds", "context_compactions", "removed_context_messages",
            )},
            "rescues": sum(not baseline[k]["correct"] and bucket[k]["correct"] for k in ids),
            "regressions": sum(baseline[k]["correct"] and not bucket[k]["correct"] for k in ids),
        }
    def contrast(before, after):
        return {
            "rescues": sum(not by_mode[before][k]["correct"] and by_mode[after][k]["correct"] for k in ids),
            "regressions": sum(by_mode[before][k]["correct"] and not by_mode[after][k]["correct"] for k in ids),
        }
    return {"arms": result, "contrasts": {
        "prompt_with_native_tools": contrast("baseline", "minimal"),
        "gateway_with_original_prompt": contrast("baseline", "gateway"),
        "prompt_with_gateway": contrast("gateway", "minimal-gateway"),
        "gateway_with_minimal_prompt": contrast("minimal", "minimal-gateway"),
        "memory_with_minimal_gateway": contrast("minimal-gateway", "minimal-gateway-memory"),
    }}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3.5-9b")
    parser.add_argument("--weights-sha", required=True)
    parser.add_argument("--adapter-sha", default=None)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("shard out of range")
    args.output.mkdir(parents=True, exist_ok=True)
    test = generate_oracle_policy_v3_dataset(args.output / "cohort")["test"]
    rows = [json.loads(line) for line in test.read_text().splitlines()]
    # One predeclared task per capability, independent of model outputs.
    first = {}
    for row in rows:
        first.setdefault(row["capability"], row)
    cohort = list(first.values())
    cohort_hash = hashlib.sha256("\n".join(r["task_id"] for r in cohort).encode()).hexdigest()
    records = []
    for idx, row in enumerate(cohort):
        if idx % args.shards != args.shard:
            continue
        task = args.output / "cohort" / "single.jsonl"
        task.write_text(json.dumps(row) + "\n")
        # Rotate treatment order to reduce systematic warm-cache/order bias.
        shift = idx % len(HARNESS_MODES)
        for mode in HARNESS_MODES[shift:] + HARNESS_MODES[:shift]:
            model = OpenAICompatModel(args.model, args.base_url, max_new_tokens=512)
            start = time.monotonic()
            report = evaluate_policy_tasks(task, lambda: AgentRuntime(model, default_tools(), 12, harness=mode), args.output / mode, deterministic_search=True)
            records.append({"task_id": row["task_id"], "harness": mode, "elapsed_seconds": time.monotonic() - start, **report})
            print(row["task_id"], mode, report["correct"], flush=True)
            (args.output / "partial.json").write_text(json.dumps(records, indent=2))
    report = {"weights_sha": args.weights_sha, "adapter_sha": args.adapter_sha, "cohort_sha": cohort_hash,
              "cohort_size": len(cohort), "test_file_sha": hashlib.sha256(test.read_bytes()).hexdigest(), "shard": args.shard, "records": records}
    (args.output / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
