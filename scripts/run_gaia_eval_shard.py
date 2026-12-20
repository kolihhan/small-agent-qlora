from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import tempfile

from gaia_small_agent.agent.loop import AgentRuntime, MAX_TOOL_OBSERVATION_CHARS
from gaia_small_agent.agent.harness import HARNESS_MODES
from gaia_small_agent.benchmark.gaia100 import GAIA_REVISION, LOCAL_PROTOCOL_SEED, load_validation, select_gaia_partition
import gaia_small_agent.benchmark.runner as gaia_runner
from gaia_small_agent.benchmark.sharding import shard_selected_rows
from gaia_small_agent.model.ollama import OllamaModel
from gaia_small_agent.model.openai_compat import OpenAICompatModel
from gaia_small_agent.tools import check_default_tools, default_tools
from gaia_small_agent.training.protection import build_protected_question_hashes


def _ids_hash(rows: list[dict]) -> str:
    payload = "\n".join(str(row["task_id"]) for row in rows).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["ollama", "openai_compat"], default="ollama")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--openai-base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--hf-token", required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=5)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--harness", choices=HARNESS_MODES, default="baseline")
    parser.add_argument("--trace-timing", action="store_true")
    parser.add_argument("--adapter-sha", type=str)
    return parser


def build_model(args):
    if args.backend == "openai_compat":
        return OpenAICompatModel(
            model=args.model,
            base_url=args.openai_base_url,
            max_new_tokens=512,
        )
    return OllamaModel(
        model=args.model,
        base_url=args.ollama_url,
        max_new_tokens=512,
        enable_thinking=args.thinking,
    )


def preflight_eval_tools(workspace: str | Path) -> dict:
    report = check_default_tools(workspace, live_search=False)
    if not report["ready"]:
        failed = [
            f"{name}: {check.get('error_code') or check.get('detail') or 'failed'}"
            for name, check in report["checks"].items()
            if not check.get("ok")
        ]
        raise RuntimeError("evaluation tool preflight failed: " + "; ".join(failed))
    return {
        "tool_names": report["tool_names"],
        "dependencies": report["dependencies"],
        "smokes": report["smokes"],
    }


def main() -> int:
    args = build_parser().parse_args()

    if args.adapter_sha and not re.fullmatch(r"[0-9a-f]{64}", args.adapter_sha):
        raise SystemExit("invalid adapter SHA256")

    with tempfile.TemporaryDirectory(prefix="small-agent-shard-preflight-") as workspace:
        tool_preflight = preflight_eval_tools(workspace)

    dataset = load_validation("gaia-benchmark/GAIA", token=args.hf_token, revision=GAIA_REVISION)
    full_selection = select_gaia_partition(dataset, partition="evaluation", seed=LOCAL_PROTOCOL_SEED)
    shard = shard_selected_rows(full_selection, shard_index=args.shard_index, shard_count=args.shard_count)
    if not shard:
        raise SystemExit("selected GAIA shard is empty")

    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    build_protected_question_hashes(dataset, work_root / "protected-question-hashes.json")

    tool_names = tool_preflight["tool_names"]

    def factory() -> AgentRuntime:
        return AgentRuntime(build_model(args), default_tools(), max_steps=12, harness=args.harness, trace_timing=args.trace_timing)

    run_config = {
        "backend": args.backend,
        "model": args.model,
        "adapter": args.adapter_sha,
        **({"trace_timing": True} if args.trace_timing else {}),
        "max_steps": 12,
        "max_new_tokens": 512,
        "thinking": args.thinking,
        **({"harness": args.harness} if args.harness != "baseline" else {}),
        "quantize_4bit": None,
        "seed": LOCAL_PROTOCOL_SEED,
        "dataset_revision": GAIA_REVISION,
        "tool_observation_max_chars": MAX_TOOL_OBSERVATION_CHARS,
        "partition": "evaluation",
        "cache_implementation": None,
        "tool_names": tool_names,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "full_selection_sha256": _ids_hash(full_selection),
        "shard_selection_sha256": _ids_hash(shard),
    }

    original_selector = gaia_runner.select_gaia_partition
    gaia_runner.select_gaia_partition = lambda rows, partition, seed: list(shard)
    try:
        summary = gaia_runner.run_gaia100(
            dataset,
            factory,
            work_root,
            seed=LOCAL_PROTOCOL_SEED,
            manifest_path=None,
            dataset_revision=GAIA_REVISION,
            run_config=run_config,
            partition="evaluation",
        )
    finally:
        gaia_runner.select_gaia_partition = original_selector

    if int(summary["total"]) != len(shard):
        raise SystemExit(f"shard summary total mismatch: {summary['total']} != {len(shard)}")

    payload = {
        "schema_version": "gaia-9b-shard/v1",
        "benchmark": "GAIA 2023 validation / frozen Evaluation100",
        "dataset_revision": GAIA_REVISION,
        "seed": LOCAL_PROTOCOL_SEED,
        "backend": args.backend,
        "model": args.model,
        "thinking": args.thinking,
        **({"harness": args.harness} if args.harness != "baseline" else {}),
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "full_selection_sha256": _ids_hash(full_selection),
        "shard_selection_sha256": _ids_hash(shard),
        "summary": summary,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
