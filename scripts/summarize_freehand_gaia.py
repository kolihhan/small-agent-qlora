"""Export gated-content-free paired GAIA scores; aggregate complete matched cohorts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter

from gaia_small_agent.benchmark.gaia100 import QUOTAS, GAIA_REVISION, LOCAL_PROTOCOL_SEED, summarize_results

ARMS = ('baseline', 'freehand')
METRICS = ('level', 'correct', 'completed', 'stop_reason', 'steps', 'model_calls', 'latency_ms', 'tool_calls', 'tool_successes', 'tool_errors', 'duplicate_calls_blocked', 'capability_gap', 'failure_label', 'failure_signals')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


OPERATIONS = frozenset(("search", "read", "inspect", "python", "compact_context"))
ERROR_CODES = frozenset(("BAD_ARGUMENTS", "CONTENT_TOO_LARGE", "FETCH_ERROR", "HTTP_ERROR",
    "MISSING_DEPENDENCY", "NOT_FOUND", "PATH_OUTSIDE_WORKSPACE", "PRIVATE_URL_BLOCKED",
    "PYTHON_ERROR", "READ_ERROR", "SEARCH_ERROR", "SEARCH_TIMEOUT", "TIMEOUT",
    "TOOL_MISSING", "UNEXPECTED_OUTPUT", "UNSAFE_PYTHON", "UNSUPPORTED_BINARY",
    "DUPLICATE_CALL", "UNKNOWN_TOOL", "TOOL_EXCEPTION"))
TERMINALS = frozenset(("model_capacity", "model_error", "empty_final", "invalid_final", "final", "max_steps"))


def safe_events(trace):
    """Allowlisted, ordered telemetry. No tool arguments, content, raw IDs or answers."""
    events, references = [], {}
    call_index = 0
    for seq, event in enumerate(trace, 1):
        kind, data = event["kind"], event["data"]
        out = {"seq": seq, "step": event["step"], "kind": kind}
        if kind == "model_start":
            out["final_only"] = bool(data["final_only"])
        elif kind == "model_end":
            out.update(duration_ms=int(data["duration_ms"]),
                       status=data["status"] if data["status"] in ("ok", "capacity", "error") else "other")
            if "tool_calls" in data:
                out["tool_calls"] = int(data["tool_calls"])
        elif kind == "tool_call":
            call_index += 1
            name, args = data["name"], data["arguments"]
            op = args.get("operation") if name == "command" and isinstance(args, dict) else name
            key = json.dumps([name, args], sort_keys=True, ensure_ascii=False)
            ref = references.setdefault(key, len(references) + 1)
            out.update(call_index=call_index, operation=op if isinstance(op, str) and op in OPERATIONS else "unknown", argument_ref=ref)
        elif kind == "tool_result":
            code = data.get("error_code")
            out.update(call_index=call_index, ok=bool(data["ok"]),
                       error_code=code if code in ERROR_CODES or code is None else "OTHER",
                       duration_ms=int(data["duration_ms"]))
        elif kind == "context_compaction":
            out["removed_messages"] = int(data["removed_messages"])
        elif kind not in TERMINALS:
            raise ValueError("unsupported trace event")
        events.append(out)
    return events


def export_shard(root: Path, shard: int, count: int, weights: str) -> dict:
    configs = {arm: read_json(root / arm / 'run_config.json') for arm in ARMS}
    assert configs['freehand'].pop('harness') == 'freehand'
    assert configs['baseline'] == configs['freehand'], 'inference configuration mismatch'
    config = configs['baseline']
    assert config['shard_index'] == shard and config['shard_count'] == count
    assert config['dataset_revision'] == GAIA_REVISION and config['seed'] == LOCAL_PROTOCOL_SEED
    assert config['partition'] == 'evaluation'
    arms = {}
    for arm in ARMS:
        rows = [json.loads(line) for line in (root / arm / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len(rows) == 100 // count
        assert len({row['task_id'] for row in rows}) == len(rows)
        actual = hashlib.sha256('\n'.join(row['task_id'] for row in rows).encode()).hexdigest()
        assert actual == config['shard_selection_sha256'], 'unexpected task order or membership'
        arms[arm] = [dict(task_hash=hashlib.sha256(row['task_id'].encode()).hexdigest(),
                          context_compactions=sum(e['kind'] == 'context_compaction' for e in row['trace']),
                          removed_context_messages=sum(e['data']['removed_messages'] for e in row['trace'] if e['kind'] == 'context_compaction'),
                          **{key: row[key] for key in METRICS},
                          **({"events": safe_events(row["trace"])} if config.get("trace_timing") else {})) for row in rows]
    return {'shard': shard, 'count': count, 'weights_sha': weights, 'config': config, 'arms': arms}


def aggregate(reports: list[dict]) -> dict:
    assert len(reports) > 0
    count = reports[0]['count']
    assert len(reports) == count and {r['shard'] for r in reports} == set(range(count)), 'missing/duplicate shard'
    configs = []
    for report in reports:
        config = dict(report['config'])
        assert config.pop('shard_index') == report['shard']
        config.pop('shard_selection_sha256')
        configs.append(config)
    assert all(c == configs[0] for c in configs), 'different full cohort or run config'
    assert len({r['weights_sha'] for r in reports}) == 1
    mapped = {}
    summaries = {}
    for arm in ARMS:
        rows = [row for r in reports for row in r['arms'][arm]]
        assert len(rows) == 100 and len({row['task_hash'] for row in rows}) == 100
        assert Counter(row['level'] for row in rows) == QUOTAS
        mapped[arm] = {row['task_hash']: row for row in rows}
        summaries[arm] = {**summarize_results(rows), **{k: sum(row[k] for row in rows) for k in ('context_compactions', 'removed_context_messages')}}
    b, f = (mapped[arm] for arm in ARMS)
    assert b.keys() == f.keys() and all(b[k]['level'] == f[k]['level'] for k in b)
    wins = sum(not b[k]['correct'] and f[k]['correct'] for k in b)
    losses = sum(b[k]['correct'] and not f[k]['correct'] for k in b)
    assert wins - losses == summaries['freehand']['correct'] - summaries['baseline']['correct']
    return {'protocol': {**configs[0], 'weights_sha': reports[0]['weights_sha']}, 'arms': summaries,
            'paired': {'rescues': wins, 'regressions': losses, 'net_correct': wins - losses}}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    shard = sub.add_parser('export')
    shard.add_argument('--root', type=Path, required=True)
    shard.add_argument('--shard', type=int, required=True)
    shard.add_argument('--count', type=int, required=True)
    shard.add_argument('--weights-sha', required=True)
    shard.add_argument('--output', type=Path, required=True)
    summ = sub.add_parser('aggregate')
    summ.add_argument('--root', type=Path, required=True)
    summ.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = export_shard(a.root, a.shard, a.count, a.weights_sha) if a.command == 'export' else aggregate([read_json(p) for p in sorted(a.root.rglob('report.json'))])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    if a.command == 'aggregate':
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
