import hashlib
import json
from collections import Counter

import pytest

from scripts.summarize_freehand_gaia import aggregate, export_shard, METRICS
from gaia_small_agent.benchmark.gaia100 import GAIA_REVISION, LOCAL_PROTOCOL_SEED


def row(i, level, correct):
    return {key: 0 for key in METRICS} | {
        'task_id': str(i), 'level': level, 'correct': correct, 'completed': True,
        'stop_reason': 'final', 'capability_gap': None, 'failure_label': 'correct' if correct else 'incorrect',
        'failure_signals': [], 'trace': [], 'model_answer': 'private-answer',
    }


def test_export_and_aggregate(tmp_path):
    levels = [1]*32 + [2]*52 + [3]*16
    reports = []
    for shard in range(20):
        root = tmp_path / str(shard)
        ids = list(range(shard, 100, 20))
        config = {'seed': LOCAL_PROTOCOL_SEED, 'dataset_revision': GAIA_REVISION, 'partition': 'evaluation',
                  'shard_index': shard, 'shard_count': 20, 'full_selection_sha256': 'same',
                  'shard_selection_sha256': hashlib.sha256('\n'.join(map(str, ids)).encode()).hexdigest()}
        for arm in ('baseline', 'freehand'):
            p = root / arm
            p.mkdir(parents=True)
            (p / 'run_config.json').write_text(json.dumps(config | ({'harness': arm} if arm == 'freehand' else {})))
            (p / 'results.jsonl').write_text('\n'.join(json.dumps(row(i, levels[i], i < (21 if arm == 'freehand' else 20))) for i in ids))
        report = export_shard(root, shard, 20, 'pinned')
        assert 'private-answer' not in json.dumps(report)
        assert all('task_id' not in row and 'trace' not in row for row in report['arms']['baseline'])
        reports.append(report)
    out = aggregate(reports)
    assert out['arms']['baseline']['correct'] == 20
    assert out['arms']['freehand']['correct'] == 21
    assert out['paired'] == {'rescues': 1, 'regressions': 0, 'net_correct': 1}
    with pytest.raises(AssertionError, match='missing/duplicate shard'):
        aggregate(reports[:-1])


def test_safe_trace_records_order_links_and_redacts():
    from scripts.summarize_freehand_gaia import safe_events
    trace = [
        {"kind": "model_start", "step": 1, "data": {"final_only": False}},
        {"kind": "model_end", "step": 1, "data": {"duration_ms": 100, "status": "ok", "tool_calls": 2}},
        {"kind": "tool_call", "step": 1, "data": {"id": "secret-id", "name": "command", "arguments": {"operation": "search", "arguments": {"query": "secret-query"}}}},
        {"kind": "tool_result", "step": 1, "data": {"ok": True, "error_code": None, "duration_ms": 30, "content": "secret-result"}},
        {"kind": "tool_call", "step": 1, "data": {"id": "secret-id2", "name": "command", "arguments": {"operation": "search", "arguments": {"query": "secret-query"}}}},
        {"kind": "tool_result", "step": 1, "data": {"ok": False, "error_code": "DUPLICATE_CALL", "duration_ms": 1}},
        {"kind": "context_compaction", "step": 1, "data": {"removed_messages": 4}},
        {"kind": "final", "step": 2, "data": {"answer": "secret-answer"}},
    ]
    events = safe_events(trace)
    assert "secret" not in json.dumps(events)
    assert events[2]["operation"] == "search"
    assert events[2]["argument_ref"] == events[4]["argument_ref"]
    assert events[2]["call_index"] == events[3]["call_index"] == 1
    assert events[4]["call_index"] == events[5]["call_index"] == 2
    assert events[5]["error_code"] == "DUPLICATE_CALL"
    assert events[6]["removed_messages"] == 4
    assert [e["seq"] for e in events] == list(range(1, 9))
