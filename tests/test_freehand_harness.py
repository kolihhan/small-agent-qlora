import pytest

from gaia_small_agent.agent.harness import HARNESS_MODES
from gaia_small_agent.agent.loop import AgentRuntime, SYSTEM_PROMPT
from gaia_small_agent.agent.types import AssistantTurn, ToolCall
from gaia_small_agent.tools import ReadTool


class Model:
    def __init__(self, turns):
        self.turns = iter(turns)
        self.inputs = []

    def complete(self, messages, tools):
        self.inputs.append((list(messages), tools))
        return next(self.turns)


@pytest.mark.parametrize('mode', HARNESS_MODES)
def test_harness_reads_identical_workspace_file(mode, tmp_path):
    (tmp_path / 'note.txt').write_text('blue')
    gateway = 'gateway' in mode
    call = ToolCall('1', 'command', {'operation': 'read', 'arguments': {'source': 'note.txt'}}) if gateway else ToolCall('1', 'read', {'source': 'note.txt'})
    model = Model([AssistantTurn('', [call]), AssistantTurn('blue')])
    result = AgentRuntime(model, [ReadTool()], harness=mode).run('Read note.txt', tmp_path)
    assert result.completed and result.answer == 'blue'
    assert 'blue' in model.inputs[1][0][-1]['content']
    assert model.inputs[0][1][0]['function']['name'] == ('command' if gateway else 'read')
    assert (model.inputs[0][0][0]['content'] == SYSTEM_PROMPT) == ('minimal' not in mode)


def test_gateway_rejects_shell_and_malformed_nested_arguments(tmp_path):
    calls = [ToolCall('1', 'command', {'operation': 'bash', 'arguments': {'code': 'touch escaped'}}),
             ToolCall('2', 'command', {'operation': 'read', 'arguments': {}})]
    model = Model([AssistantTurn('', calls), AssistantTurn('done')])
    result = AgentRuntime(model, [ReadTool()], harness='gateway').run('test', tmp_path)
    assert result.metrics.invalid_tool_calls == 2
    assert not (tmp_path / 'escaped').exists()


def test_memory_keeps_task_and_current_complete_tool_turn(tmp_path):
    (tmp_path / 'note.txt').write_text('blue')
    def command(i, op, args):
        return AssistantTurn('', [ToolCall(i, 'command', {'operation': op, 'arguments': args})])
    model = Model([command('1', 'read', {'source': 'note.txt'}), command('2', 'compact_context', {'memory': 'note is blue'}), AssistantTurn('blue')])
    result = AgentRuntime(model, [ReadTool()], harness='minimal-gateway-memory').run('What color?', tmp_path)
    messages = model.inputs[-1][0]
    assert messages[1]['content'] == 'What color?'
    assert [m['role'] for m in messages] == ['system', 'user', 'assistant', 'tool']
    assert 'note is blue' in messages[-1]['content']
    assert any(e.kind == 'context_compaction' for e in result.trace)
