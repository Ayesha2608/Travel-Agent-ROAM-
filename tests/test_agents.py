import copy
import json
from types import SimpleNamespace

import pytest
import trip_planner as tp


class ScriptedClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.messages = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.messages.append(copy.deepcopy(kwargs['messages']))
        value = next(self.replies)
        if isinstance(value, Exception):
            raise value
        content = value if isinstance(value, str) else json.dumps(value)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


PLAN = {'mode': 'trip', 'trip': {'city': 'Lahore, Pakistan', 'days': 3, 'people': 2, 'budget_pkr': 60000},
        'steps': [{'worker': 'budget', 'task': 'Cost split'}, {'worker': 'writer', 'task': 'Daily plan'}, {'worker': 'reviewer', 'task': 'Check plan'}]}
BUDGET = {'items': [{'category': 'Stay', 'amount_pkr': 20000, 'basis': '2 nights, one room'}, {'category': 'Food and local travel', 'amount_pkr': 20000, 'basis': '2 people for 3 days'}], 'total_pkr': 40000, 'assumptions': ['Arrival travel excluded'], 'notes': []}
ITINERARY = {'title': 'A few days in Lahore', 'summary': 'A relaxed city break.', 'days': [{'day': i, 'title': f'Day {i}', 'activities': [{'time': 'Morning', 'title': 'Explore', 'description': 'Visit a local neighborhood.'}]} for i in range(1, 4)], 'notes': []}
APPROVED = {'verdict': 'APPROVED', 'fixes': []}


def tools():
    return {'get_weather': lambda city: {'location': city, 'current': {'temperature_2m': 23}},
            'convert_currency': lambda amount, to: {'converted_amount': amount * .0035, 'target': to}}


def tool_replies():
    return [{'tool': 'get_weather', 'arguments': {'city': 'Lahore, Pakistan'}},
            {'tool': 'convert_currency', 'arguments': {'amount': 60000, 'to': 'USD'}},
            {'final': copy.deepcopy(BUDGET)}]


def runtime(replies, registry=None):
    return tp.RunContext(client=ScriptedClient(replies), tools=registry or tools())


def test_tool_allow_list_and_errors_are_returned_to_model():
    ctx = runtime([{'tool': 'shell', 'arguments': {'cmd': 'bad'}}, {'final': {'answer': 'safe'}}])
    result = tp.ToolAgent('test', 'Test tools').run({}, ctx)
    assert result['answer'] == 'safe'
    assert ctx.llm_calls == 2
    assert 'not allowed' in ctx.client.messages[1][-1]['content']
    assert ctx.tool_calls == []


def test_tool_loop_is_bounded():
    ctx = runtime([{'tool': 'no', 'arguments': {}}] * 3)
    with pytest.raises(tp.AgentError, match='step limit'):
        tp.ToolAgent('test', 'Test', max_steps=3).run({}, ctx)
    assert ctx.llm_calls == 3


def test_malformed_json_is_repaired():
    ctx = runtime(['not JSON', {'answer': 'repaired'}])
    assert tp.Agent('writer', 'Test').run({}, ctx) == {'answer': 'repaired'}
    assert ctx.llm_calls == 2


def test_lahore_workflow_calls_tools_counts_and_approves():
    ctx = runtime([PLAN, *tool_replies(), ITINERARY, APPROVED])
    result = tp.orchestrate_trip('3 days in Lahore for 2 people, budget PKR 60,000', context=ctx)
    assert result['status'] == 'APPROVED'
    assert result['llm_calls'] == 6
    assert len(result['itinerary']['days']) == 3
    assert result['budget']['total_pkr'] == 40000
    assert {call['tool'] for call in result['tool_calls']} == set(tp.LAB_TOOLS)
    assert any('Planner -> budget' in event for event in result['events'])


def test_false_approval_cannot_bypass_math_or_missing_days():
    bad = copy.deepcopy(ITINERARY)
    bad['days'] = bad['days'][:2]
    replies = [PLAN]
    for _ in range(3):
        replies += [*tool_replies(), bad, APPROVED]
    ctx = runtime(replies)
    result = tp.orchestrate_trip('Lahore trip', context=ctx)
    assert result['status'] == 'NEEDS_REVISION'
    assert result['revisions'] == 2
    assert result['llm_calls'] == 16
    assert any('day' in issue.lower() for issue in result['issues'])


def test_reviewer_feedback_reaches_revision_workers():
    ctx = runtime([PLAN, *tool_replies(), ITINERARY, {'verdict': 'REVISE', 'fixes': ['Add meal stops']},
                   *tool_replies(), ITINERARY, APPROVED])
    result = tp.orchestrate_trip('Lahore trip', context=ctx)
    assert result['status'] == 'APPROVED'
    assert result['revisions'] == 1
    assert any('Add meal stops' in m['content'] for m in ctx.client.messages[6])


def test_bad_budget_is_rejected_deterministically():
    budget = copy.deepcopy(BUDGET)
    budget['total_pkr'] = 70000
    issues = tp.validate_trip(PLAN['trip'], budget, ITINERARY)
    assert any('sum' in issue for issue in issues)
    assert any('budget' in issue.lower() for issue in issues)


def test_questions_do_not_require_a_trip_or_budget():
    ctx = runtime([{'mode': 'question', 'steps': [{'worker': 'writer', 'task': 'Answer'}]},
                   {'final': {'answer': 'Pack comfortable walking shoes.'}}])
    result = tp.orchestrate_trip('What should I pack for a city break?', context=ctx)
    assert result['status'] == 'ANSWERED'
    assert result['answer'].startswith('Pack')
    assert result['llm_calls'] == 2


def test_incomplete_goal_asks_for_information():
    ctx = runtime([{'mode': 'clarification', 'question': 'Which destination and how many days?', 'steps': []}])
    result = tp.orchestrate_trip('Plan a trip', context=ctx)
    assert result['status'] == 'CLARIFICATION'


def test_untrusted_worker_is_rejected():
    plan = copy.deepcopy(PLAN)
    plan['steps'][0]['worker'] = 'shell'
    with pytest.raises(tp.AgentError, match='worker'):
        tp.plan_trip('travel', context=runtime([plan]))


@pytest.mark.parametrize('worker', [[], {}])
def test_malformed_worker_types_are_graceful(worker):
    plan = copy.deepcopy(PLAN)
    plan['steps'][0]['worker'] = worker
    with pytest.raises(tp.AgentError, match='worker'):
        tp.plan_trip('travel', context=runtime([plan]))


def test_huge_model_cost_is_a_validation_issue():
    budget = copy.deepcopy(BUDGET)
    budget['items'][0]['amount_pkr'] = 10 ** 400
    assert tp.validate_trip(PLAN['trip'], budget, ITINERARY)


def test_huge_planner_budget_is_graceful():
    plan = copy.deepcopy(PLAN)
    plan['trip']['budget_pkr'] = 10 ** 400
    with pytest.raises(tp.AgentError, match='budget'):
        tp.plan_trip('travel', context=runtime([plan]))


def test_tools_must_be_called_before_budget_final():
    ctx = runtime([{'final': BUDGET}, *tool_replies()])
    tp.LAB_WORKERS['budget'].run({'trip': PLAN['trip']}, ctx)
    assert len(ctx.tool_calls) == 2
    assert ctx.llm_calls == 4


def test_failed_live_tools_are_not_hidden_as_success():
    def broken(**kwargs):
        raise tp.ToolError('Service unavailable')
    ctx = runtime([PLAN, *tool_replies(), ITINERARY, APPROVED], {'get_weather': broken, 'convert_currency': broken})
    result = tp.orchestrate_trip('Lahore trip', context=ctx)
    assert result['status'] == 'DATA_UNAVAILABLE'
    assert not any(call['ok'] for call in result['tool_calls'])


def test_run_state_is_isolated():
    a = runtime([{'mode': 'clarification', 'question': 'Where?', 'steps': []}])
    b = runtime([{'mode': 'clarification', 'question': 'When?', 'steps': []}])
    tp.orchestrate_trip('trip', context=a)
    result = tp.orchestrate_trip('trip', context=b)
    assert result['llm_calls'] == 1


def test_short_rate_limit_retries_are_counted(monkeypatch):
    error = RuntimeError('Rate limited')
    error.status_code = 429
    error.response = SimpleNamespace(headers={'retry-after': '0.01'})
    ctx = runtime([error, {'answer': 'ok'}])
    monkeypatch.setattr(tp.time, 'sleep', lambda seconds: None)
    assert tp.Agent('writer', 'Test').run({}, ctx)['answer'] == 'ok'
    assert ctx.llm_calls == 2
