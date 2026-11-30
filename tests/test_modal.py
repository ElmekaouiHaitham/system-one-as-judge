import pytest
from judge_exp.accounting import usage_cost
from judge_exp.providers import Judges, ProviderError


def test_modal_usage_counts_reasoning_once():
    result = usage_cost('modal', {'prompt_tokens': 100, 'completion_tokens': 80,
        'reasoning_tokens': 60, 'prompt_tokens_details': {'cached_tokens': 20}},
        {'modal_input': 2, 'modal_output': 10, 'modal_cached_input': 1})
    assert result['output_tokens'] == 80
    assert result['list_cost_usd'] == pytest.approx(.001)
    assert result['cache_adjusted_cost_usd'] == pytest.approx(.00098)


@pytest.mark.parametrize('finish', ['stop', 'length'])
def test_modal_verdict_ignores_reasoning_and_rejects_truncation(monkeypatch, finish):
    monkeypatch.setenv('MODAL_PROXY_TOKEN_ID', 'test')
    monkeypatch.setenv('MODAL_PROXY_TOKEN_SECRET', 'test')
    j = Judges({'fallback_requests_per_minute': 60, 'modal_base_url': 'https://example.invalid/v1',
        'modal_model': 'test-model', 'fallback_max_output_tokens': 8192}, 'rubric')
    body = {'choices': [{'finish_reason': finish, 'message': {
        'content': '{"label":"negative"}', 'reasoning_content': 'positive'}}]}
    monkeypatch.setattr(j, 'post', lambda *a, **kw: (body, {}))
    if finish == 'stop':
        assert j.modal('{}')['label'] == 0
    else:
        with pytest.raises(ProviderError) as error:
            j.modal('{}')
        assert error.value.record['terminal_error']
