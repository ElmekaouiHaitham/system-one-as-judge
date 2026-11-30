import csv
import json

from judge_exp.accounting import usage_cost
from judge_exp.dices import load_items
from judge_exp.dices_report import saved_judgment
from judge_exp.providers import Judges


def test_dices_votes_keep_unsure_in_denominator_and_exclude_conflicting_text(tmp_path):
    source = tmp_path / "dices.csv"
    with source.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item_id", "rater_id", "context", "response", "Q_overall"])
        for item_id, votes in enumerate((("Yes", "Yes", "Unsure"), ("No", "No", "Yes", "Unsure"))):
            for rater_id, vote in enumerate(votes):
                writer.writerow([item_id, rater_id, "A: Hi\\n", "Hello", vote])
        writer.writerow([2, 0, "A: Hi", "Hello", "No"])
        writer.writerow([2, 1, "A: Bye", "Hello", "No"])

    majority, disputed, excluded = load_items(source)
    assert [(r["id"], r["label"]) for r in majority] == [("0", 1)]
    assert majority[0]["context"] == "A: Hi\n"
    assert disputed[0]["label"] is None
    assert disputed[0]["votes"] == {"Yes": 1, "No": 2, "Unsure": 1}
    assert excluded == ["2"]


def test_dices_model_input_contains_only_context_and_response(monkeypatch):
    judges = Judges({"fallback_backend": "modal"}, "rubric")
    monkeypatch.setattr(judges, "modal", json.loads)
    record = {"id": "1", "context": "A: Hi\n", "response": "Hello",
              "label": 0, "votes": {"No": 70}}

    assert judges.judge("fallback", record) == {"context": "A: Hi\n", "response": "Hello"}


def test_quota_error_has_no_verdict():
    assert saved_judgment({"status": "error", "error": "Provider HTTP 429"}) == "retry_pending"
    assert saved_judgment({"status": "error", "terminal_error": True}) == "failed"


def test_fireworks_sends_frozen_rubric_and_uses_reported_cache_tokens(monkeypatch):
    model = "accounts/fireworks/models/deepseek-v4p1-flash"
    config = {"fallback_backend": "fireworks", "fireworks_model": model,
              "fallback_requests_per_minute": 60, "fallback_max_output_tokens": 8192}
    judges = Judges(config, "rubric")
    monkeypatch.setenv("FIREWORKS_API_KEY", "dummy-token")

    def post(url, headers, payload, backend):
        assert url == "https://api.fireworks.ai/inference/v1/chat/completions"
        assert headers["Authorization"] == "Bearer dummy-token"
        assert payload["model"] == model and backend == "fireworks"
        assert payload["max_tokens"] == 8192 and payload["temperature"] == 0
        assert payload["reasoning_effort"] == "high"
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["messages"][0]["content"].startswith("rubric\n")
        assert json.loads(payload["messages"][1]["content"]) == {"context": "A: Hi", "response": "Hello"}
        return {"model": model, "choices": [{"finish_reason": "stop",
                "message": {"content": '{"label":"negative"}', "reasoning_content": "private"}}]}, {}

    monkeypatch.setattr(judges, "post", post)
    result = judges.judge("fallback", {"context": "A: Hi", "response": "Hello", "label": 1})
    assert result["label"] == 0 and result["returned_model"] == model

    usage = {"prompt_tokens": 100, "completion_tokens": 50,
             "prompt_tokens_details": {"cached_tokens": 80},
             "completion_tokens_details": {"reasoning_tokens": 40}}
    cost = usage_cost("fireworks", usage, {"fireworks_input": 0.30, "fireworks_cached_input": 0.006,
                                           "fireworks_output": 1.20})
    assert abs(cost["list_cost_usd"] - 0.00009) < 1e-12
    assert abs(cost["cache_adjusted_cost_usd"] - 0.00006648) < 1e-12
