import csv
import json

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
