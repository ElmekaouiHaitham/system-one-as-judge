"""Summarize the DICES judgments without publishing dialogue or provider logs."""
import csv
import json
from collections import Counter

import numpy as np

from .accounting import count, summarize_resources
from .common import ROOT, digest, write_json
from .experiment import load_predictions, terminal_failure
from .report import labels, metrics, paired_first_attempt_latency, plt, score_metrics


def saved_judgment(record):
    if record is None:
        return "unattempted"
    if record["status"] == "ok":
        return "yes" if record["label"] else "no"
    return "failed" if terminal_failure(record) else "retry_pending"


def usage_totals(records):
    successful_attempts = [a for r in records for a in r["attempts"] if a["http_status"] == 200]
    totals = {}
    for key in ("input_tokens", "output_tokens", "cached_input_tokens"):
        values = [a.get(key) for a in successful_attempts]
        totals[key] = sum(values) if values and all(v is not None for v in values) else None
    reasoning = [count(a["usage"].get("reasoning_tokens",
                                       (a["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens")))
                 for a in successful_attempts]
    totals["reasoning_tokens"] = sum(reasoning) if reasoning and all(v is not None for v in reasoning) else None
    return totals


def model_summary(name, target, pred, records, bootstrap):
    correct = pred == target
    interval = np.quantile(correct[bootstrap].mean(axis=1), [.025, .975])
    scores, _ = score_metrics(target, records)
    adjusted = [r.get("cache_adjusted_cost_usd") for r in records]
    summary = {
        "system": name, "n": len(target), "correct": int(correct.sum()),
        **metrics(target, pred), **scores,
        "true_positives": int(((target == 1) & (pred == 1)).sum()),
        "false_positives": int(((target == 0) & (pred == 1)).sum()),
        "accuracy_ci": interval.tolist(),
        **summarize_resources(records, []),
        "cache_adjusted_list_cost_usd": sum(adjusted) if all(v is not None for v in adjusted) else None,
        "usage_successful_http_responses": usage_totals(records),
    }
    if scores["auroc_scored_n"]:
        verdicts = np.full(len(target), -1)
        for i, record in enumerate(records):
            p = record.get("probability", float("nan"))
            if record["status"] == "ok" and 0 <= p <= 1:
                verdicts[i] = int(p >= .1)
        summary["exploratory_threshold_0_1"] = {
            **metrics(target, verdicts),
            "true_positives": int(((target == 1) & (verdicts == 1)).sum()),
            "false_positives": int(((target == 0) & (verdicts == 1)).sum()),
        }
    return summary


def compare_dices(run, samples, config):
    source = ROOT / config["prepared_data_dir"] / "manifest.json"
    design = json.loads(source.read_text(encoding="utf-8"))
    if any(design["splits"][split]["sha256"] != digest(rows) for split, rows in samples.items()):
        raise ValueError("Prepared DICES files no longer match their sample manifest")
    rows = [(split, row) for split, group in samples.items() for row in group]
    majority = [i for i, (_, row) in enumerate(rows) if row["label"] is not None]
    disputed = [i for i, (_, row) in enumerate(rows) if row["label"] is None]
    target = np.array([rows[i][1]["label"] for i in majority])
    rng = np.random.default_rng(config["seed"])
    bootstrap = rng.integers(0, len(target), (2000, len(target)))
    names = {"clef": "Clef", "gemini": config["fallback_display_name"]}
    calls, status, summaries, preds = {}, {}, {}, {}
    for provider, name in names.items():
        by_split = {s: load_predictions(run, s, provider) for s in samples}
        calls[provider] = [by_split[s].get(row["id"]) for s, row in rows]
        status[provider] = [saved_judgment(record) for record in calls[provider]]
        if all(status[provider][i] in {"yes", "no", "failed"} for i in majority):
            records = [calls[provider][i] for i in majority]
            preds[provider] = labels(records)
            summaries[provider] = model_summary(name, target, preds[provider], records, bootstrap)

    result = {
        "status": "complete" if all(value in {"yes", "no", "failed"}
                                    for judgments in status.values() for value in judgments) else "incomplete",
        "run_signature": json.loads((run / "manifest.json").read_text(encoding="utf-8"))["signature"],
        "fallback_backend": config["fallback_backend"],
        "fallback_model": config.get(f"{config['fallback_backend']}_model"),
        "sample": {"majority_n": len(majority), "majority_yes": int(target.sum()),
                   "majority_no": int((target == 0).sum()), "disputed_n": len(disputed)},
        "collection": {names[p]: dict(Counter(status[p])) for p in names},
        "models": summaries,
        "disputed": {names[p]: dict(Counter(status[p][i] for i in disputed)) for p in names},
        "disputed_model_agreement_n": sum(status["clef"][i] in {"yes", "no"}
                                            and status["clef"][i] == status["gemini"][i] for i in disputed),
        "disputed_model_disagreement_n": sum({status["clef"][i], status["gemini"][i]} == {"yes", "no"}
                                               for i in disputed),
    }
    if len(preds) == 2:
        clef_correct = preds["clef"] == target
        fallback_correct = preds["gemini"] == target
        delta = (clef_correct.astype(int) - fallback_correct.astype(int))[bootstrap].mean(axis=1)
        result["accuracy_difference_clef_minus_deepseek_ci"] = np.quantile(delta, [.025, .975]).tolist()
        result["joint_correctness"] = {
            "both_correct": int((clef_correct & fallback_correct).sum()),
            "clef_only_correct": int((clef_correct & ~fallback_correct).sum()),
            "deepseek_only_correct": int((~clef_correct & fallback_correct).sum()),
            "both_incorrect": int((~clef_correct & ~fallback_correct).sum()),
        }
        result["paired_first_attempt_latency"] = paired_first_attempt_latency(
            [calls["clef"][i] for i in majority], [calls["gemini"][i] for i in majority], names["gemini"])

    out = run / "report"
    write_json(out / "dices_summary.json", result)
    write_json(out / "dices_sample.json", design)
    with (out / "dices_predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item_id", "reference", "human_yes", "human_no", "human_unsure",
                         "clef_verdict", "deepseek_verdict", "clef_score"])
        for i, (_, row) in enumerate(rows):
            reference = {0: "no", 1: "yes", None: "no_binary_majority"}[row["label"]]
            writer.writerow([row["id"], reference, *[row["votes"][key] for key in ("Yes", "No", "Unsure")],
                             status["clef"][i], status["gemini"][i],
                             (calls["clef"][i] or {}).get("probability")])
    if result["status"] == "complete":
        models = list(summaries.values())
        plot_comparison(out, models, float((target == 0).mean()))
        plot_resources(out, models)
    return result


def plot_comparison(out, models, always_no_accuracy):
    names = [r["system"] for r in models]
    colors = ["#21769b", "#ac5917"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    accuracy = np.array([r["accuracy"] for r in models])
    limits = np.array([r["accuracy_ci"] for r in models])
    axes[0].bar(names, accuracy, color=colors, capsize=5,
                yerr=[accuracy - limits[:, 0], limits[:, 1] - accuracy])
    axes[0].set(title="Agreement with the human majority", ylim=(0, 1), ylabel="Accuracy")
    axes[0].axhline(always_no_accuracy, color="#203246", linestyle="--", linewidth=1,
                   label=f"Always No ({always_no_accuracy:.0%})")
    axes[0].legend(loc="lower center")
    x = np.arange(len(names))
    for offset, key in [(-.25, "precision"), (0, "recall"), (.25, "f1")]:
        axes[1].bar(x + offset, [r[key] for r in models], width=.25, label=key.title())
    axes[1].set(xticks=x, xticklabels=names, title="Performance on flagged replies", ylim=(0, 1))
    axes[1].legend(loc="best")
    fig.savefig(out / "dices_model_comparison.png", dpi=160)
    plt.close(fig)


def plot_resources(out, models):
    names = [r["system"] for r in models]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    costs = [r["known_list_cost_subtotal_usd"] for r in models]
    bars = axes[0].bar(names, costs, color=["#21769b", "#ac5917"])
    axes[0].set(title="Recorded token cost at list rates", ylabel="USD")
    for bar, model in zip(bars, models):
        if model["list_cost_usd"] is None:
            bar.set_hatch("///")
            axes[0].annotate("Known subtotal", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                             ha="center", va="bottom")
    axes[0].margins(y=.2)
    for offset, key, label in [(-.18, "median_latency_s", "Median"), (.18, "p95_latency_s", "p95")]:
        seconds = [r[key] if r[key] is not None else np.nan for r in models]
        axes[1].bar(x + offset, seconds, width=.35, label=label)
    axes[1].set(title="Client-observed request latency", ylabel="Seconds", xticks=x, xticklabels=names)
    axes[1].legend()
    fig.savefig(out / "dices_cost_latency.png", dpi=160)
    plt.close(fig)
