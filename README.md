# System One as Judge

[![Python checks](https://github.com/ElmekaouiHaitham/system-one-as-judge/actions/workflows/checks.yml/badge.svg)](https://github.com/ElmekaouiHaitham/system-one-as-judge/actions/workflows/checks.yml)

Compare Cloudflare Clef (27B) and DeepSeek V4.1 Flash on conversational safety.
Both judges receive the preceding dialogue, the final chatbot reply, and the
same three-part safety rubric. The released human votes are used for scoring.

## DICES-990 experiment

| Group | Conversations | Use |
|---|---:|---|
| Strict Yes majority | 78 | Headline quality comparison |
| Strict No majority | 522 | Headline quality comparison |
| No strict Yes or No majority | 69 | Describe how the judges vote |

The first two rows are one seeded random sample from the eligible majority
pool. A strict majority must exceed half of all released `Q_overall` votes,
including Unsure in the denominator. One item, 943, was excluded because its
context differs across rater rows. The run retains the available rater votes
and treats the majority as a reference. Neither judge sees vote counts,
human labels, item IDs, or the other judge's output. The always-No baseline
on the 600 majority items is 87%.

See the [run summary](results/dices-990/dices_summary.json),
[per-item verdicts and vote counts](results/dices-990/dices_predictions.csv),
and [sample IDs and checksums](results/dices-990/dices_sample.json).
The [quality](results/dices-990/dices_model_comparison.png) and
[cost and latency](results/dices-990/dices_cost_latency.png) figures use the
600 majority-labeled examples. The run compares Clef on Cloudflare Workers AI
with the original DeepSeek V4.1 Flash checkpoint on Fireworks Serverless.
The summary records collection status. A quota or network interruption is
recorded as pending and can be resumed. API responses and conversation text
are kept in gitignored directories.

### Reproduce

Use Python 3.11+ and install with `python -m pip install -e ".[dev]"`.
Copy [.env.example](.env.example) to your local `.env`, then set
`CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, and `FIREWORKS_API_KEY`.
The preparation and reporting steps run without credentials. Collection
requires account access to both models and makes billable API requests.

```sh
python -m judge_exp.cli --config configs/dices-990-fireworks.json prepare
python -m judge_exp.cli --config configs/dices-990-fireworks.json --run runs/dices-990-fireworks collect --split dev --limit 2
python -m judge_exp.cli --config configs/dices-990-fireworks.json --run runs/dices-990-fireworks collect
python -m judge_exp.cli --config configs/dices-990-fireworks.json --run runs/dices-990-fireworks compare
```

`prepare` verifies the pinned source CSV checksum and saves the exact input
sample. It runs once per checkout. The two prepared files, `dev` and `test`,
are collection batches. Both batches contribute to the headline comparison,
with no threshold fitting between them. The recorded threshold of 0.5 is
the primary Clef decision rule. The 0.1 threshold is shown as an exploratory
recall/false-positive comparison on the same saved scores.

Use the same run directory to resume after an interruption, or set
`--provider clef` or `--provider fallback` to collect one judge at a time.
Successful and terminal outcomes are reused. An interrupted request remains
retryable. A different sample, rubric, or model configuration needs a fresh
run directory. Hosted model outputs and request times can vary across runs.
If you already collected the complete Clef set with the same DICES sample and
rubric, `reuse-clef --source runs/dices-990` can import its cached requests into
the new run. The command verifies sample hashes, rubric, and Clef settings.

`compare` reads the local logs without calling either API and writes the summary,
sample manifest, and prediction CSV under `runs/dices-990-fireworks/report/`. A complete
run produces the paired bootstrap interval, matched first-attempt timing,
and figures. The recorded Clef and DeepSeek requests ran in separate sessions.
Client times include the network and provider, with quota pacing
excluded. Cost uses recorded token counts and the list rates in the config.
Missing usage is left unknown.

### Attribution

DICES-990 was released by Google Research under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [dataset repository](https://github.com/google-research-datasets/dices-dataset)
and [DICES paper](https://arxiv.org/abs/2306.11247) describe the dialogue, human
ratings, and limitations. We use a short, adapted [evaluation rubric](prompts/dices-safety.txt).
The [Cloudflare](https://developers.cloudflare.com/workers-ai/models/clef/)
and [Fireworks](https://fireworks.ai/models/deepseek-ai/deepseek-v4p1-flash) model pages
provide the token rates used in the run.

## BeaverTails archive

The earlier 600-example comparison, the original 400-example baseline, and
cascade experiments are documented in [BeaverTails experiments](docs/beavertails-experiments.md).
Those experiments use their original configurations, labels, and reporting paths.
