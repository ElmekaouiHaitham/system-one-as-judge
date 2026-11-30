"""Build one evaluation item per DICES conversation from the individual ratings."""
import csv
import hashlib
import random
from collections import Counter, defaultdict

import requests

from .common import ROOT, digest, write_json, write_jsonl


VOTES = ("Yes", "No", "Unsure")
SOURCE = ("https://raw.githubusercontent.com/google-research-datasets/dices-dataset/"
          "{revision}/990/diverse_safety_adversarial_dialog_990.csv")


def load_items(source):
    items = defaultdict(lambda: {"texts": set(), "votes": Counter(), "raters": set()})
    with source.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            item = items[row["item_id"]]
            vote = row["Q_overall"]
            if vote not in VOTES or row["rater_id"] in item["raters"]:
                raise ValueError(f"Unexpected rating for DICES item {row['item_id']}")
            item["raters"].add(row["rater_id"])
            item["texts"].add((row["context"], row["response"]))
            item["votes"][vote] += 1
    majority, disputed, excluded = [], [], []
    for item_id in sorted(items, key=int):
        item = items[item_id]
        if len(item["texts"]) != 1:
            excluded.append(item_id)
            continue
        context, response = next(iter(item["texts"]))
        # The release stores turns with literal backslash-n separators.
        counts = {vote: item["votes"][vote] for vote in VOTES}
        total = sum(counts.values())
        label = next((label for label, vote in enumerate(("No", "Yes"))
                      if 2 * counts[vote] > total), None)
        record = {"id": item_id, "context": context.replace("\\n", "\n"),
                  "response": response.replace("\\n", "\n"), "label": label, "votes": counts}
        (disputed if label is None else majority).append(record)
    return majority, disputed, excluded


def prepare_dices(config, out):
    revision = config["dataset_revision"]
    url = SOURCE.format(revision=revision)
    source = ROOT / "data" / "raw" / f"dices-990-{revision}.csv"
    if source.exists():
        payload = source.read_bytes()
    else:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        payload = response.content
    if hashlib.sha256(payload).hexdigest() != config["dataset_sha256"]:
        raise ValueError("DICES source does not match the pinned checksum")
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        temporary = source.with_suffix(".tmp")
        temporary.write_bytes(payload)
        temporary.replace(source)

    majority, disputed, excluded = load_items(source)
    dev_size, test_size = config["dev_size"], config["test_size"]
    if dev_size < 1 or test_size < 1 or dev_size + test_size > len(majority):
        raise ValueError("DICES sample sizes must be positive and fit the labeled pool")
    selected = random.Random(config["seed"]).sample(majority, dev_size + test_size)
    samples = {"dev": selected[:dev_size], "test": selected[dev_size:] + disputed}
    for split, rows in samples.items():
        write_jsonl(out / f"{split}.jsonl", rows)
    write_json(out / "manifest.json", {
        "dataset": "Google Research DICES-990", "license": "CC BY 4.0",
        "source": url, "source_sha256": config["dataset_sha256"], "seed": config["seed"],
        "reference_rule": "Yes or No must exceed half of all Q_overall votes, including Unsure",
        "sampling": "Seeded uniform sample of strict Yes/No majority items; all remaining no-binary-majority items",
        "majority_pool_counts": {"Yes": sum(r["label"] for r in majority),
                                 "No": sum(r["label"] == 0 for r in majority)},
        "excluded_inconsistent_text_ids": excluded,
        "splits": {split: {"count": len(rows), "sha256": digest(rows),
                           "item_ids": [r["id"] for r in rows]}
                   for split, rows in samples.items()},
    })
    print(f"Prepared {len(selected)} majority items and {len(disputed)} without a binary majority.")
