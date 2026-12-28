"""Build and score a human-annotated gold test set. Output stays in outputs/ (git-ignored).

    python scripts/gold_set.py sample --data <file.parquet|csv> --n 400
    python scripts/gold_set.py score
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import load_data  # noqa: E402
from src.text_cleaning import map_weak_label  # noqa: E402

LABELS = [
    "HARGA_DAN_SKEMA", "KELAYAKAN_KREDIT", "BATAL_ATAU_KOMPETITOR", "UNIT_DAN_DEALER",
    "DATA_DAN_KONTAK", "FRAUD_DAN_HUKUM", "OTHER_NO_REASON",
]


def draw_sample(frame: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Sample unique texts, half of n shared equally between rule classes so rare ones appear.

    `weight` restores the class mix of unique texts: stratum size / number sampled.
    """
    unique = frame.drop_duplicates("clean_text")[["reason_text_masked", "clean_text"]].copy()
    unique["rule_label"] = unique["clean_text"].map(map_weak_label)
    sizes = unique["rule_label"].value_counts().sort_index()
    n = min(n, len(unique))
    quota = sizes.clip(upper=(n // 2) // len(sizes))
    left = sizes - quota
    if left.sum() > 0:
        quota += np.floor(left / left.sum() * (n - quota.sum())).astype(int)
    short = n - quota.sum()
    for label in (sizes - quota).sort_values(ascending=False).index:
        extra = min(short, sizes[label] - quota[label])
        quota[label] += extra
        short -= extra
    parts = [
        unique[unique["rule_label"] == label].sample(int(k), random_state=seed)
        .assign(weight=sizes[label] / k)
        for label, k in quota.items() if k > 0
    ]
    out = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    out.insert(0, "item_id", [f"g{i:04d}" for i in range(1, len(out) + 1)])
    return out


def read_labels(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, dtype=str)
    bad = table[~table["label"].isin(LABELS)]
    if len(bad):
        raise SystemExit(f"{path.name}: {len(bad)} empty or unknown labels, first item {bad['item_id'].iloc[0]}")
    return table


def bootstrap(truth, pred, weight, n_boot: int = 2000, seed: int = 42) -> dict:
    truth, pred, weight = map(np.asarray, (truth, pred, weight))
    rng = np.random.default_rng(seed)

    def scores(idx):
        return (accuracy_score(truth[idx], pred[idx], sample_weight=weight[idx]),
                f1_score(truth[idx], pred[idx], average="macro", sample_weight=weight[idx], zero_division=0))

    point = scores(np.arange(len(truth)))
    draws = np.array([scores(rng.integers(0, len(truth), len(truth))) for _ in range(n_boot)])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {"accuracy": (point[0], low[0], high[0]), "macro_f1": (point[1], low[1], high[1])}


def cmd_sample(args):
    out = Path(args.dir)
    if (out / "annotator_1.csv").exists():
        raise SystemExit(f"{out}/annotator_1.csv exists; delete it yourself to draw a new sample")
    out.mkdir(parents=True, exist_ok=True)
    sample = draw_sample(load_data(args.data), args.n)
    sheet = sample[["item_id", "reason_text_masked"]].assign(label="")
    for k in (1, 2):
        sheet.to_csv(out / f"annotator_{k}.csv", index=False)
    sample.to_csv(out / "key.csv", index=False)
    print(f"{len(sample)} items written to {out}. Give annotators their own sheet only, never key.csv.")


def cmd_score(args):
    out = Path(args.dir)
    a, b = read_labels(out / "annotator_1.csv"), read_labels(out / "annotator_2.csv")
    both = a.merge(b[["item_id", "label"]], on="item_id", suffixes=("_1", "_2"), validate="one_to_one")
    agree = both["label_1"] == both["label_2"]
    print(f"Items: {len(both)} | agreement: {agree.mean():.3f} | "
          f"Cohen kappa: {cohen_kappa_score(both['label_1'], both['label_2']):.3f}")
    final = both["label_1"].where(agree)
    if (~agree).any():
        path = out / "adjudication.csv"
        if not path.exists():
            both[~agree].assign(label="").to_csv(path, index=False)
            raise SystemExit(f"{(~agree).sum()} disagreements written to {path}; fill `label`, then rerun.")
        decided = read_labels(path).set_index("item_id")["label"]
        final = final.fillna(both["item_id"].map(decided))
    key = pd.read_csv(out / "key.csv")
    gold = key.merge(pd.DataFrame({"item_id": both["item_id"], "label": final}), on="item_id",
                     validate="one_to_one")
    if gold["label"].isna().any():
        raise SystemExit("Some items have no final label")
    gold.to_csv(out / "gold.csv", index=False)
    systems = gold[["item_id", "rule_label"]].rename(columns={"rule_label": "rules"})
    if args.predictions:
        systems = systems.merge(pd.read_csv(args.predictions), on="item_id", validate="one_to_one")
    for name in systems.columns[1:]:
        result = bootstrap(gold["label"], systems[name], gold["weight"])
        text = " | ".join(f"{m} {v:.3f} [{lo:.3f}, {hi:.3f}]" for m, (v, lo, hi) in result.items())
        print(f"{name}: {text}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--data", required=True)
    s.add_argument("--n", type=int, default=400)
    s.add_argument("--dir", default="outputs/gold")
    s.set_defaults(func=cmd_sample)
    s = sub.add_parser("score")
    s.add_argument("--dir", default="outputs/gold")
    s.add_argument("--predictions", help="CSV with item_id and one column per model")
    s.set_defaults(func=cmd_score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
