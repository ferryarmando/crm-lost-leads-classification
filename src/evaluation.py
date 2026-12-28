"""Leakage-aware evaluation of lost-lead reason classifiers.

One split of a few dozen rows says little, and rows that share a text (or nearly the
same text) must never sit on both sides of a split. Every protocol here uses repeated,
grouped, stratified cross-validation and scores pooled out-of-fold predictions.
"""
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from src.text_cleaning import RULE_PATTERNS, map_weak_label, normalize_reason_text

TABULAR_COLUMNS = [
    "lost_stage", "current_form_desc", "finance_type", "asset_category",
    "channel_type", "usia_bucket", "pendapatan_bucket", "tenor",
]
WORD_TFIDF = dict(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
CHAR_TFIDF = dict(analyzer="char_wb", ngram_range=(3, 5), max_features=20000, sublinear_tf=True)
SEED = 42

PROTOCOLS = {
    "grouped_cv": "near-duplicate texts stay in one fold",
    "typo_test": "clean training text, one typo injected into about half of the test words",
    "unseen_keyword": "rows sharing a triggering rule keyword stay in one fold",
    "keyword_masked": "rule keywords removed from training and test text",
}
MODEL_NAMES = {
    "majority": "Majority class",
    "rules": "Keyword rules (no training)",
    "lr_word": "TF-IDF word + LogReg",
    "lr_char": "TF-IDF char + LogReg",
    "xgb_word": "TF-IDF word + XGBoost",
    "bimodal_xgb": "TF-IDF + tabular + XGBoost",
    "stage_only": "Funnel stage only + LogReg",
}


def load_data(path) -> pd.DataFrame:
    path = str(path)
    frame = pd.read_parquet(path) if not path.endswith(".csv") else pd.read_csv(path)
    raw = frame["reason_text_masked"].fillna("").astype(str)
    frame["clean_text"] = raw.map({u: normalize_reason_text(u) for u in raw.unique()})
    frame["label_source"] = "provided" if "reason_category" in frame else "rules"
    if "reason_category" not in frame:
        frame["reason_category"] = raw.map({u: map_weak_label(u) for u in raw.unique()})
    for col in TABULAR_COLUMNS:
        if col in frame:
            frame[col] = frame[col].fillna("MISSING").astype(str)
    return frame.reset_index(drop=True)


def rule_agreement(frame: pd.DataFrame) -> float:
    """Share of rows whose label equals the keyword rule. Near 1.0 means a circular target."""
    predicted = frame["reason_text_masked"].fillna("").astype(str).map(map_weak_label)
    return float((predicted == frame["reason_category"]).mean())


def _union(parent: list, a: int, b: int) -> None:
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    parent[root(a)] = root(b)


def _flatten(parent: list) -> np.ndarray:
    out = []
    for i in range(len(parent)):
        while parent[i] != i:
            i = parent[i]
        out.append(i)
    return np.asarray(out)


def near_duplicate_groups(texts, threshold: float = 0.90, chunk: int = 2000) -> np.ndarray:
    """Group id per row; texts with char n-gram cosine >= threshold share a group.

    Work grows with the square of the number of unique texts: fine to ~100k unique
    short notes; beyond that switch to MinHash.
    """
    unique, inverse = np.unique(np.asarray(texts, dtype=str), return_inverse=True)
    parent = list(range(len(unique)))
    if any(unique):
        x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(unique)
        for start in range(0, len(unique), chunk):
            sim = (x[start:start + chunk] @ x.T).tocoo()
            for i, j, value in zip(sim.row + start, sim.col, sim.data):
                if j > i and value >= threshold:
                    _union(parent, i, j)
    return _flatten(parent)[inverse]


def mask_keywords(text: str) -> str:
    for _, patterns in RULE_PATTERNS:
        for pattern in patterns:
            text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def keyword_groups(texts, groups: np.ndarray) -> np.ndarray:
    """Merge near-duplicate groups that are triggered by the same rule keyword."""
    parent = list(range(len(texts)))
    first_of: dict = {}
    for i, (text, group) in enumerate(zip(texts, groups)):
        matches = [p for _, patterns in RULE_PATTERNS for p in patterns if p.search(text)]
        keys = [("near_dup", group)] + ([("keyword", matches[0].pattern)] if matches else [])
        for key in keys:
            _union(parent, i, first_of.setdefault(key, i))
    return _flatten(parent)


def add_typos(text: str, rng: np.random.Generator, rate: float = 0.5) -> str:
    """Swap, drop or double one inner character in some words of four or more letters."""
    words = text.split()
    for i, word in enumerate(words):
        if len(word) < 4 or rng.random() >= rate:
            continue
        k = int(rng.integers(1, len(word) - 1))
        kind = rng.integers(3)
        if kind == 0:
            words[i] = word[:k] + word[k + 1] + word[k] + word[k + 2:]
        elif kind == 1:
            words[i] = word[:k] + word[k + 1:]
        else:
            words[i] = word[:k] + word[k] + word[k:]
    return " ".join(words)


def _build(name: str, tabular: list):
    if name.startswith("lr"):
        vec = TfidfVectorizer(**(CHAR_TFIDF if name == "lr_char" else WORD_TFIDF))
        return Pipeline([("tfidf", vec), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    if name == "stage_only":
        pre = ColumnTransformer([("tab", OneHotEncoder(handle_unknown="ignore"), ["lost_stage"])])
        return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    from xgboost import XGBClassifier

    clf = XGBClassifier(tree_method="hist", n_estimators=200, max_depth=6, learning_rate=0.1,
                        random_state=SEED, n_jobs=1)
    if name == "xgb_word":
        return Pipeline([("tfidf", TfidfVectorizer(**WORD_TFIDF)), ("clf", clf)])
    pre = ColumnTransformer([
        ("text", TfidfVectorizer(**WORD_TFIDF), "clean_text"),
        ("tab", OneHotEncoder(handle_unknown="ignore"), tabular),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def _predict(name, train, test, tabular):
    if name == "majority":
        return np.full(len(test), train["reason_category"].mode()[0], dtype=object)
    if name == "rules":
        return test["clean_text"].map(map_weak_label).to_numpy()
    encoder = LabelEncoder()
    y = encoder.fit_transform(train["reason_category"])
    model = _build(name, tabular)
    if name in ("stage_only", "bimodal_xgb"):
        columns = ["clean_text"] + tabular
    else:
        columns = "clean_text"
    fit_args = {}
    if name.endswith(("xgb", "xgb_word")):
        fit_args["clf__sample_weight"] = compute_sample_weight("balanced", y)
    model.fit(train[columns], y, **fit_args)
    return encoder.inverse_transform(model.predict(test[columns]))


def _models_for(protocol: str, tabular: list, models) -> list:
    names = [m for m in models if m in MODEL_NAMES]
    if not tabular:
        names = [m for m in names if m != "bimodal_xgb"]
    if "lost_stage" not in tabular:
        names = [m for m in names if m != "stage_only"]
    if protocol != "grouped_cv":
        names = [m for m in names if m not in ("majority", "stage_only")]
    if protocol in ("unseen_keyword", "keyword_masked"):
        names = [m for m in names if m != "rules"]
    return names


def evaluate(frame: pd.DataFrame, repeats: int = 20, folds: int = 5,
             models=tuple(MODEL_NAMES), protocols=tuple(PROTOCOLS)):
    """Return (scores per repeat, out-of-fold predictions of grouped_cv)."""
    tabular = [c for c in TABULAR_COLUMNS if c in frame]
    near = near_duplicate_groups(frame["clean_text"])
    by_keyword = keyword_groups(frame["clean_text"], near)
    labels = sorted(frame["reason_category"].unique())
    scores, predictions = [], {}
    for protocol in protocols:
        data = frame
        if protocol == "keyword_masked":
            data = frame.assign(clean_text=frame["clean_text"].map(mask_keywords))
        groups = by_keyword if protocol == "unseen_keyword" else near
        names = _models_for(protocol, tabular, models)
        for repeat in range(repeats):
            seed = SEED + repeat
            rng = np.random.default_rng(seed)
            splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
            out = {name: np.empty(len(data), dtype=object) for name in names}
            for train_idx, test_idx in splitter.split(data, data["reason_category"], groups):
                train, test = data.iloc[train_idx], data.iloc[test_idx]
                if protocol == "typo_test":
                    test = test.assign(clean_text=[add_typos(t, rng) for t in test["clean_text"]])
                for name in names:
                    out[name][test_idx] = _predict(name, train, test, tabular)
            for name, pred in out.items():
                truth = data["reason_category"]
                scores.append({
                    "protocol": protocol, "model": name, "repeat": repeat,
                    "accuracy": accuracy_score(truth, pred),
                    "macro_f1": f1_score(truth, pred, labels=labels, average="macro", zero_division=0),
                    "weighted_f1": f1_score(truth, pred, average="weighted", zero_division=0),
                })
                if protocol == "grouped_cv":
                    predictions.setdefault(name, []).append(pred)
    return pd.DataFrame(scores), predictions


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and 2.5th to 97.5th percentile over repeats.

    The range shows sensitivity to how the rows are split. It is not a confidence
    interval for performance on new data.
    """
    def low(s):
        return s.quantile(0.025)

    def high(s):
        return s.quantile(0.975)

    table = scores.groupby(["protocol", "model"], sort=False)[["accuracy", "macro_f1", "weighted_f1"]]
    table = table.agg(["mean", low, high])
    table.columns = [f"{metric}_{stat}" for metric, stat in table.columns]
    table = table.reset_index()
    table.insert(2, "model_name", table["model"].map(MODEL_NAMES))
    return table.round(4)
