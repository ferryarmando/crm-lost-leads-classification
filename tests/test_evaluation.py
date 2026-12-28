import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.gold_set import bootstrap, draw_sample
from src.evaluation import keyword_groups, mask_keywords, near_duplicate_groups


def test_near_duplicates_share_a_group():
    groups = near_duplicate_groups(["angsuran tidak sesuai", "angsuran tidak sesuai", "unit indent lama"])
    assert groups[0] == groups[1] != groups[2]


def test_mask_keywords_removes_rule_tokens_only():
    assert mask_keywords("angsuran terlalu besar") == "terlalu besar"


def test_keyword_groups_merge_rows_with_same_trigger():
    texts = ["angsuran besar", "revisi angsuran", "unit indent"]
    groups = keyword_groups(texts, np.arange(3))
    assert groups[0] == groups[1] != groups[2]


def test_draw_sample_weights_restore_unique_population():
    texts = [f"angsuran {i}" for i in range(90)] + [f"fraud {i}" for i in range(5)] + [f"lain {i}" for i in range(30)]
    frame = pd.DataFrame({"reason_text_masked": texts, "clean_text": texts})
    sample = draw_sample(frame, 40)
    assert len(sample) == 40
    assert sample["clean_text"].is_unique
    assert (sample["rule_label"] == "FRAUD_DAN_HUKUM").sum() == 5
    assert np.isclose(sample["weight"].sum(), len(texts))


def test_bootstrap_perfect_prediction():
    result = bootstrap(["a", "b", "a"], ["a", "b", "a"], [1, 2, 3], n_boot=50)
    assert result["accuracy"] == (1.0, 1.0, 1.0)
