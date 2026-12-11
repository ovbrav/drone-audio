"""Leakage guard: no source recording may appear in two splits."""
from pathlib import Path

import pandas as pd
import pytest

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"


@pytest.mark.parametrize("name,col", [("itu", "split"), ("itu", "split_temporal"), ("esc50", "split")])
def test_groups_do_not_cross_splits(name, col):
    if not (CACHE / f"{name}.csv").exists():
        pytest.skip("data not prepared")
    meta = pd.read_csv(CACHE / f"{name}.csv")
    per_group = meta.groupby("group")[col].nunique()
    assert (per_group == 1).all(), per_group[per_group > 1].head()
