"""Unit tests for feature registry leakage guard. No DB, no
network.
"""

import pytest

from src.features.registry import FEATURE_IDS, FEATURE_SET_VERSION, assert_no_leakage


def test_registry_imports_cleanly_with_no_forbidden_ids():
    assert_no_leakage()  # already ran at import time -- re-running must still pass
    assert len(FEATURE_IDS) == len(set(FEATURE_IDS))  # no duplicate ids
    assert FEATURE_SET_VERSION


@pytest.mark.parametrize("bad_id", ["OWN_PRICE", "PRICE_PER_M2", "MODEL_RESIDUAL", "FAIR_PRICE_RATIO", "TARGET_RATIO"])
def test_assert_no_leakage_rejects_target_adjacent_ids(bad_id):
    with pytest.raises(ValueError, match="forbidden target-adjacent id"):
        assert_no_leakage((bad_id,))


def test_assert_no_leakage_accepts_the_real_registry_plus_a_clean_id():
    assert_no_leakage(FEATURE_IDS + ("ACC01_ROAD_WIDTH",))
