import numpy as np
import polars as pl
import pytest

from ute import config
from ute.data import Frame, frame_from_polars
from ute.policy import Candidate, decide
from ute.train import frame_fingerprint


def test_profit_budget_eligibility_and_stable_holdout():
    rows = [
        Candidate("good", 0.1, True, 100, 1, 1),
        Candidate("negative", 0.01, True, 10, 1, 1),
        Candidate("excluded", 0.9, False, 100, 0, 0),
        Candidate("second", 0.2, True, 20, 1, 1),
    ]
    result = decide(rows, "campaign-1", 1, 0)
    assert [r["id"] for r in result if r["target"]] == ["good"]
    assert [r["reason"] for r in result] == [
        "targeted",
        "nonpositive_profit",
        "ineligible",
        "budget_exhausted",
    ]
    assert decide(rows, "campaign-1", 2, 0.5) == decide(rows, "campaign-1", 2, 0.5)


def test_zero_budget_and_duplicate_ids():
    row = Candidate("x", 0.1, True, 100, 0, 0)
    assert decide([row], "c", 0, 0)[0]["reason"] == "budget_exhausted"
    try:
        decide([row, row], "c", 1, 0)
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("duplicate IDs accepted")


def test_manual_review_and_holdout_independent_of_order():
    rows = [
        Candidate("thin", 0.02, True, 100, 1, 0),
        Candidate("strong", 0.2, True, 100, 1, 0),
        Candidate("other", 0.15, True, 100, 1, 0),
    ]
    first = decide(rows, "stable", 1, 0.3, manual_review_below_profit=5)
    second = decide(list(reversed(rows)), "stable", 1, 0.3, manual_review_below_profit=5)
    assert {r["id"]: r["reason"] for r in first} == {r["id"]: r["reason"] for r in second}
    assert sum(r["target"] for r in first) <= 1
    assert not any(r["target"] and r["review"] for r in first)


def test_fingerprint_reproducible_and_sensitive_to_data():
    def frame(value):
        return Frame(
            np.array([[value]], dtype=np.float32),
            np.array([1], dtype=np.int8),
            {"conversion": np.array([0], dtype=np.int8)},
            {},
        )

    assert frame_fingerprint(frame(1)) == frame_fingerprint(frame(1))
    assert frame_fingerprint(frame(1)) != frame_fingerprint(frame(2))
    a = frame(1)
    b = Frame(a.X, a.t, a.y, {"exposure": np.array([1], dtype=np.int8)})
    assert frame_fingerprint(a) != frame_fingerprint(b)


def test_criteo_data_contract_rejects_missing_and_invalid_columns():
    row = {name: [1.0] for name in config.FEATURES}
    row.update({name: [0] for name in ("treatment", "conversion", "visit", "exposure")})
    assert len(frame_from_polars(pl.DataFrame(row))) == 1
    with pytest.raises(ValueError, match="columns"):
        frame_from_polars(pl.DataFrame({**row, "future_feature": [1]}))
    with pytest.raises(ValueError, match="invalid feature"):
        frame_from_polars(pl.DataFrame({**row, "f0": [float("nan")]}))
    with pytest.raises(ValueError, match="invalid feature"):
        frame_from_polars(pl.DataFrame({**row, "f0": [1e100]}))
    with pytest.raises(ValueError, match="binary"):
        frame_from_polars(pl.DataFrame({**row, "treatment": [2]}))
