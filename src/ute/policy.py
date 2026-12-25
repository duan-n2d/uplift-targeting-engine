"""Deterministic, auditable decisions for a single campaign batch.

The caller supplies economics and eligibility. Criteo scores are ad-effect estimates;
using this policy for vouchers requires a separately validated retail model.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    id: str
    uplift: float
    eligible: bool
    margin: float
    voucher_cost: float
    contact_cost: float

    @property
    def expected_incremental_profit(self) -> float:
        return self.uplift * self.margin - self.voucher_cost - self.contact_cost


def _holdout(id: str, campaign_id: str, share: float) -> bool:
    digest = hashlib.sha256(f"{campaign_id}\0{id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < share


def decide(
    candidates: list[Candidate],
    campaign_id: str,
    budget: int,
    holdout_share: float,
    manual_review_below_profit: float = 0,
) -> list[dict]:
    """Rank profitable eligible candidates, reserve stable holdout, enforce a hard send cap.

    ``budget`` is an absolute count for this complete batch. The caller must deduplicate
    IDs and submit the whole campaign audience; separate batches do not share a cap.
    """
    if (
        not campaign_id
        or not 0 <= holdout_share < 1
        or budget < 0
        or not math.isfinite(manual_review_below_profit)
        or manual_review_below_profit < 0
    ):
        raise ValueError("invalid campaign policy")
    ids = [c.id for c in candidates]
    if any(not id for id in ids) or len(set(ids)) != len(ids):
        raise ValueError("candidate IDs must be present and unique")
    for c in candidates:
        if any(
            not math.isfinite(v) or v < 0 for v in (c.margin, c.voucher_cost, c.contact_cost)
        ) or not math.isfinite(c.uplift):
            raise ValueError("uplift and economics must be finite; economics nonnegative")
    results = []
    for c in candidates:
        profit = c.expected_incremental_profit
        reason = (
            "ineligible"
            if not c.eligible
            else "holdout"
            if _holdout(c.id, campaign_id, holdout_share)
            else "nonpositive_profit"
            if profit <= 0
            else "manual_review"
            if profit < manual_review_below_profit
            else "eligible_for_ranking"
        )
        results.append(
            {
                "id": c.id,
                "uplift": c.uplift,
                "expected_incremental_profit": profit,
                "target": False,
                "reason": reason,
                "review": reason == "manual_review",
            }
        )
    ranked = sorted(
        (r for r in results if r["reason"] == "eligible_for_ranking"),
        key=lambda r: (-r["expected_incremental_profit"], r["id"]),
    )
    for i, r in enumerate(ranked):
        r["target"] = i < budget
        r["reason"] = "targeted" if i < budget else "budget_exhausted"
    return results
