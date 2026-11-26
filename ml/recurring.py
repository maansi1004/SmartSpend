"""
SmartSpend - Recurring payment detection.

Rent, SIPs, subscriptions and bills are large but *expected*. Treating them like ordinary
spending causes two failures: the anomaly detector flags every rent payment, and the
forecaster smears a once-a-month payment across every day. This module finds payments
that repeat on a regular cadence with a stable amount so both models can handle them
separately.
"""

from datetime import date, timedelta
import calendar
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from ml.text_utils import merchant_key, token_jaccard

CADENCES = {
    # name: (min median gap, max median gap, tolerance per gap in days)
    "monthly": (26, 35, 5),
    "weekly": (6, 8, 1),
}
MIN_OCCURRENCES = 3
MAX_AMOUNT_CV = 0.15        # amounts must be stable (coefficient of variation)
MIN_REGULAR_SHARE = 0.7     # share of gaps that must fit the cadence
AMOUNT_TOLERANCE = 0.20     # a new payment within +-20% of the usual amount counts as the same bill


def find_recurring_patterns(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    df needs columns: title, amount, category, date (datetime64).
    Returns one dict per detected recurring payment.
    """
    if df.empty:
        return []
    work = df.copy()
    work["key"] = work["title"].map(merchant_key)
    patterns = []
    for key, g in work.groupby("key"):
        if not key or len(g) < MIN_OCCURRENCES:
            continue
        g = g.sort_values("date")
        gaps = g["date"].diff().dt.days.dropna().values
        if len(gaps) == 0:
            continue
        med_gap = float(np.median(gaps))
        amounts = g["amount"].values.astype(float)
        cv = float(np.std(amounts) / np.mean(amounts)) if np.mean(amounts) > 0 else 1.0
        for cadence, (lo, hi, tol) in CADENCES.items():
            if not (lo <= med_gap <= hi):
                continue
            regular = float(np.mean(np.abs(gaps - med_gap) <= tol))
            if regular >= MIN_REGULAR_SHARE and cv <= MAX_AMOUNT_CV:
                patterns.append({
                    "key": key,
                    "title": str(g["title"].iloc[-1]),
                    "category": str(g["category"].mode().iloc[0]),
                    "amount": float(np.median(amounts)),
                    "cadence": cadence,
                    "day_of_month": int(np.median(g["date"].dt.day)),
                    "weekday": int(g["date"].dt.dayofweek.mode().iloc[0]),
                    "last_date": g["date"].max().date(),
                    "count": int(len(g)),
                })
            break
    return patterns


def match_pattern(patterns: Iterable[Dict[str, Any]], title: Optional[str],
                  amount: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Returns the recurring pattern this payment belongs to (same payee), if any."""
    if not title:
        return None
    key = merchant_key(title)
    for p in patterns:
        if p["key"] == key:
            return p
    return None


def amount_matches(pattern: Dict[str, Any], amount: float) -> bool:
    return abs(amount - pattern["amount"]) <= AMOUNT_TOLERANCE * pattern["amount"]


def matches_table_entry(entry: Dict[str, Any], title: str, category: str, amount: float) -> bool:
    """Fuzzy match between a logged expense and a row of the recurring_expenses table."""
    return (entry["category"] == category
            and abs(amount - entry["amount"]) <= 0.10 * entry["amount"]
            and token_jaccard(entry["title"], title) >= 0.3)


def _month_due_date(year: int, month: int, day: int) -> date:
    return date(year, month, min(day, calendar.monthrange(year, month)[1]))


def scheduled_recurring(patterns: List[Dict[str, Any]], history: pd.DataFrame,
                        as_of: date, end: date, stale_after_days: int = 45) -> List[Dict[str, Any]]:
    """
    Expected recurring payments in (as_of, end]. A monthly payment that has not been
    paid yet this month but whose usual day has passed is scheduled for tomorrow.
    Patterns not seen for `stale_after_days` are treated as cancelled.
    """
    out = []
    keys = history["title"].map(merchant_key) if not history.empty else pd.Series(dtype=str)
    for p in patterns:
        if (as_of - p["last_date"]).days > stale_after_days:
            continue
        if p["cadence"] == "monthly":
            y, m = as_of.year, as_of.month
            while date(y, m, 1) <= end:
                due = _month_due_date(y, m, p["day_of_month"])
                paid = ((keys == p["key"]) & (history["date"].dt.year == y)
                        & (history["date"].dt.month == m)).any() if not history.empty else False
                if not paid:
                    when = due if due > as_of else as_of + timedelta(days=1)
                    if when <= end:
                        out.append({"date": when, "title": p["title"], "amount": p["amount"],
                                    "category": p["category"]})
                y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        else:  # weekly
            nxt = p["last_date"] + timedelta(days=7)
            while nxt <= as_of:
                nxt += timedelta(days=7)
            while nxt <= end:
                out.append({"date": nxt, "title": p["title"], "amount": p["amount"], "category": p["category"]})
                nxt += timedelta(days=7)
    return out
