"""
SmartSpend - Weekly spending patterns (K-Means).

Groups your past weeks into a few "week types" (e.g. "Typical week", "Heavy · Groceries-led")
and tells you which type the current week resembles.

Features per full week (Mon-Sun); recurring payments (rent, SIP) and one-off large
purchases are excluded first:
  * log of discretionary spend and number of transactions (how much)
  * share of spend on 4 broad groups: eating out & fun, essentials, shopping, travel (what on)
  * share of transactions on Fri-Sun (when)
Broad groups instead of all 13 categories: with ~25 weeks of data, 13 noisy share columns
drowned the signal (validation ARI ~0 vs ~0.4 with groups; see `python -m ml.evaluate`).
Standardised, then K-Means for k = 2..5. k is chosen by silhouette score. If even the best
silhouette is below 0.25 the weeks have no real structure, and the app says so instead of
inventing groups. Cluster names come from the centroids: size vs your median week, plus the
category that is most over-represented compared with your average week.
"""

from datetime import date, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
from ml.merchant_clustering import MerchantClusterer
from ml.recurring import amount_matches, find_recurring_patterns, match_pattern


GROUPS = {
    "Food & Dining": "Eating out & fun", "Entertainment": "Eating out & fun",
    "Groceries": "Essentials", "Utilities & Bills": "Essentials", "Healthcare": "Essentials",
    "Personal Care": "Essentials", "Shopping": "Shopping", "Transportation": "Travel",
}
GROUP_NAMES = ["Eating out & fun", "Essentials", "Shopping", "Travel"]


def weekly_features(history: pd.DataFrame, as_of: Optional[date] = None,
                    include_partial_last: bool = False) -> pd.DataFrame:
    """One row per Mon-Sun week. Only complete weeks unless include_partial_last."""
    from ml.spending_forecaster import SpendingForecaster   # local import: avoids a cycle

    df = history[history["category"] != "Salary / Income"].copy()
    if df.empty:
        return pd.DataFrame()
    df["title"] = df["title"].map(MerchantClusterer().fit(df["title"]).canonical)
    patterns = find_recurring_patterns(df)
    recurring = [(p := match_pattern(patterns, t)) is not None and amount_matches(p, a)
                 for t, a in zip(df["title"], df["amount"])]
    df = df[~np.array(recurring, dtype=bool)]
    df, _ = SpendingForecaster._drop_one_offs(df)
    if df.empty:
        return pd.DataFrame()
    df["week"] = (df["date"] - pd.to_timedelta(df["date"].dt.dayofweek, unit="D")).dt.normalize()
    df["group"] = df["category"].map(GROUPS).fillna("Other")
    by_week = df.groupby("week")
    out = pd.DataFrame({"total": by_week["amount"].sum(), "transactions": by_week.size().astype(float)})
    for g in GROUP_NAMES:
        out[f"share:{g}"] = (df[df["group"] == g].groupby("week")["amount"].sum()
                             .reindex(out.index, fill_value=0.0) / out["total"])
    out["weekend_share"] = (df[df["date"].dt.dayofweek >= 4].groupby("week").size()
                            .reindex(out.index, fill_value=0) / out["transactions"])

    first = df["date"].min().normalize()
    first_full = first + pd.Timedelta(days=(7 - first.dayofweek) % 7)          # first Monday
    end = pd.Timestamp(as_of or df["date"].max().date())
    last_monday = end - pd.Timedelta(days=end.dayofweek)
    keep = out.index >= first_full
    keep &= (out.index <= last_monday) if include_partial_last else (out.index < last_monday)
    return out[keep].fillna(0.0)


class SpendingPatterns:
    """K-Means over weekly spending vectors, with silhouette-based choice of k."""

    def __init__(self, random_state: int = 42):
        cfg = config.ML_CONFIG
        self.min_weeks = cfg["pattern_min_weeks"]
        self.k_range = cfg["pattern_k_range"]
        self.min_silhouette = cfg["pattern_min_silhouette"]
        self.random_state = random_state
        self.reset()

    def reset(self):
        self.status, self.k, self.silhouette = "not_fitted", None, None
        self.silhouette_by_k: Dict[int, float] = {}
        self.columns: List[str] = []
        self.scaler = self.model = None
        self.names: Dict[int, str] = {}
        self.weeks = pd.DataFrame()

    def _matrix(self, feats: pd.DataFrame) -> np.ndarray:
        X = feats.reindex(columns=self.columns, fill_value=0.0).copy()
        X["total"] = np.log1p(X["total"])
        return X.values

    def fit(self, history: pd.DataFrame, as_of: Optional[date] = None) -> Dict[str, Any]:
        self.reset()
        feats = weekly_features(history, as_of)
        if len(feats) < self.min_weeks:
            self.status = "insufficient_data"
            return {"status": self.status, "weeks": len(feats), "required": self.min_weeks}
        self.columns = list(feats.columns)
        self.scaler = StandardScaler().fit(self._matrix(feats))
        Z = self.scaler.transform(self._matrix(feats))

        lo, hi = self.k_range
        best = None
        for k in range(lo, min(hi, len(feats) - 1) + 1):
            km = KMeans(n_clusters=k, n_init=20, random_state=self.random_state).fit(Z)
            if len(set(km.labels_)) < 2:
                continue
            score = float(silhouette_score(Z, km.labels_))
            self.silhouette_by_k[k] = round(score, 3)
            if best is None or score > best[0]:
                best = (score, k, km)
        if best is None or best[0] < self.min_silhouette:
            self.status = "no_structure"
            self.silhouette = round(best[0], 3) if best else None
            return {"status": self.status, "weeks": len(feats), "silhouette": self.silhouette,
                    "silhouette_by_k": self.silhouette_by_k}

        self.silhouette, self.k, self.model = round(best[0], 3), best[1], best[2]
        self.status = "fitted"
        self.weeks = feats.assign(cluster=self.model.labels_)
        self._name_clusters(feats)
        return {"status": self.status, "weeks": len(feats), "k": self.k, "silhouette": self.silhouette,
                "silhouette_by_k": self.silhouette_by_k}

    def _name_clusters(self, feats: pd.DataFrame) -> None:
        median_total = float(feats["total"].median()) or 1.0
        share_cols = [c for c in self.columns if c.startswith("share:")]
        overall = feats[share_cols].mean()
        for c in range(self.k):
            members = feats[self.model.labels_ == c]
            ratio = float(members["total"].median()) / median_total
            size = "Light" if ratio < 0.8 else ("Heavy" if ratio > 1.25 else "Typical")
            lift = (members[share_cols].mean() - overall).sort_values(ascending=False)
            name = f"{size} week"
            if len(lift) and lift.iloc[0] > 0.08:
                name += f" · {lift.index[0].split(':', 1)[1]}"
            if members["weekend_share"].mean() - feats["weekend_share"].mean() > 0.1:
                name += " · weekend-heavy"
            if name in self.names.values():
                name += f" ({c + 1})"
            self.names[c] = name

    def summary(self) -> List[Dict[str, Any]]:
        """One entry per week type: name, how many weeks, typical spend, top categories."""
        if self.status != "fitted":
            return []
        out = []
        share_cols = [c for c in self.columns if c.startswith("share:")]
        for c, name in self.names.items():
            members = self.weeks[self.weeks["cluster"] == c]
            top = members[share_cols].mean().sort_values(ascending=False).head(3)
            out.append({
                "cluster": c, "name": name, "weeks": int(len(members)),
                "median_total": round(float(members["total"].median()), 2),
                "top_categories": [(k.split(":", 1)[1], round(float(v) * 100, 1)) for k, v in top.items()],
            })
        return sorted(out, key=lambda d: -d["weeks"])

    def classify_current_week(self, history: pd.DataFrame, today: Optional[date] = None
                              ) -> Optional[Dict[str, Any]]:
        """Which week type the current (partial) week resembles; needs >= 3 days of the week."""
        if self.status != "fitted":
            return None
        today = today or date.today()
        days = today.weekday() + 1
        if days < 3:
            return None
        start = pd.Timestamp(today - timedelta(days=today.weekday()))
        feats = weekly_features(history[history["date"] <= pd.Timestamp(today)], as_of=today,
                                include_partial_last=True)
        if feats.empty or start not in feats.index:
            return None
        row = feats.loc[[start]].copy()
        row[["total", "transactions"]] = row[["total", "transactions"]] * 7.0 / days   # full-week pace
        cluster = int(self.model.predict(self.scaler.transform(self._matrix(row)))[0])
        return {"name": self.names[cluster], "days_observed": days,
                "projected_week_total": round(float(row["total"].iloc[0]), 2)}
