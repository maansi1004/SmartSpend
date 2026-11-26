"""
SmartSpend - Baselines for evaluation only (not used by the app).

Faithful re-implementations of the ORIGINAL v1.0 models, so `ml/evaluate.py` can measure
every change against what the project shipped, on identical data.
"""

import calendar
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------------- classifier (v1.0)
def legacy_classifier_pipeline() -> Pipeline:
    """v1.0: word TF-IDF (1-2 grams, English stop words) + Multinomial Naive Bayes."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english", sublinear_tf=True)),
        ("clf", MultinomialNB(alpha=0.1)),
    ])


# ---------------------------------------------------------------- anomaly detector (v1.0)
class LegacyAnomalyDetector:
    """v1.0: category mean/std + IQR bounds OR Isolation Forest on [amount, log, dow, category id]."""

    def fit(self, df: pd.DataFrame):
        df = df.copy()
        df["dow"] = df["date"].dt.dayofweek
        df["log_amount"] = np.log1p(df["amount"].values)
        self.stats = {}
        for cat, g in df.groupby("category"):
            a = g["amount"].values
            q1, q3 = np.percentile(a, 25), np.percentile(a, 75)
            mean, std = a.mean(), a.std() or 1.0
            self.stats[cat] = {"count": len(a), "mean": mean,
                               "upper_iqr": q3 + 1.75 * (q3 - q1), "z_bound": mean + 2.5 * std}
        self.cat_idx = {c: i for i, c in enumerate(sorted(df["category"].unique()))}
        X = np.c_[df["amount"], df["log_amount"], df["dow"], df["category"].map(self.cat_idx)]
        self.forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42).fit(X)
        return self

    def is_anomaly(self, amount: float, category: str, when) -> bool:
        s = self.stats.get(category)
        stat = bool(s and s["count"] >= 3 and (amount > s["upper_iqr"] or amount > s["z_bound"]))
        x = np.array([[amount, np.log1p(amount), pd.Timestamp(when).dayofweek, self.cat_idx.get(category, 0)]])
        return stat or self.forest.predict(x)[0] == -1


# ---------------------------------------------------------------- forecaster (v1.0)
def legacy_forecast_remaining(history: pd.DataFrame, as_of: date, end: date) -> float:
    """v1.0: Ridge on [dow, day-of-month, weekend, rolling-7d incl. same day], recursive, floor 50."""
    h = history[history["date"].dt.date <= as_of]
    d = h.groupby(h["date"].dt.date)["amount"].sum().reset_index()     # note: zero-spend days dropped
    d.columns = ["date", "amount"]
    d["date"] = pd.to_datetime(d["date"])
    d["dow"] = d["date"].dt.dayofweek
    d["dom"] = d["date"].dt.day
    d["wk"] = d["dow"].isin([4, 5, 6]).astype(int)
    d["r7"] = d["amount"].rolling(7, min_periods=1).mean()            # leaks the target
    model = Ridge(alpha=1.0, positive=True).fit(d[["dow", "dom", "wk", "r7"]].values, d["amount"].values)
    rolling, total = float(d["r7"].iloc[-1]), 0.0
    day = as_of + timedelta(days=1)
    while day <= end:
        p = max(50.0, float(model.predict([[day.weekday(), day.day, int(day.weekday() in (4, 5, 6)), rolling]])[0]))
        rolling = (rolling * 6 + p) / 7.0
        total += p
        day += timedelta(days=1)
    return total


def naive_forecast_remaining(history: pd.DataFrame, as_of: date, end: date, window: int = 56) -> float:
    """Trailing average daily spend (zero days included) x remaining days."""
    h = history[history["date"].dt.date <= as_of]
    start = h["date"].min().date()
    daily = h.groupby(h["date"].dt.date)["amount"].sum().reindex(pd.date_range(start, as_of).date, fill_value=0.0)
    return float(daily.iloc[-window:].mean()) * (end - as_of).days


def ridge_lagged_forecast_remaining(history: pd.DataFrame, as_of: date, end: date) -> float:
    """
    Candidate regression model, done properly: target = daily total, features = weekday
    one-hot + lagged 7-day and 28-day means (computed only from past days, no leakage).
    """
    h = history[history["date"].dt.date <= as_of]
    start = h["date"].min().date()
    s = h.groupby(h["date"].dt.date)["amount"].sum().reindex(pd.date_range(start, as_of).date, fill_value=0.0)
    df = pd.DataFrame({"y": s.values}, index=pd.to_datetime(s.index))
    df["lag7"] = df["y"].shift(1).rolling(7).mean()
    df["lag28"] = df["y"].shift(1).rolling(28).mean()
    df = df.dropna()
    X = np.c_[np.eye(7)[df.index.dayofweek], df["lag7"], df["lag28"]]
    model = Ridge(alpha=1.0).fit(X, df["y"].values)
    lag7, lag28 = float(s.iloc[-7:].mean()), float(s.iloc[-28:].mean())
    total, day = 0.0, as_of + timedelta(days=1)
    while day <= end:
        total += max(0.0, float(model.predict(np.r_[np.eye(7)[day.weekday()], lag7, lag28][None, :])[0]))
        day += timedelta(days=1)
    return total


def month_end(d: date) -> date:
    return date(d.year, d.month, calendar.monthrange(d.year, d.month)[1])
