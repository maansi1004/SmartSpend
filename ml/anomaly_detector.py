"""
SmartSpend - Anomaly Detector

Flags unusually expensive transactions and explains why.

Design:
  * Recurring payments (rent, SIP, subscriptions) are recognised and excluded, so the
    largest *expected* payments are not reported as anomalies.
  * Baselines are robust (median and MAD of log-amounts) so past anomalies do not
    inflate the "normal" range, and they are computed at the most specific level with
    enough history: same merchant -> same category -> all spending. Comparing a petrol
    refill with other petrol refills (not with ₹80 auto rides) removes most false alarms.
  * Titles are first grouped into merchants by DBSCAN (ml/merchant_clustering.py), so
    "SWIGGY*BLR" and "UPI/DR/.../SWIGGY/ICIC" share one merchant history.
  * Isolation Forest runs on scale-free features (robust z-scores, new-merchant flag,
    cyclic day-of-week) instead of raw amounts and an ordinal category id. It acts as a
    second opinion that lets moderately unusual amounts through when the overall pattern
    is also unusual.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

import config
from database.db_manager import DatabaseManager
from ml.merchant_clustering import MerchantClusterer
from ml.recurring import amount_matches, find_recurring_patterns, match_pattern
from ml.text_utils import merchant_key

MODEL_SCHEMA_VERSION = 3
MAD_TO_SIGMA = 0.6745  # robust z = 0.6745 * (x - median) / MAD  (Iglewicz & Hoaglin)


def _robust_stats(log_amounts: np.ndarray, amounts: np.ndarray) -> Dict[str, float]:
    med = float(np.median(log_amounts))
    return {
        "n": int(len(log_amounts)),
        "median_log": med,
        "mad": float(np.median(np.abs(log_amounts - med))),
        "median_amount": float(np.median(amounts)),
    }


class AnomalyDetector:
    """Recurring-aware, robust-statistics anomaly detector with an Isolation Forest second opinion."""

    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path or config.ML_CONFIG["anomaly_model_path"])
        cfg = config.ML_CONFIG
        self.z_threshold = cfg["robust_z_threshold"]
        self.z_support = cfg["robust_z_with_ml_support"]
        self.min_excess = cfg["min_anomaly_excess"]
        self.min_ratio = cfg["min_anomaly_ratio"]
        self.min_merchant_n = cfg["min_merchant_history"]
        self.min_category_n = cfg["min_category_history"]

        self.isolation_forest: Optional[IsolationForest] = None
        self.merchant_stats: Dict[str, Dict[str, Any]] = {}
        self.category_stats: Dict[str, Dict[str, float]] = {}
        self.global_stats: Optional[Dict[str, float]] = None
        self.recurring: List[Dict[str, Any]] = []
        self.merchants: Optional[MerchantClusterer] = None
        self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        if not self.model_path.exists():
            return
        try:
            data = joblib.load(self.model_path)
            if data.get("schema") == MODEL_SCHEMA_VERSION and data.get("sklearn") == sklearn.__version__:
                self.isolation_forest = data["model"]
                self.merchant_stats = data["merchant_stats"]
                self.category_stats = data["category_stats"]
                self.global_stats = data["global_stats"]
                self.recurring = data["recurring"]
                self.merchants = data.get("merchants")
        except Exception:
            pass  # stale or corrupted file: stays unfitted until fit_from_database runs

    def save_model(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "schema": MODEL_SCHEMA_VERSION, "sklearn": sklearn.__version__,
            "model": self.isolation_forest, "merchant_stats": self.merchant_stats,
            "category_stats": self.category_stats, "global_stats": self.global_stats,
            "recurring": self.recurring, "merchants": self.merchants,
        }, self.model_path)

    @property
    def is_fitted(self) -> bool:
        return self.global_stats is not None

    # ------------------------------------------------------------------ fitting
    @staticmethod
    def _load_history(db: DatabaseManager) -> pd.DataFrame:
        rows = db.fetch_all("""
            SELECT id, title, amount, category, date FROM expenses
            WHERE category != 'Salary / Income' AND amount > 0
        """)
        df = pd.DataFrame(rows, columns=["id", "title", "amount", "category", "date"])
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df.dropna(subset=["date"])

    def fit(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Fits baselines + Isolation Forest on a history DataFrame (title, amount, category, date)."""
        if len(df) < 10:
            return {"status": "insufficient_data", "count": int(len(df))}

        df = df.copy()
        self.merchants = MerchantClusterer().fit(df["title"])
        df["title"] = df["title"].map(self.merchants.canonical)
        self.recurring = find_recurring_patterns(df)
        df["key"] = df["title"].map(merchant_key)
        df["is_recurring"] = [
            (p := match_pattern(self.recurring, t)) is not None and amount_matches(p, a)
            for t, a in zip(df["title"], df["amount"])
        ]
        base = df[~df["is_recurring"]]
        if len(base) < 10:
            base = df
        base = base.assign(log_amount=np.log(base["amount"].astype(float)))

        self.global_stats = _robust_stats(base["log_amount"].values, base["amount"].values)
        self.category_stats = {
            cat: _robust_stats(g["log_amount"].values, g["amount"].values)
            for cat, g in base.groupby("category")
        }
        self.merchant_stats = {
            key: {**_robust_stats(g["log_amount"].values, g["amount"].values),
                  "title": str(g["title"].iloc[-1])}
            for key, g in base.groupby("key") if key
        }

        X = np.array([self._features(a, c, t, d) for a, c, t, d in
                      zip(base["amount"], base["category"], base["title"], base["date"])])
        self.isolation_forest = IsolationForest(n_estimators=200, contamination="auto", random_state=42)
        self.isolation_forest.fit(X)
        self.save_model()
        return {"status": "trained", "samples": int(len(df)), "baseline_samples": int(len(base)),
                "recurring_payments": len(self.recurring), "categories_profiled": len(self.category_stats),
                "merchants_profiled": len(self.merchant_stats)}

    def fit_from_database(self, db: DatabaseManager) -> Dict[str, Any]:
        return self.fit(self._load_history(db))

    # ------------------------------------------------------------------ scoring helpers
    def _baseline(self, category: str, title: Optional[str]):
        """Most specific baseline with enough history: merchant -> category -> global."""
        key = merchant_key(title) if title else ""
        m = self.merchant_stats.get(key)
        if m and m["n"] >= self.min_merchant_n:
            return m, f"'{m['title']}'", config.ML_CONFIG["mad_floor_merchant"]
        c = self.category_stats.get(category)
        if c and c["n"] >= self.min_category_n:
            return c, f"'{category}'", config.ML_CONFIG["mad_floor_category"]
        return self.global_stats, "all spending", config.ML_CONFIG["mad_floor_global"]

    def _z(self, amount: float, stats: Dict[str, float], floor: float) -> float:
        return MAD_TO_SIGMA * (np.log(amount) - stats["median_log"]) / max(stats["mad"], floor)

    def _features(self, amount: float, category: str, title: Optional[str], date) -> List[float]:
        cat = self.category_stats.get(category) or self.global_stats
        z_cat = self._z(amount, cat, config.ML_CONFIG["mad_floor_category"])
        stats, _, floor = self._baseline(category, title)
        z_specific = self._z(amount, stats, floor)
        key = merchant_key(title) if title else ""
        is_new = 0.0 if (key in self.merchant_stats and self.merchant_stats[key]["n"] >= 2) else 1.0
        dow = pd.Timestamp(date).dayofweek if pd.notnull(date) else 0
        return [z_cat, z_specific, is_new, np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)]

    @staticmethod
    def _result(is_anomaly, severity, reason, method, score=0.0):
        return {"is_anomaly": is_anomaly, "severity": severity, "reason": reason,
                "method": method, "score": round(float(score), 4)}

    # ------------------------------------------------------------------ public API
    def evaluate_transaction(self, amount: float, category: str, date_str: str,
                             currency_sym: str = "₹", title: Optional[str] = None) -> Dict[str, Any]:
        if category == "Salary / Income" or amount <= 0:
            return self._result(False, "Normal", "Normal transaction", "Rule-Based")
        if not self.is_fitted:
            return self._result(False, "Normal", "Not enough history to judge yet.", "Insufficient history")
        if title and self.merchants is not None:
            title = self.merchants.canonical(title)

        # 1. Recurring payments: expected unless the amount jumped
        pattern = match_pattern(self.recurring, title)
        if pattern is not None:
            if amount_matches(pattern, amount) or amount < pattern["amount"]:
                return self._result(False, "Normal", f"Matches your recurring payment '{pattern['title']}'.",
                                    "Recurring payment")
            ratio = amount / pattern["amount"]
            return self._result(
                True, "High" if ratio >= 2 else "Medium",
                f"Recurring payment '{pattern['title']}' is {ratio:.1f}x its usual amount "
                f"({currency_sym}{pattern['amount']:,.0f}).",
                "Recurring payment change")

        # 2. Robust statistics against the most specific baseline
        stats, scope, floor = self._baseline(category, title)
        z = self._z(amount, stats, floor)
        typical = stats["median_amount"]
        ratio = amount / typical if typical > 0 else 1.0
        # Only overspends that matter to a person: at least ₹300 and 1.75x above typical
        big_enough = (amount - typical) >= self.min_excess and ratio >= self.min_ratio

        # 3. Isolation Forest second opinion on scale-free features
        ml_outlier, ml_score = False, 0.0
        if self.isolation_forest is not None:
            try:
                x = np.array([self._features(amount, category, title, pd.to_datetime(date_str, errors="coerce"))])
                ml_score = float(self.isolation_forest.decision_function(x)[0])
                ml_outlier = ml_score < 0
            except Exception:
                pass

        stat_outlier = z >= self.z_threshold and big_enough
        supported = ml_outlier and z >= self.z_support and big_enough
        if not (stat_outlier or supported):
            return self._result(False, "Normal", "Within your usual spending range.", "Normal", ml_score)

        severity = "High" if (ratio >= 4 or z >= 2 * self.z_threshold or (stat_outlier and ml_outlier)) else "Medium"
        method = ("Robust statistics + Isolation Forest" if ml_outlier
                  else "Robust statistics (median/MAD)")
        reason = (f"Amount {currency_sym}{amount:,.2f} is {ratio:.1f}x higher than your typical "
                  f"{scope} spend ({currency_sym}{typical:,.0f}).")
        return self._result(True, severity, reason, method, ml_score)

    def scan_and_tag_database(self, db: DatabaseManager, currency_sym: str = "₹") -> int:
        """Refits on all history, then re-scores and tags every expense."""
        self.fit_from_database(db)
        rows = db.fetch_all("SELECT id, title, amount, category, date FROM expenses;")
        flagged = 0
        for r in rows:
            res = self.evaluate_transaction(r["amount"], r["category"], r["date"], currency_sym, title=r["title"])
            if res["is_anomaly"]:
                flagged += 1
                db.execute_query("UPDATE expenses SET is_anomaly = 1, anomaly_reason = ? WHERE id = ?;",
                                 (res["reason"], r["id"]))
            else:
                db.execute_query("UPDATE expenses SET is_anomaly = 0, anomaly_reason = NULL WHERE id = ?;",
                                 (r["id"],))
        return flagged
