"""
SmartSpend - Active learning for statement import.

Goal: categorise a whole bank statement while asking the user as few questions as possible.

  1. Group rows by merchant (DBSCAN merchant clustering): one answer labels every
     transaction of that merchant ("label propagation").
  2. Predict every row with the classifier (merchant rules + Naive Bayes).
  3. Ask about the merchant group with the most uncertainty in total:
         score = sum over the group's rows of (1 - confidence)
     ("density-weighted uncertainty sampling": an uncertain merchant with 12 rows beats an
     uncertain one-off). Groups where every row is already confident are never asked.
  4. After each answer, retrain with the answer added and re-predict, so one answer can
     also fix similar merchants. At most 3 distinct spellings per answer are added: adding
     all of them (15+ for a frequent merchant) skewed Naive Bayes' class priors and made
     other predictions worse (measured in `python -m ml.evaluate`).
  5. When no uncertain merchant is left, the user may continue in "review" mode: the
     remaining merchants, least confident first. This catches confident mistakes, such as
     "District by Zomato" (an events app) predicted as Food via the "zomato" rule.

Every final label records its source: 'user' (answered), 'propagated' (same merchant as an
answer) or 'model' (confident guess, not reviewed). Model guesses are not used for training.
"""

from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import config
from ml.category_classifier import CategoryClassifier, predict_with
from ml.merchant_clustering import MerchantClusterer
from ml.text_utils import normalize_text

MAX_TEXTS_PER_ANSWER = 3   # more would skew Naive Bayes' class priors toward the answered category

INCOME = "Salary / Income"


class ActiveLabeler:
    def __init__(self, statement: pd.DataFrame, known_texts: Optional[List[str]] = None,
                 known_labels: Optional[List[str]] = None, threshold: Optional[float] = None):
        """
        statement: columns description, amount, date, type ('debit'/'credit').
        known_texts/labels: the user's existing labelled expenses, so the model starts personalised.
        """
        self.df = statement.reset_index(drop=True).copy()
        self.threshold = config.ML_CONFIG["suggestion_min_confidence"] if threshold is None else threshold
        self.known_texts, self.known_labels = list(known_texts or []), list(known_labels or [])
        self.clusterer = MerchantClusterer().fit(self.df["description"])
        self.df["merchant"] = self.df["description"].map(self.clusterer.canonical)
        self.groups: Dict[str, List[int]] = self.df.groupby("merchant").indices
        self.groups = {k: list(v) for k, v in self.groups.items()}
        self.labels: Dict[int, tuple] = {}          # row -> (category, source)
        self.skipped: set = set()
        self.deferred: List[str] = []
        self.answered_texts: List[str] = []
        self.answered_labels: List[str] = []
        self.questions_asked = 0
        self._refit()

    # ------------------------------------------------------------------ model
    def _refit(self) -> None:
        self.pipeline = CategoryClassifier._fit(self.known_texts + self.answered_texts,
                                                self.known_labels + self.answered_labels)
        self.pred: Dict[int, Dict[str, Any]] = {}
        for i, row in self.df.iterrows():
            if i in self.labels:
                continue
            p = predict_with(self.pipeline, row["description"])
            if row["type"] == "credit":      # money coming in: income unless the user says otherwise
                income_conf = next((r["confidence"] for r in p.get("all", p["top_predictions"])
                                    if r["category"] == INCOME), 0.0)
                p = {"predicted_category": INCOME, "confidence": max(income_conf, 70.0),
                     "top_predictions": [{"category": INCOME, "confidence": max(income_conf, 70.0)}]
                     + [r for r in p["top_predictions"] if r["category"] != INCOME][:2]}
            self.pred[i] = p

    # ------------------------------------------------------------------ questions
    def _open_rows(self, merchant: str) -> List[int]:
        return [i for i in self.groups[merchant] if i not in self.labels]

    def _score(self, merchant: str, review: bool = False) -> float:
        rows = self._open_rows(merchant)
        confs = [self.pred[i]["confidence"] for i in rows]
        if not rows or (not review and min(confs) >= self.threshold):
            return 0.0
        return float(sum(1.0 - c / 100.0 for c in confs)) + (1e-6 if review else 0.0)

    def next_question(self, review: bool = False) -> Optional[Dict[str, Any]]:
        """
        The merchant group to ask about next. Normal mode: only merchants with an uncertain
        row; None when none are left. review=True: any unanswered merchant, least confident first.
        """
        scored = [(self._score(m, review), m) for m in self.groups if m not in self.skipped]
        scored = [(s * (0.001 if m in self.deferred else 1.0), m) for s, m in scored if s > 0]
        if not scored:
            return None
        _, merchant = max(scored)
        rows = self._open_rows(merchant)
        rep = Counter(self.df.loc[rows, "description"]).most_common(1)[0][0]
        rep_row = next(i for i in rows if self.df.at[i, "description"] == rep)
        # one guess for the whole merchant: the category with the most total confidence
        votes = Counter()
        for i in rows:
            votes[self.pred[i]["predicted_category"]] += self.pred[i]["confidence"]
        guess = votes.most_common(1)[0][0]
        confidence = sum(self.pred[i]["confidence"] if self.pred[i]["predicted_category"] == guess else 0.0
                         for i in rows) / len(rows)
        suggestions = [guess] + [s["category"] for s in self.pred[rep_row]["top_predictions"] if s["category"] != guess]
        return {
            "merchant": merchant, "example": rep, "rows": len(rows),
            "total": float(self.df.loc[rows, "amount"].sum()),
            "type": self.df.at[rep_row, "type"],
            "first_date": self.df.loc[rows, "date"].min(), "last_date": self.df.loc[rows, "date"].max(),
            "guess": guess, "confidence": round(confidence, 1),
            "unsure_rows": sum(1 for i in rows if self.pred[i]["confidence"] < self.threshold),
            "suggestions": suggestions[:3],
        }

    def answer(self, merchant: str, category: str) -> None:
        rows = self._open_rows(merchant)
        if not rows:
            return
        first = rows[0]
        for i in rows:
            self.labels[i] = (category, "user" if i == first else "propagated")
        spellings = {}
        for text in self.df.loc[rows, "description"]:                    # distinct cleaned spellings
            spellings.setdefault(normalize_text(text), text)
        for text in list(spellings.values())[:MAX_TEXTS_PER_ANSWER]:
            self.answered_texts.append(text)
            self.answered_labels.append(category)
        self.questions_asked += 1
        if merchant in self.deferred:
            self.deferred.remove(merchant)
        self._refit()

    def skip(self, merchant: str) -> None:
        """Leave this merchant's rows out of the import (e.g. transfers between own accounts)."""
        self.skipped.add(merchant)
        self.questions_asked += 1

    def defer(self, merchant: str) -> None:
        """'Not sure': ask about other merchants first."""
        if merchant not in self.deferred:
            self.deferred.append(merchant)

    # ------------------------------------------------------------------ results
    def stats(self) -> Dict[str, int]:
        open_rows = [i for i in range(len(self.df))
                     if i not in self.labels and self.df.at[i, "merchant"] not in self.skipped]
        uncertain = sum(1 for i in open_rows if self.pred[i]["confidence"] < self.threshold)
        skipped_rows = sum(len(self.groups[m]) for m in self.skipped)
        return {
            "total": int(len(self.df)), "questions": self.questions_asked,
            "answered": sum(1 for v in self.labels.values() if v[1] == "user"),
            "propagated": sum(1 for v in self.labels.values() if v[1] == "propagated"),
            "auto_confident": len(open_rows) - uncertain, "uncertain": uncertain,
            "skipped": skipped_rows, "merchants": len(self.groups),
        }

    def results(self) -> pd.DataFrame:
        """Rows to import with category, label_source and confidence (skipped merchants excluded)."""
        out = self.df.copy()
        cats, sources, confs = [], [], []
        for i in range(len(out)):
            if i in self.labels:
                cats.append(self.labels[i][0]); sources.append(self.labels[i][1]); confs.append(100.0)
            else:
                cats.append(self.pred[i]["predicted_category"]); sources.append("model")
                confs.append(self.pred[i]["confidence"])
        out["category"], out["label_source"], out["confidence"] = cats, sources, confs
        return out[~out["merchant"].isin(self.skipped)].reset_index(drop=True)


def simulate(statement: pd.DataFrame, truth: List[str], strategy: str = "shipped",
             budget: int = 20, seed: int = 0) -> List[float]:
    """
    Accuracy of the final categories over the whole statement after 0..budget questions,
    with a simulated user who always answers correctly. Strategies:
      'shipped'  - merchant groups, ranked by summed uncertainty, answers propagated;
                   review mode once no uncertain merchant is left
      'random'   - merchant groups in random order, answers propagated
      'row'      - single rows by lowest confidence, no propagation (classic uncertainty sampling)
    """
    truth = np.asarray(truth)
    lab = ActiveLabeler(statement)
    rng = np.random.default_rng(seed)
    order = list(lab.groups)
    rng.shuffle(order)
    curve = []
    for step in range(budget + 1):
        res = lab.results()
        curve.append(float(np.mean(res["category"].values == truth)))
        if step == budget:
            break
        if strategy == "shipped":
            q = lab.next_question() or lab.next_question(review=True)
            if q is None:
                curve += [curve[-1]] * (budget - step)
                break
            rows = lab._open_rows(q["merchant"])
            lab.answer(q["merchant"], Counter(truth[rows]).most_common(1)[0][0])
        elif strategy == "random":
            remaining = [m for m in order if lab._open_rows(m)]
            if not remaining:
                curve += [curve[-1]] * (budget - step)
                break
            m = remaining[0]
            lab.answer(m, Counter(truth[lab._open_rows(m)]).most_common(1)[0][0])
        elif strategy == "row":
            open_rows = [i for i in range(len(lab.df)) if i not in lab.labels]
            if not open_rows:
                curve += [curve[-1]] * (budget - step)
                break
            i = min(open_rows, key=lambda r: lab.pred[r]["confidence"])
            lab.labels[i] = (truth[i], "user")
            lab.answered_texts.append(lab.df.at[i, "description"])
            lab.answered_labels.append(truth[i])
            lab._refit()
    return curve
