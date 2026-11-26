"""
SmartSpend - Machine Learning: Smart Category Classifier

Hybrid categoriser for transaction descriptions:
  1. Merchant lookup: exact known-merchant keywords (high precision, e.g. "zepto" -> Groceries).
  2. ML model: word (1-2 gram) + character (2-5 gram) TF-IDF features -> Multinomial
     Naive Bayes (alpha=0.1). Character n-grams make the model robust to spelling variants
     and unseen merchant names ("dmart"/"d-mart", "pharmeasy"/"pharmacy").
     Chosen on training-data cross-validation (`python -m ml.evaluate`): Naive Bayes ties
     Logistic Regression and Linear SVM on accuracy but has better-calibrated confidence
     (lower log-loss), which matters because the app only shows confident suggestions.

Training data = every file in TRAINING_SOURCES that exists (seed corpus, your labelled
real statements, optional augmented rows) plus the user's own labelled, non-demo
transactions in the app. Adding a file retrains the model automatically on next start.
Quality is measured on a separate held-out set (ml/data/category_test.csv) by
`python -m ml.evaluate`, and on the user's own most recent entries at retrain time.
"""

import csv
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

import config
from database.db_manager import DatabaseManager
from ml.text_utils import normalize_text

DATA_DIR = Path(__file__).resolve().parent / "data"
MODEL_SCHEMA_VERSION = 4
MIN_ROWS_FOR_HOLDOUT = 100   # below this a 20% holdout is too small to report
USER_SAMPLE_WEIGHT = 1.0  # weight of the user's own labels; 1 beat 3 in simulated imports (ml.evaluate)

# Training files in ml/data/ and how much each example counts. Optional files are used
# when present, so adding data = dropping a file in (see tools/). Test files are never
# listed here.
TRAINING_SOURCES = [
    ("category_train.csv", 1.0),            # hand-written seed corpus (always present)
    ("real_train.csv", 2.0),                # your labelled bank/UPI statements (tools/add_labelled_data.py)
    ("category_train_augmented.csv", 0.5),  # generated rows (tools/augment_corpus.py); down-weighted
]

# Known merchants -> category. Built only from merchants in the TRAINING corpus, so the
# held-out test set still measures generalisation. Ambiguous merchants are left out
# (e.g. "amazon" can be Shopping or Prime Video).
MERCHANT_RULES: Dict[str, str] = {
    # Food & Dining
    "swiggy": "Food & Dining", "zomato": "Food & Dining", "dominos": "Food & Dining",
    "mcdonalds": "Food & Dining", "kfc": "Food & Dining", "starbucks": "Food & Dining",
    "subway": "Food & Dining", "pizza hut": "Food & Dining", "burger king": "Food & Dining",
    "eatsure": "Food & Dining", "chai point": "Food & Dining", "haldirams": "Food & Dining",
    "barbeque nation": "Food & Dining", "cafe coffee day": "Food & Dining", "baskin robbins": "Food & Dining",
    # Groceries (longer keys are checked first, so "swiggy instamart" beats "swiggy")
    "swiggy instamart": "Groceries", "instamart": "Groceries", "bigbasket": "Groceries", "blinkit": "Groceries",
    "zepto": "Groceries", "dmart": "Groceries", "d mart": "Groceries", "jiomart": "Groceries",
    "reliance fresh": "Groceries", "country delight": "Groceries", "natures basket": "Groceries",
    "spencers": "Groceries", "big bazaar": "Groceries",
    # Transportation
    "uber": "Transportation", "ola": "Transportation", "rapido": "Transportation", "irctc": "Transportation",
    "indigo": "Transportation", "fastag": "Transportation", "redbus": "Transportation",
    "namma yatri": "Transportation", "indian oil": "Transportation", "hpcl": "Transportation",
    "air india": "Transportation", "prtc": "Transportation",
    # Housing & Rent
    "nobroker": "Housing & Rent",
    # Utilities & Bills
    "bescom": "Utilities & Bills", "pspcl": "Utilities & Bills", "bses": "Utilities & Bills",
    "tata power": "Utilities & Bills", "jiofiber": "Utilities & Bills", "tata play": "Utilities & Bills",
    "indane": "Utilities & Bills", "act fibernet": "Utilities & Bills", "bsnl": "Utilities & Bills",
    "airtel": "Utilities & Bills", "jio": "Utilities & Bills", "igl": "Utilities & Bills",
    # Entertainment
    "netflix": "Entertainment", "spotify": "Entertainment", "hotstar": "Entertainment",
    "bookmyshow": "Entertainment", "pvr": "Entertainment", "inox": "Entertainment", "steam": "Entertainment",
    "youtube premium": "Entertainment", "sonyliv": "Entertainment", "zee5": "Entertainment",
    "jiocinema": "Entertainment", "prime video": "Entertainment",
    # Shopping
    "flipkart": "Shopping", "myntra": "Shopping", "ajio": "Shopping", "ikea": "Shopping",
    "decathlon": "Shopping", "meesho": "Shopping", "reliance digital": "Shopping", "lenskart": "Shopping",
    "westside": "Shopping", "pantaloons": "Shopping", "vijay sales": "Shopping",
    # Healthcare
    "apollo pharmacy": "Healthcare", "netmeds": "Healthcare", "1mg": "Healthcare", "pharmeasy": "Healthcare",
    "practo": "Healthcare", "lal pathlabs": "Healthcare",
    # Personal Care
    "urban company": "Personal Care", "nykaa": "Personal Care", "cult fit": "Personal Care",
    "cultfit": "Personal Care", "mamaearth": "Personal Care",
    # Education
    "udemy": "Education", "coursera": "Education", "unacademy": "Education", "leetcode": "Education",
    "geeksforgeeks": "Education", "nptel": "Education",
    # Investments
    "zerodha": "Investments", "groww": "Investments", "upstox": "Investments", "kuvera": "Investments",
    "smallcase": "Investments", "wazirx": "Investments", "sip": "Investments", "ppf": "Investments",
    "nps": "Investments", "elss": "Investments",
    # Other
    "atm": "Other Expense", "atw": "Other Expense", "cash withdrawal": "Other Expense",
}
_RULE_KEYS = sorted(MERCHANT_RULES, key=len, reverse=True)


def load_corpus(filename: str) -> List[Tuple[str, str]]:
    """Loads a labelled (text, category) CSV from ml/data/."""
    with open(DATA_DIR / filename, newline="", encoding="utf-8") as f:
        return [(r["text"], r["category"]) for r in csv.DictReader(f)]


def load_training_corpus() -> Tuple[List[str], List[str], List[float]]:
    """All available training sources, with per-example weights."""
    texts, labels, weights = [], [], []
    for filename, weight in TRAINING_SOURCES:
        if (DATA_DIR / filename).exists():
            rows = load_corpus(filename)
            texts += [t for t, _ in rows]
            labels += [c for _, c in rows]
            weights += [weight] * len(rows)
    return texts, labels, weights


def training_data_fingerprint() -> str:
    """Changes whenever a training file is added, removed or edited -> triggers a retrain."""
    h = hashlib.sha256()
    for filename, weight in TRAINING_SOURCES:
        path = DATA_DIR / filename
        if path.exists():
            h.update(f"{filename}:{weight}:".encode())
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


def match_merchant_rule(text: str) -> Optional[str]:
    """Returns the category of the longest known merchant keyword found in the text."""
    padded = f" {normalize_text(text)} "
    for key in _RULE_KEYS:
        if f" {key} " in padded:
            return MERCHANT_RULES[key]
    return None


def build_pipeline(clf=None) -> Pipeline:
    """Word + char TF-IDF features feeding a classifier (default: Multinomial Naive Bayes)."""
    features = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize_text, ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize_text, analyzer="char_wb",
                                 ngram_range=(2, 5), sublinear_tf=True)),
    ])
    return Pipeline([("features", features), ("clf", clf if clf is not None else MultinomialNB(alpha=0.1))])


class CategoryClassifier:
    """Hybrid merchant-rule + TF-IDF/Naive Bayes transaction categoriser."""

    def __init__(self, model_path: Optional[Path] = None, use_rules: bool = True):
        self.model_path = Path(model_path or config.ML_CONFIG["category_model_path"])
        self.use_rules = use_rules
        self.pipeline: Optional[Pipeline] = None
        self._load_or_train_initial()

    # ------------------------------------------------------------------ persistence
    def _load_or_train_initial(self) -> None:
        if self.model_path.exists():
            try:
                payload = joblib.load(self.model_path)
                if (isinstance(payload, dict)
                        and payload.get("schema") == MODEL_SCHEMA_VERSION
                        and payload.get("sklearn") == sklearn.__version__
                        and payload.get("data") == training_data_fingerprint()):
                    self.pipeline = payload["pipeline"]
                    return
            except Exception:
                pass  # corrupted / incompatible / stale -> retrain below

        self.pipeline = self._fit([], [])
        self.save_model()

    def save_model(self) -> None:
        if self.pipeline is not None:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"schema": MODEL_SCHEMA_VERSION, "sklearn": sklearn.__version__,
                         "data": training_data_fingerprint(), "pipeline": self.pipeline}, self.model_path)

    # ------------------------------------------------------------------ training
    @staticmethod
    def _fit(user_texts: List[str], user_labels: List[str]) -> Pipeline:
        texts, labels, weights = load_training_corpus()
        texts = texts + list(user_texts)
        labels = labels + list(user_labels)
        weights = np.r_[weights, np.full(len(user_texts), USER_SAMPLE_WEIGHT)]
        pipe = build_pipeline()
        pipe.fit(texts, labels, clf__sample_weight=weights)
        return pipe

    def train_on_database(self, db: DatabaseManager, holdout_fraction: float = 0.2) -> Dict[str, Any]:
        """
        Retrains on all training files + the user's own labelled transactions.
        Synthetic demo rows (is_demo = 1) are excluded: training on generated templates
        would only teach the model to recognise its own generator. Imported rows whose
        category was the model's own unreviewed guess (label_source = 'model') are excluded
        too: learning from its own guesses would only reinforce its mistakes.

        If the user has >= 100 labelled rows, accuracy is first measured on their most
        recent 20% (a time-based holdout the model has not seen), then the model is
        refit on everything. With fewer rows the holdout is too small to mean anything
        (one unseen merchant in 9 rows swings the score by 30+ points).
        """
        rows = db.fetch_all("""
            SELECT title, notes, category, date FROM expenses
            WHERE category IS NOT NULL AND category != '' AND is_demo = 0
              AND (label_source IS NULL OR label_source != 'model')
            ORDER BY date ASC, id ASC
        """)
        texts = [f"{r['title']} {r['notes'] or ''}".strip() for r in rows]
        labels = [r["category"] for r in rows]

        holdout_accuracy = None
        holdout_size = 0
        if len(rows) >= MIN_ROWS_FOR_HOLDOUT:
            cut = int(len(rows) * (1 - holdout_fraction))
            model = self._fit(texts[:cut], labels[:cut])
            previous, self.pipeline = self.pipeline, model
            preds = [self.predict(t)["predicted_category"] for t in texts[cut:]]
            self.pipeline = previous
            holdout_size = len(preds)
            holdout_accuracy = round(100.0 * float(np.mean([p == y for p, y in zip(preds, labels[cut:])])), 1)

        self.pipeline = self._fit(texts, labels)
        self.save_model()
        return {
            "total_samples": len(load_training_corpus()[0]) + len(texts),
            "user_samples": len(texts),
            "classes": list(self.pipeline.classes_),
            "holdout_accuracy": holdout_accuracy,
            "holdout_size": holdout_size,
        }

    # ------------------------------------------------------------------ inference
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Returns predicted_category, confidence (0-100), top_predictions (top 3) and
        source ("merchant_rule" or "model").
        """
        if self.pipeline is None:
            self._load_or_train_initial()
        return predict_with(self.pipeline, text, self.use_rules)


def predict_with(pipeline: Pipeline, text: str, use_rules: bool = True) -> Dict[str, Any]:
    """Prediction with any fitted pipeline: merchant rule first, then the model."""
    cleaned = (text or "").strip()
    if not normalize_text(cleaned):
        return {"predicted_category": "Other Expense", "confidence": 0.0,
                "top_predictions": [], "source": "empty"}
    probs = pipeline.predict_proba([cleaned])[0]
    classes = pipeline.classes_
    order = np.argsort(probs)[::-1]
    ranked = [{"category": str(classes[i]), "confidence": round(float(probs[i]) * 100.0, 1)} for i in order]

    rule_cat = match_merchant_rule(cleaned) if use_rules else None
    if rule_cat:
        rest = [r for r in ranked if r["category"] != rule_cat][:2]
        top = [{"category": rule_cat, "confidence": 95.0}] + rest
        return {"predicted_category": rule_cat, "confidence": 95.0,
                "top_predictions": top, "source": "merchant_rule"}

    return {"predicted_category": ranked[0]["category"], "confidence": ranked[0]["confidence"],
            "top_predictions": ranked[:3], "source": "model", "all": ranked}
