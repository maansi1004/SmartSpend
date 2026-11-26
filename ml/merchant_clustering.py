"""
SmartSpend - Merchant name clustering (DBSCAN).

Statements spell one shop many ways ("Swiggy food delivery", "UPI/DR/402918/SWIGGY/ICIC",
"SWIGGY*BLR", "Swigy order"). Grouping them matters because the anomaly detector and the
recurring-payment detector compare a payment with *the same merchant's* history.

Method
  1. Reduce each title to a merchant "core": normalise (strip UPI/bank noise), drop city
     names and generic words ("order", "payment", "ltd"), keep the first 3 tokens.
     Descriptive words are also LEARNED from the data: a word that follows many different
     first words ("dinner" in "Zomato dinner", "KFC dinner", "Barbeque dinner") describes the
     purchase, not the merchant; "instamart" only ever follows "swiggy", so it is kept.
     Without this, DBSCAN chains different merchants together through shared words.
  2. Character 2-4-gram TF-IDF vectors (robust to typos and squashed names like "TATAPOWER").
  3. DBSCAN with cosine distance. DBSCAN needs no preset number of merchants, and with
     min_samples=1 a merchant seen once simply forms its own group.
  4. Typo pass: a core that DBSCAN left on its own joins the most similar other core if
     their spelling similarity (difflib ratio) is >= 0.85 ("idian oil" -> "indian oil").
     Short typos share too few character n-grams for TF-IDF to catch; look-alike brands stay
     well below 0.85 (Tata Play vs Tata Power = 0.63). Only names of 5+ letters with the
     same first letter are compared, which stops "Ajio" being read as a typo of "Jio".
  5. Bank-name pass: bank narrations carry the merchant's registered name; people add
     descriptions when typing. A typed title whose first words match a name seen in bank
     narrations joins it ("D-Mart monthly supermarket haul" -> "dmart"); the longest match
     wins, so "Swiggy Instamart groceries" goes to "swiggy instamart", not "swiggy".
  eps (the max distance to be "the same merchant") is chosen on validation data by
  `python -m ml.evaluate`: too large merges look-alikes (Swiggy vs Swiggy Instamart).
"""

import difflib
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from ml.text_utils import normalize_text

_GENERIC = {
    # cities and airport codes that appear in POS / card narrations
    "bangalore", "bengaluru", "blr", "mumbai", "bom", "delhi", "del", "new", "pune", "pnq",
    "chandigarh", "ixc", "patiala", "pat", "hyderabad", "hyd", "chennai", "maa", "kolkata", "ccu",
    # words that describe the payment, not the merchant
    "order", "orders", "payment", "purchase", "bill", "online", "store", "india", "pvt", "ltd",
    "limited", "private", "food", "delivery", "the",
}


def _tokens(title: str, extra_generic=frozenset()) -> List[str]:
    raw = normalize_text(title).split()
    joined = []                      # "d mart" -> "dmart", "h m" -> "hm" (short next word only)
    i = 0
    while i < len(raw):
        if len(raw[i]) == 1 and raw[i].isalpha():
            if i + 1 < len(raw) and len(raw[i + 1]) <= 4:
                joined.append(raw[i] + raw[i + 1])
                i += 2
            else:
                i += 1               # a stray letter ("ACH D- ZERODHA") carries no merchant information
            continue
        joined.append(raw[i])
        i += 1
    seen, toks = set(), []
    for w in joined:
        # UPI IDs repeat the shop name squashed ("sharma kirana ... sharmakirana@ybl"): drop the copy
        squashed = "".join(toks)
        if len(w) >= 4 and toks and (squashed.startswith(w) or (len(squashed) >= 4 and w.startswith(squashed))):
            continue
        if w in _GENERIC or w in extra_generic or w.isdigit() or w in seen:
            continue
        seen.add(w)
        toks.append(w)
    return toks


def merchant_core(title: str, extra_generic=frozenset()) -> str:
    """'POS SWIGGY BANGALORE' -> 'swiggy';  'UPI-ZOMATO-zomato@ybl' -> 'zomato'."""
    toks = _tokens(title, extra_generic)
    return " ".join(toks[:3]) or normalize_text(title) or (title or "").strip().lower()


_BANK_STYLE = re.compile(r"^(UPI|POS|NEFT|IMPS|ACH|NACH)\b|[*@]|^[^a-z]*$")


def looks_like_bank_narration(title: str) -> bool:
    """'UPI/DR/..', 'POS ..', 'SWIGGY*BLR', 'x@ybl' or ALL CAPS: written by the bank, not typed by a person."""
    return bool(_BANK_STYLE.search((title or "").strip()))


def learn_descriptive_words(titles: Iterable[str], min_heads: int = 3) -> frozenset:
    """Words that appear after >= min_heads different first words are descriptions, not brands."""
    heads: Dict[str, set] = {}
    for t in titles:
        toks = _tokens(t)
        for w in toks[1:]:
            heads.setdefault(w, set()).add(toks[0])
    return frozenset(w for w, h in heads.items() if len(h) >= min_heads)


TYPO_RATIO = 0.85


def _typo_ok(a: str, b: str) -> bool:
    """Only compare spellings that could plausibly be typos of each other (Ajio is not a Jio typo)."""
    return len(a) >= 5 and len(b) >= 5 and a[0] == b[0]


class MerchantClusterer:
    """Groups transaction titles into merchants with DBSCAN over char n-gram TF-IDF."""

    def __init__(self, eps: Optional[float] = None):
        self.eps = config.ML_CONFIG["merchant_cluster_eps"] if eps is None else eps
        self.vectorizer: Optional[TfidfVectorizer] = None
        self._cores: List[str] = []
        self._vectors = None
        self._core_to_label: Dict[str, int] = {}
        self.label_name: Dict[int, str] = {}
        self.descriptive: frozenset = frozenset()

    # ------------------------------------------------------------------ fitting
    def fit(self, titles: Iterable[str]) -> "MerchantClusterer":
        titles = [t for t in titles if t]
        self.descriptive = learn_descriptive_words(titles)
        core_counts = Counter(merchant_core(t, self.descriptive) for t in titles)
        self._cores = list(core_counts)
        if not self._cores:
            return self
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self._vectors = self.vectorizer.fit_transform(self._cores)
        labels = DBSCAN(eps=self.eps, min_samples=1, metric="cosine").fit_predict(self._vectors)
        labels = self._merge_typos(labels)
        bank_cores = {merchant_core(t, self.descriptive) for t in titles if looks_like_bank_narration(t)}
        labels = self._merge_by_bank_name(labels, bank_cores)
        self._core_to_label = dict(zip(self._cores, labels))
        # display name of a group: the bank's registered name if seen, else the most frequent core
        for label in set(labels):
            members = [c for c, l in self._core_to_label.items() if l == label]
            best = max(members, key=lambda c: (c in bank_cores, core_counts[c], -len(c)))
            self.label_name[int(label)] = best.title()
        return self

    def _merge_typos(self, labels: np.ndarray) -> np.ndarray:
        labels = labels.copy()
        sizes = Counter(labels)
        for i, core in enumerate(self._cores):
            if sizes[labels[i]] != 1:
                continue
            best, best_ratio = None, TYPO_RATIO
            for j, other in enumerate(self._cores):
                if j != i and labels[j] != labels[i] and _typo_ok(core, other):
                    r = difflib.SequenceMatcher(None, core, other).ratio()
                    if r >= best_ratio:
                        best, best_ratio = j, r
            if best is not None:
                sizes[labels[i]] -= 1
                labels[i] = labels[best]
                sizes[labels[best]] += 1
        return labels

    def _merge_by_bank_name(self, labels: np.ndarray, bank_cores: set) -> np.ndarray:
        labels = labels.copy()
        index = {c: i for i, c in enumerate(self._cores)}
        for i, core in enumerate(self._cores):
            toks = core.split()
            if core in bank_cores or len(toks) < 2:
                continue
            for n in range(len(toks) - 1, 0, -1):          # longest bank name first
                prefix = " ".join(toks[:n])
                if prefix in bank_cores and prefix in index:
                    labels[i] = labels[index[prefix]]
                    break
        return labels

    # ------------------------------------------------------------------ lookup
    def canonical(self, title: str) -> str:
        """Display name of the merchant group this title belongs to (new merchants map to themselves)."""
        core = merchant_core(title, self.descriptive)
        if core in self._core_to_label:
            return self.label_name[int(self._core_to_label[core])]
        if self.vectorizer is not None and self._vectors is not None and self._vectors.shape[0]:
            v = self.vectorizer.transform([core])
            if v.nnz:
                sims = (self._vectors @ v.T).toarray().ravel()   # rows are L2-normalised -> cosine
                i = int(np.argmax(sims))
                if 1.0 - sims[i] <= self.eps:
                    return self.label_name[int(self._core_to_label[self._cores[i]])]
        close = difflib.get_close_matches(core, [c for c in self._cores if _typo_ok(core, c)],
                                          n=1, cutoff=TYPO_RATIO)
        if close:
            return self.label_name[int(self._core_to_label[close[0]])]
        return core.title()

    def groups(self, titles: Iterable[str]) -> Dict[str, List[str]]:
        """{merchant display name: [distinct original titles]} for titles seen at fit time."""
        out: Dict[str, List[str]] = {}
        for t in dict.fromkeys(titles):
            out.setdefault(self.canonical(t), []).append(t)
        return out
