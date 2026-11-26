"""
SmartSpend - Text utilities shared by the ML modules.

Bank and UPI descriptions are noisy ("UPI/DR/402918/ZOMATO LTD/ICIC"). Normalising them
before vectorisation removes tokens that carry no category signal (transaction ids,
bank codes, VPA handles) so the classifier and the recurring-payment matcher see the
merchant words instead.
"""

import re
from typing import Set

# Tokens that appear in UPI / NEFT / card narrations but say nothing about the category
_NOISE_TOKENS = {
    "upi", "dr", "cr", "neft", "imps", "rtgs", "pos", "ach", "nach", "txn", "ref", "payment", "pay",
    "ltd", "limited", "pvt", "private", "india", "inc",
    "hdfc", "icic", "icici", "sbin", "sbi", "yesb", "axis", "utib", "kotak", "kkbk", "pnb", "bob",
    "ybl", "okaxis", "oksbi", "okicici", "okhdfcbank", "paytm", "ibl", "apl", "axl",
}


def normalize_text(text: str) -> str:
    """Lowercase, strip UPI/bank noise and id-like tokens, keep merchant words."""
    t = (text or "").lower()
    t = t.replace("'", "").replace("’", "")
    t = re.sub(r"@[a-z0-9.]+", " ", t)          # VPA handles like swiggy@icici
    t = re.sub(r"[^a-z0-9]+", " ", t)            # punctuation -> space (d-mart -> d mart)
    tokens = []
    for tok in t.split():
        digits = sum(ch.isdigit() for ch in tok)
        if digits >= 4:                           # transaction ids, phone numbers, 9876xxxx
            continue
        if tok.isdigit() and len(tok) >= 3:       # bare long numbers
            continue
        if tok in _NOISE_TOKENS:
            continue
        if re.fullmatch(r"[a-z]{4}0[a-z0-9]{6}", tok):   # IFSC bank branch codes (yesb0yblupi, hdfc0001234)
            continue
        tokens.append(tok)
    return " ".join(tokens)


def merchant_key(title: str) -> str:
    """Stable key for grouping transactions from the same merchant / payee."""
    toks = [t for t in normalize_text(title).split() if not t.isdigit()]
    return " ".join(toks[:4])


def token_set(text: str) -> Set[str]:
    return set(normalize_text(text).split())


def token_jaccard(a: str, b: str) -> float:
    sa, sb = token_set(a), token_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
