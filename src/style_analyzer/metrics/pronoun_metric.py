# src/style_analyzer/metrics/pronoun_usage.py
from __future__ import annotations
from typing import Any, List, Dict
from collections import Counter
import logging

from src.style_analyzer.nlp import nlp

logger = logging.getLogger(__name__)

# Canonical targets used for manual choice (unchanged).
TARGETS: Dict[str, Dict[str, float]] = {
    "1stSingular": {"1st_singular": 0.60, "1st_plural": 0.20, "2nd_person": 0.20, "3rd_person": 0.00},
    "1stPlural":  {"1st_singular": 0.20, "1st_plural": 0.60, "2nd_person": 0.20, "3rd_person": 0.00},
    "2ndPerson":  {"1st_singular": 0.20, "1st_plural": 0.25, "2nd_person": 0.55, "3rd_person": 0.00},
    "3rdPerson":  {"1st_singular": 0.05, "1st_plural": 0.05, "2nd_person": 0.10, "3rd_person": 0.80},
    "Mixed":      {"1st_singular": 0.34, "1st_plural": 0.33, "2nd_person": 0.33, "3rd_person": 0.00},
}

_ALLOWED_TARGET_KEYS = set(TARGETS.keys())


class PronounUsageMetric:
    """
    - normalize(value): accepts only TARGETS keys (e.g., "Mixed", "1stPlural").
    - infer(posts): runs original calculation and returns the *verbalized* text block.
    - describe(value): if value is a TARGET key → generate rules from TARGETS;
                       otherwise assume it's already the verbalized text from inference.

    Canonical storage policy (string):
      * user-provided → one of TARGETS keys (e.g., "Mixed")
      * inferred      → the full verbalized text (same text as before)
    """

    key = "pronoun_usage"
    inferable = True
    default = "Mixed"

    # ---------------- public API ----------------

    @classmethod
    def normalize(cls, value: Any) -> str:
        """
        Accept user-provided canonical value.
        Only accepts TARGETS keys; raises on anything else.
        """
        logger.debug(f"Normalizing pronoun usage value: {value}")
        if value is None:
            logger.error("Pronoun usage value cannot be None")
            raise ValueError("pronoun_usage cannot be None")
        v = str(value).strip()
        if v not in _ALLOWED_TARGET_KEYS:
            logger.error(f"Unsupported pronoun usage value: {value!r}")
            raise ValueError(f"Unsupported pronoun_usage: {value!r}")
        logger.debug(f"Successfully normalized pronoun usage to: {v}")
        return v

    async def infer(self, posts: List[str]) -> str:
        """
        Run your original calculation and return the *verbalized* text.
        This keeps previous behavior for soft constraints.
        """
        logger.debug(f"Starting pronoun usage inference on {len(posts)} posts")
        calc = _PronounCalculator(posts)
        calc.calculate()
        result = calc.verbalize()
        logger.debug(f"Pronoun usage inference completed, result length: {len(result)}")
        return result

    @classmethod
    def describe(cls, value: str) -> str:
        """
        Human-readable description:
          - If `value` is a TARGET key → produce rules from TARGETS (manual choice).
          - Otherwise, assume `value` is already a verbalized string (inference) and return as-is.
        """
        if value in _ALLOWED_TARGET_KEYS:
            # Manual target → convert to verbal rules using the same logic as before
            return _verbalize_from_targets(value)
        # Inferred text already contains measurements + rules
        return value


# ---------------- Internal: original logic kept as-is ----------------

class _PronounCalculator:
    def __init__(self, posts: List[str]):
        self.posts = posts
        self.counts = Counter()
        self.total = 0
        self.total_words = 0
        self.density_per_100w = 0.0

        # Thresholds (tunable) — keep your previous values
        self._min_strong_claims = 20
        self._min_confident_claims = 50
        self._dominance_ratio = 3.0

    # ---- utilities (unchanged) ----
    def _density_band(self, density: float) -> str:
        if density < 2:
            return "low"
        if density <= 6:
            return "medium"
        return "high"

    def _distribution_band(self, ratio: float, bucket: str) -> str:
        if bucket == "1st_plural":
            if ratio < 0.20: return "light"
            if ratio <= 0.40: return "moderate"
            return "heavy"
        elif bucket == "1st_singular":
            if ratio < 0.15: return "light"
            if ratio <= 0.35: return "moderate"
            return "heavy"
        elif bucket == "2nd_person":
            if ratio < 0.15: return "light"
            if ratio <= 0.35: return "moderate"
            return "heavy"
        else:  # 3rd_person
            if ratio < 0.20: return "light"
            if ratio <= 0.35: return "moderate"
            return "heavy"

    def _generate_pronoun_balance_rules(self, ratios: dict) -> str:
        rules = []
        fp = ratios.get("1st_plural", 0.0)
        fs = ratios.get("1st_singular", 0.0)

        if fp >= 0.40 and fs <= 0.20:
            rules.append(f"for every 1 'I/my', use at least {int(self._dominance_ratio)} 'we/our'")
        elif fs >= 0.35:
            rules.append("use 'I/my' regularly; avoid substituting 'we' unless accurate")

        sp = ratios.get("2nd_person", 0.0)
        if sp >= 0.35:
            rules.append("address the reader often (you/your ~1 per sentence)")
        elif 0.15 <= sp < 0.35:
            rules.append("address the reader occasionally (you/your ~1 every 2–3 sentences)")
        elif sp > 0:
            rules.append("keep direct address light (you/your ≤1 every 5 sentences)")

        tp = ratios.get("3rd_person", 0.0)
        if tp >= 0.35:
            rules.append("reference entities (it/its/they) frequently; minimize I/you framing")
        elif tp < 0.20:
            rules.append("limit third-person references; prefer direct framing")

        if not rules:
            rules.append("maintain measured distribution and density within ±5 percentage points")

        return "Pronoun balance: " + "; ".join(rules) + "."

    # ---- main calculation (unchanged) ----
    def calculate(self) -> "_PronounCalculator":
        self.counts.clear()
        self.total = 0
        self.total_words = 0
        self.density_per_100w = 0.0

        prp_like = {"PRP", "PRP$"}
        first_singular = {"i", "me", "my", "mine", "myself"}
        first_plural = {"we", "us", "our", "ours", "ourselves"}
        second_person = {"you", "your", "yours", "yourself", "yourselves"}
        third_person = {
            "he", "him", "his", "she", "her", "hers",
            "they", "them", "their", "theirs", "themselves",
            "it", "its", "itself"
        }

        for doc in nlp().pipe(self.posts):
            self.total_words += sum(1 for t in doc if t.is_alpha)
            for token in doc:
                if token.tag_ in prp_like:
                    p = token.text.lower()
                    if p in first_singular:
                        self.counts["1st_singular"] += 1
                    elif p in first_plural:
                        self.counts["1st_plural"] += 1
                    elif p in second_person:
                        self.counts["2nd_person"] += 1
                    elif p in third_person:
                        self.counts["3rd_person"] += 1

        self.total = sum(self.counts.values())
        if self.total_words > 0:
            self.density_per_100w = round((self.total / self.total_words) * 100, 3)

        return self

    def verbalize(self) -> str:
        if self.total == 0:
            return (
                "Measurements: density low (0.0/100 words), "
                "no personal pronouns detected. Pronoun balance: avoid personal pronouns."
            )

        ratios = {k: v / self.total for k, v in self.counts.items()}
        density_band = self._density_band(self.density_per_100w)
        bands = {
            k: self._distribution_band(ratios.get(k, 0.0), k)
            for k in ["1st_singular", "1st_plural", "2nd_person", "3rd_person"]
        }
        pct = {k: int(round(ratios.get(k, 0.0) * 100)) for k in ratios}

        measurements = (
            f"Measurements: density {density_band} "
            f"({self.density_per_100w}/100 words); "
            f"we/our {bands['1st_plural']} ({pct.get('1st_plural', 0)}%), "
            f"you/your {bands['2nd_person']} ({pct.get('2nd_person', 0)}%), "
            f"third-person (it/its/they) {bands['3rd_person']} ({pct.get('3rd_person', 0)}%), "
            f"I/my {bands['1st_singular']} ({pct.get('1st_singular', 0)}%)."
        )

        pronoun_balance = self._generate_pronoun_balance_rules(ratios)
        return measurements + " " + pronoun_balance


# ---- manual target → rules (reuses original logic) ----

def _verbalize_from_targets(target_key: str) -> str:
    if target_key not in TARGETS:
        return target_key
    targets = TARGETS[target_key]
    # Convert to ratios and reuse the same rule generator
    calc = _PronounCalculator(posts=[])
    ratios = {
        "1st_singular": targets["1st_singular"],
        "1st_plural":   targets["1st_plural"],
        "2nd_person":   targets["2nd_person"],
        "3rd_person":   targets["3rd_person"],
    }
    return calc._generate_pronoun_balance_rules(ratios)