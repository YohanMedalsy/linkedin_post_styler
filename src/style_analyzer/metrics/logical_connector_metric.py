# src/style_analyzer/metrics/logical_connector_metric.py
from __future__ import annotations
import re
import json
from pathlib import Path
from collections import Counter, defaultdict
import logging
from typing import Any, Dict, List, Optional, Tuple
from deprecated import deprecated

from src.style_analyzer.nlp import nlp

logger = logging.getLogger(__name__)

@deprecated(version="3.0", reason="This metric is no longer used in voice profile analysis. It will be removed in a future version.")
class LogicalConnectorMetric:
    """
    **DEPRECATED**: This metric is deprecated and will be removed in a future version.
    It is no longer used in the voice profile analysis.
    
    Rich metric with diagnostics:

    - Tracks total hits per category and top phrases per category.
    - Longest-match, no-overlap within a sentence; per-sentence de-duplication.
    - Tiny-sample guard: stricter prevalence cutoff when < 20 sentences.

    Canonical value returned by normalize()/infer():
      {
        "levels": { "<category>": "rare" | "occasional" | "common", ... },
        "connectors_per_sentence": float,
        "_diagnostics": {  # Internal use for describe()
          "total_sentences": int,
          "connector_usage": { "<category>": int, ... },
          "connector_phrases": { "<category>": { "<phrase>": int, ... }, ... }
        }
      }

    Diagnostics (for describe()):
      - connector_usage[cat]        → total matches for the category
      - connector_phrases[cat][p]   → counts for each exact phrase
      - total_sentences, connectors_per_sentence
    """

    key = "logical_connectors"
    inferable = True
    default = {"levels": {}, "connectors_per_sentence": 0.0}

    _LEVELS = {"rare", "occasional", "common"}

    # Prevalence bands (fraction of sentences containing ≥1 connector of the category)
    _RARE_MAX = 0.05
    _OCC_MAX  = 0.20
    _RARE_MAX_TINY = 0.10   # when total_sentences < 20

    # For describe(): how many hits are needed to be “prominent”
    _PROMINENCE_MIN_COUNT = 3

    def __init__(self, connector_file_path: Optional[str] = None) -> None:
        # Diagnostics (populated by infer())
        self.connector_usage: Counter[str] = Counter()
        self.connector_phrases: Dict[str, Counter[str]] = defaultdict(Counter)
        self.total_sentences: int = 0
        self.connectors_per_sentence: float = 0.0

        # Static data
        self.connector_dict = self._load_connectors(connector_file_path)
        self._lookup = self._build_lookup(max_len=6)  # {n: {phrase: category}}, longest→shortest

    # ---------- public interface ----------

    @classmethod
    def normalize(cls, value: Any) -> Dict[str, Any]:
        """
        Validate a user-provided canonical dict:
          {"levels": { "<category>": "rare|occasional|common", ... },
           "connectors_per_sentence": float}
        Unknown categories are ignored for forward compatibility.
        """
        if not isinstance(value, dict):
            raise ValueError("logical_connectors must be a dict")

        out: Dict[str, Any] = {"levels": {}}

        levels = value.get("levels", {})
        if not isinstance(levels, dict):
            raise ValueError("'levels' must be a dict")

        for cat, lvl in levels.items():
            if lvl is None:
                continue
            lv = str(lvl).strip().lower()
            if lv not in cls._LEVELS:
                raise ValueError(f"Invalid level for '{cat}': {lvl!r}")
            out["levels"][cat] = lv

        cps = value.get("connectors_per_sentence", 0.0)
        try:
            cps_val = float(cps)
        except Exception:
            raise ValueError(f"Invalid connectors_per_sentence: {cps!r}")
        if cps_val < 0:
            raise ValueError("connectors_per_sentence must be >= 0")
        out["connectors_per_sentence"] = cps_val

        return out

    async def infer(self, posts: List[str], max_n: int = 4) -> Optional[Dict[str, Any]]:
        """
        Compute canonical levels + overall density; fill diagnostics for describe().
        """
        logger.debug(f"Starting logical connector inference on {len(posts)} posts")
        
        texts = [p for p in posts if p and p.strip()]
        if not texts:
            logger.warning("No usable texts found for logical connector inference")
            return None

        # reset diagnostics
        self.connector_usage.clear()
        self.connector_phrases.clear()
        self.total_sentences = 0
        self.connectors_per_sentence = 0.0

        max_len = min(max_n, max(self._lookup.keys(), default=1))

        total_hits = 0
        # For prevalence: how many sentences had ≥1 connector for each category
        sent_has_cat: Counter[str] = Counter()

        for post in texts:
            doc = nlp()(self._clean(post))  # clean → doc
            for sent in doc.sents:
                self.total_sentences += 1
                tokens = [t.text for t in sent if not t.is_punct and not t.is_space]

                consumed = set()     # token indices already used by a match
                seen_phrases = set() # avoid double-counting same phrase within the sentence
                seen_cats_this_sentence = set()

                for n_len in range(max_len, 0, -1):  # longest → shortest
                    phrase_map = self._lookup.get(n_len)
                    if not phrase_map or n_len > len(tokens):
                        continue

                    for i in range(len(tokens) - n_len + 1):
                        if any(j in consumed for j in range(i, i + n_len)):
                            continue

                        gram = " ".join(tokens[i:i + n_len])

                        # disambiguate solo "as" unless part of known patterns
                        if gram == "as" and (
                            i + 1 >= len(tokens) or tokens[i + 1] not in {"a", "the", "long", "soon", "result"}
                        ):
                            continue

                        cat = phrase_map.get(gram)
                        if not cat:
                            continue

                        if gram not in seen_phrases:
                            # record hit
                            self.connector_usage[cat] += 1
                            self.connector_phrases[cat][gram] += 1
                            seen_phrases.add(gram)
                            seen_cats_this_sentence.add(cat)
                            total_hits += 1
                            # mark tokens as consumed (no overlaps)
                            consumed.update(range(i, i + n_len))

                # mark categories present in this sentence (for prevalence)
                for cat in seen_cats_this_sentence:
                    sent_has_cat[cat] += 1

        if self.total_sentences == 0:
            return None

        self.connectors_per_sentence = round(total_hits / self.total_sentences, 3)

        # prevalence → levels
        rare_cutoff = self._RARE_MAX_TINY if self.total_sentences < 20 else self._RARE_MAX

        def level_from_prev(prev: float) -> str:
            if prev < rare_cutoff:
                return "rare"
            if prev < self._OCC_MAX:
                return "occasional"
            return "common"

        levels: Dict[str, str] = {}
        for cat in self.connector_dict.keys():
            prev = (sent_has_cat.get(cat, 0) / self.total_sentences)
            levels[cat] = level_from_prev(prev)

        return {
            "levels": levels,
            "connectors_per_sentence": self.connectors_per_sentence,
            # Include diagnostic data for describe()
            "_diagnostics": {
                "total_sentences": self.total_sentences,
                "connector_usage": dict(self.connector_usage),
                "connector_phrases": {cat: dict(phrases) for cat, phrases in self.connector_phrases.items()}
            }
        }

    def describe(self, value: Dict[str, Any]) -> str:
        """
        Human-readable narrative with prominent categories and top phrases.
        Falls back to canonical dict if diagnostics are empty.
        """
        templates = {
            "contrast": "contrastive phrases such as 'however' or 'but'",
            "cause_effect": "causal expressions like 'because' or 'therefore'",
            "addition": "additive phrases such as 'also' or 'moreover'",
            "sequence": "sequence markers like 'then' or 'finally'",
            "summary": "summary phrases like 'in conclusion' or 'to sum up'",
            "example": "illustrative phrases such as 'for example' or 'e.g.'",
            "emphasis": "emphasis markers like 'indeed' or 'clearly'",
            "comparison": "comparative phrases like 'similarly' or 'likewise'",
            "condition": "conditional phrases such as 'if' or 'unless'",
            "concession": "concessive phrases like 'although' or 'granted'",
        }

        # Check if we have diagnostic data from infer()
        diagnostics = value.get("_diagnostics")
        if diagnostics and diagnostics.get("total_sentences", 0) > 0:
            total_sentences = diagnostics["total_sentences"]
            connector_usage = diagnostics["connector_usage"]
            connector_phrases = diagnostics["connector_phrases"]
            connectors_per_sentence = value.get("connectors_per_sentence", 0.0)
            
            rate_cutoff = self._RARE_MAX_TINY if total_sentences < 20 else self._RARE_MAX

            prominent, details = [], []
            for cat, count in connector_usage.items():
                rate = count / total_sentences
                if count >= self._PROMINENCE_MIN_COUNT and rate >= rate_cutoff and cat in templates:
                    prominent.append(templates[cat])

                    top_phrases = connector_phrases.get(cat, {}).items()
                    if top_phrases:
                        # Sort by count (descending) and take top 5
                        sorted_phrases = sorted(top_phrases, key=lambda x: x[1], reverse=True)[:5]
                        detail = ", ".join(f"'{p}' ({c})" for p, c in sorted_phrases)
                        details.append(f"{cat}: {detail}")

            if not prominent:
                return "Logical connectors are used sparsely and inconsistently."

            text = (
                "Frequently uses "
                + ", ".join(prominent[:-1])
                + (", and " if len(prominent) > 1 else "")
                + prominent[-1]
                + f" to structure their writing (≈ {connectors_per_sentence:.2f} per sentence)."
            )
            if details:
                text += " Examples: " + "; ".join(details) + "."
            return text

        # Fallback: only canonical dict provided
        if not isinstance(value, dict):
            return "Logical connectors: (invalid)"
        levels = value.get("levels", {})
        cps = float(value.get("connectors_per_sentence", 0.0) or 0.0)

        lines = [f"Logical connectors: target ≈ {cps:.2f} per sentence."]
        for cat, lvl in sorted(levels.items()):
            if isinstance(lvl, str) and lvl in self._LEVELS:
                lines.append(f"- {cat}: {lvl}.")
        return "\n".join(lines)

    # ---------- internals ----------

    def _load_connectors(self, path: Optional[str]) -> Dict[str, List[str]]:
        """
        Expect a JSON file in the same directory by default:
          logical_connectors.json

        Schema:
        {
          "contrast": ["however", "but", "on the other hand", ...],
          "cause_effect": ["because", "therefore", ...],
          ...
        }
        """
        if path is None:
            path = Path(__file__).with_name("logical_connectors.json")

        logger.debug(f"Loading {path} JSON logical connectors file")
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _clean(text: str) -> str:
        # Strip basic HTML, normalize dashes, remove urls/hashtags/mentions, lowercase
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"[-–—]", " ", text)
        text = re.sub(r"http\S+|www\S+|#\w+|@\w+", " ", text)
        return text.lower().strip()

    def _build_lookup(self, max_len: int) -> Dict[int, Dict[str, str]]:
        """
        Build {n: {phrase: category}} for n-grams up to max_len, longest→shortest.
        """
        tmp = defaultdict(dict)
        for cat, phrases in self.connector_dict.items():
            for p in phrases:
                words = p.split()
                if 1 <= len(words) <= max_len:
                    tmp[len(words)][p] = cat
        return dict(sorted(tmp.items(), reverse=True))