# src/style_analyzer/metrics/punctuation_usage.py
from typing import Any, Dict, List, Optional
from statistics import mean
import re
import logging
from deprecated import deprecated

logger = logging.getLogger(__name__)

@deprecated(version="3.0", reason="This metric is no longer used in voice profile analysis. It will be removed in a future version.")
class PunctuationMetric:
    """
    **DEPRECATED**: This metric is deprecated and will be removed in a future version.
    It is no longer used in the voice profile analysis.
    """
    key = "punctuation_usage"
    inferable = True
    default = {
        "exclamation": "occasional",
        "question": "occasional",
        "ellipsis": "rare",
        "quotes": "occasional",
        "dash": "rare",
        "density_per_word": 0.02,
    }
    _LEVELS = {"rare", "occasional", "common"}

    NONWORD_NOSPACE = re.compile(r"[^\w\s]", flags=re.UNICODE)
    WORD_TOKEN = re.compile(r"\w+", flags=re.UNICODE)
    QUOTE_SGL_REGEX = re.compile(r"(?<!\w)'|'(?!\w)")
    
    @classmethod
    def normalize(cls, value: Any) -> Dict[str, Any]:
        if not isinstance(value, dict): raise ValueError("punctuation_usage must be a dict")
        out: Dict[str, Any] = {}
        for k in ("exclamation","question","ellipsis","quotes","dash"):
            v = value.get(k)
            if v is not None:
                v2 = str(v).strip().lower()
                if v2 not in cls._LEVELS: raise ValueError(f"Invalid level for '{k}': {v!r}")
                out[k] = v2
        dpw = value.get("density_per_word")
        if dpw is not None:
            dpw = float(dpw)
            if dpw < 0: raise ValueError("density_per_word must be >= 0")
            out["density_per_word"] = dpw
        if not out: raise ValueError("punctuation_usage dict is empty")
        return out

    async def infer(self, posts: List[str]) -> Optional[Dict[str, Any]]:
        logger.debug(f"Starting punctuation usage inference on {len(posts)} posts")

        texts = [p for p in posts if p and p.strip()]
        if not texts: return None

        per = {"exclamation": [], "question": [], "ellipsis": [], "quotes": [], "dash": [], "density": []}
        def ellipses(t: str) -> int: return t.count("...")
        def dashes(t: str) -> int: return t.count("-") + t.count("–") + t.count("—")
        def quotes(t: str) -> int: return t.count('"') + len(self.QUOTE_SGL_REGEX.findall(t))

        for t in texts:
            ex = t.count("!")
            qn = t.count("?")
            el = ellipses(t)
            dq = dashes(t)
            qt = quotes(t)
            per["exclamation"].append(ex); per["question"].append(qn)
            per["ellipsis"].append(el);   per["quotes"].append(qt); per["dash"].append(dq)
            words = len(self.WORD_TOKEN.findall(t))
            punct = len(self.NONWORD_NOSPACE.findall(t))
            per["density"].append((punct/words) if words else 0.0)

        def prevalence(xs: List[int]) -> float:
            n = len(xs) or 1
            return sum(1 for x in xs if x>0)/n

        def level(p: float) -> str:
            if p < 0.15: return "rare"
            if p < 0.50: return "occasional"
            return "common"

        return {
            "exclamation": level(prevalence(per["exclamation"])),
            "question":   level(prevalence(per["question"])),
            "ellipsis":   level(prevalence(per["ellipsis"])),
            "quotes":     level(prevalence(per["quotes"])),
            "dash":       level(prevalence(per["dash"])),
            "density_per_word": round(mean(per["density"]), 3) if per["density"] else 0.0,
        }

    def describe(self, value: Dict[str, Any]) -> str:
        if not isinstance(value, dict): return "Punctuation style: (invalid)"
        lines = ["Punctuation style:"]
        def line(k, label):
            v = value.get(k)
            if isinstance(v, str): lines.append(f"- {label}: {v}.")
        line("exclamation","Exclamation marks"); line("question","Question marks")
        line("ellipsis","Ellipses (...)"); line("quotes","Quotes"); line("dash","Dashes (– — -)")
        dpw = value.get("density_per_word")
        if isinstance(dpw,(int,float)): lines.append(f"- Target punctuation density ≈ {float(dpw)} per word.")
        return "\n".join(lines)