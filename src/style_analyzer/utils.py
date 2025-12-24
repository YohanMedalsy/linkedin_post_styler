# src/style_analyzer/utils.py
from typing import Dict, Any, Tuple, List
import logging

logger = logging.getLogger(__name__)

def describe_profile(profile: Dict[str, Any], metrics: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    logger.debug(f"Describing profile with {len(profile.get('hard_constraints', {}))} hard and {len(profile.get('soft_constraints', {}))} soft constraints")
    out = {"hard_constraints": {}, "soft_constraints": {}}
    for bucket in ("hard_constraints", "soft_constraints"):
        for k, v in (profile.get(bucket) or {}).items():
            m = metrics.get(k)
            out[bucket][k] = m.describe(v) if m else str(v)
            logger.debug(f"Described {bucket}.{k}: {out[bucket][k]}")
    logger.debug(f"Profile description completed with {len(out['hard_constraints'])} hard and {len(out['soft_constraints'])} soft descriptions")
    return out

def render_voice_profile_text(profile: Dict[str, Any], metrics: Dict[str, Any]) -> str:
    """Flat, human-readable style card for LLM prompt; calls describe() directly."""
    logger.debug("Rendering voice profile text for LLM prompt")
    lines = ["Author style profile:"]
    for bucket in ("hard_constraints", "soft_constraints"):
        for key, value in (profile.get(bucket) or {}).items():
            m = metrics.get(key)
            text = m.describe(value) if m else str(value)
            lines.append(f"- {key}: {text}")
            logger.debug(f"Added {bucket}.{key}: {text}")
    
    result = "\n".join(lines)
    logger.debug(f"Voice profile text rendered with {len(lines)} lines")
    return result

def split_voice_payload(input_data: Dict[str, Any], metrics: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    logger.debug(f"Splitting voice payload with {len(input_data)} input fields")
    samples = input_data.get("samples") or []
    voice_updates = {k: v for k, v in input_data.items() if k in metrics}
    logger.debug(f"Extracted {len(voice_updates)} voice updates and {len(samples)} samples")
    return voice_updates, samples