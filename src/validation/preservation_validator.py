import re
from typing import List, Dict, Set, Tuple, Any
from dataclasses import dataclass
from src.shared.nlp_utils import get_spacy_model

@dataclass
class PreservationResult:
    score: float
    passed: bool
    missing_items: List[str]
    details: Dict[str, Any] = None

class PreservationValidator:
    def __init__(self, threshold: float = 0.95):
        self.nlp = get_spacy_model()  # Use cached singleton
        self.threshold = threshold
        
        # Regex patterns for social media elements
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.mention_pattern = re.compile(r'@[\w\.-]+')
        self.hashtag_pattern = re.compile(r'#[\w-]+')
        self.acronym_pattern = re.compile(r'\b[A-Z]{2,}\b')
        self.quote_pattern = re.compile(r'"([^"]*)"')

    def extract_social_patterns(self, text: str) -> Set[str]:
        """Extracts URLs, @mentions, #hashtags, acronyms, and quoted phrases."""
        # Extract raw URLs
        raw_urls = self.url_pattern.findall(text)
        urls = set()
        for url in raw_urls:
            # Strip common trailing punctuation that might be captured by \S+
            # We strip: . , ! ? : ; ) " ' ] }
            clean_url = url.rstrip('.,!?:;)"\']}')
            if clean_url:
                urls.add(clean_url)

        mentions = set(self.mention_pattern.findall(text))
        hashtags = set(self.hashtag_pattern.findall(text))
        acronyms = set(self.acronym_pattern.findall(text))
        quotes = set(self.quote_pattern.findall(text))
        
        # Filter out common false positive acronyms (e.g. "I", "A" - handled by {2,})
        # Filter out "PM", "AM" if they look like time? Maybe too complex.
        
        return urls | mentions | hashtags | acronyms | quotes

    def extract_entities(self, text: str) -> Set[str]:
        """Extracts named entities (PERSON, ORG, GPE, PRODUCT, EVENT, WORK_OF_ART) using spaCy."""
        doc = self.nlp(text)
        entities = set()
        for ent in doc.ents:
            # Expanded entity types based on user request
            if ent.label_ in ["PERSON", "ORG", "GPE", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "MONEY", "PERCENT", "DATE"]:
                # Clean entity: strip leading/trailing non-word chars (punctuation, emojis, bullets)
                # This handles "- How Smart Audit" -> "How Smart Audit" and "👋 Wave" -> "Wave"
                clean_ent = re.sub(r'^[^\w]+|[^\w]+$', '', ent.text).strip()
                if clean_ent:
                    entities.add(clean_ent)
        return entities

    def extract_preservation_elements(self, text: str) -> List[str]:
        """
        Extracts a consolidated list of all elements that must be preserved.
        Returns a sorted list of unique strings.
        """
        social = self.extract_social_patterns(text)
        entities = self.extract_entities(text)
        
        # Combine and sort
        all_items = sorted(list(social | entities))
        return all_items

    def _normalize(self, text: str) -> str:
        """Normalize text for comparison (lowercase, strip)."""
        return text.lower().strip()

    def validate(self, original: str, restyled: str) -> PreservationResult:
        """
        Validates that critical elements from the original post are preserved in the restyled post.
        Also checks for hallucinated (added) hashtags.
        """
        # Extract elements from original
        original_social = self.extract_social_patterns(original)
        original_entities = self.extract_entities(original)
        
        all_original_items = original_social | original_entities
        
        # Extract elements from restyled (for extra check)
        restyled_social = self.extract_social_patterns(restyled)
        
        # Check for missing items
        missing_items = []
        restyled_lower = restyled.lower()
        
        for item in all_original_items:
            # Normalize item and text for comparison
            # 1. Replace smart quotes with straight quotes
            item_norm = item.replace('’', "'").replace('“', '"').replace('”', '"')
            restyled_norm = restyled.replace('’', "'").replace('“', '"').replace('”', '"')
            
            # 2. Ignore common filler words if they are flagged as missing
            if item_norm.lower() in ["today", "now", "here"]:
                continue
                
            if item_norm.lower() not in restyled_norm.lower():
                missing_items.append(item)
                
        # Check for ADDED hashtags (User rule: "don't add new")
        original_hashtags = set(self.hashtag_pattern.findall(original.lower()))
        restyled_hashtags = set(self.hashtag_pattern.findall(restyled.lower()))
        extra_hashtags = list(restyled_hashtags - original_hashtags)
        
        # Calculate score
        total_items = len(all_original_items)
        preserved_count = total_items - len(missing_items)
        
        # Base score: Preservation rate
        score = preserved_count / total_items if total_items > 0 else 1.0
        
        # Penalty for extra hashtags (0.1 per extra hashtag)
        if extra_hashtags:
            score -= (len(extra_hashtags) * 0.1)
            score = max(0.0, score)
        
        passed = score >= self.threshold
        
        return PreservationResult(
            score=score,
            passed=passed,
            missing_items=missing_items,
            details={
                "total_items": total_items,
                "preserved_count": preserved_count,
                "original_items": list(all_original_items),
                "extra_hashtags": extra_hashtags
            }
        )
