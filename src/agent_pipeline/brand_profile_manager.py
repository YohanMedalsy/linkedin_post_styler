from dataclasses import dataclass, field
from typing import List, Optional, Dict
import logging

logger = logging.getLogger(__name__)

@dataclass
class CompanyBrandProfile:
    """
    Represents company-wide brand guidelines and constraints.
    These override or augment advocate-level preferences.
    
    Fields map to frontend Brand Guidelines settings:
    - brand_voice: "How your brand sounds in writing"
    - value_proposition: "What your company offers, who it's for"
    - core_values: "Principles that guide your company"
    - grammar_style: "Do's and don'ts, preferred phrases, emoji usage"
    - banned_keywords: Words that must NEVER appear (enforced by ContentSafetyValidator)
    - competitors: Competitor names to avoid (auto-added to banned_keywords internally)
    """
    company_id: str
    brand_voice: str = "Professional and authentic"
    value_proposition: str = ""
    core_values: str = ""  # NEW: Maps to "Core Values" in frontend
    grammar_style: str = ""  # NEW: Maps to "Grammar & Style" in frontend
    banned_keywords: List[str] = field(default_factory=list)
    competitors: List[str] = field(default_factory=list)
    regulatory_constraints: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            "brand_voice": self.brand_voice,
            "value_proposition": self.value_proposition,
            "core_values": self.core_values,
            "grammar_style": self.grammar_style,
            "banned_keywords": self.banned_keywords,
            "competitors": self.competitors,
            "regulatory_constraints": self.regulatory_constraints
        }

class BrandProfileManager:
    """
    Manages retrieval and validation of company brand profiles.
    """
    
    def __init__(self):
        # In a real implementation, this would connect to the DB
        pass
        
    async def get_profile(self, company_id: str) -> CompanyBrandProfile:
        """
        Fetch the brand profile for a given company.
        Returns a default empty profile if not found (for POC).
        """
        # TODO: Replace with actual DB fetch
        # For POC, we return a default safe profile
        logger.info(f"Fetching brand profile for company {company_id}")
        
        return CompanyBrandProfile(
            company_id=company_id,
            brand_voice="Professional, innovative, and customer-centric",
            banned_keywords=["cheap", "guarantee", "best in class"], # Example defaults
            competitors=[]
        )
    
    def validate_post(self, text: str, profile: CompanyBrandProfile) -> Dict[str, bool]:
        """
        Quick check against brand constraints (e.g. banned keywords).
        """
        text_lower = text.lower()
        violations = []
        
        for keyword in profile.banned_keywords:
            if keyword.lower() in text_lower:
                violations.append(keyword)
                
        return {
            "passed": len(violations) == 0,
            "violations": violations
        }
