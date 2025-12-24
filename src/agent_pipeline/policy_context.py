from dataclasses import dataclass
from typing import Optional
from src.agent_pipeline.brand_profile_manager import CompanyBrandProfile

@dataclass
class PolicyContext:
    """
    Container for all resolved account policies.
    Extensible structure for future policy types.
    """
    brand_profile: CompanyBrandProfile
    # Future: other_policy: Optional[OtherPolicy] = None
    # Future: content_policy: Optional[ContentPolicy] = None
    
    def get_brand_profile(self) -> CompanyBrandProfile:
        """Get brand profile (for backward compatibility)."""
        return self.brand_profile

