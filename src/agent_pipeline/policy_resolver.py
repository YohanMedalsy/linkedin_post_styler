from typing import List, Optional
import logging
from src.agent_pipeline.brand_profile_manager import BrandProfileManager, CompanyBrandProfile
from src.agent_pipeline.policy_context import PolicyContext
from src.models import AccountPolicy, BrandGuidelinesPolicy, BrandGuidelines

logger = logging.getLogger(__name__)

class PolicyResolver:
    """
    Resolves account policies into PolicyContext.
    Extracts brand_guidelines from policies and converts to CompanyBrandProfile.
    Falls back to BrandProfileManager if policies not provided.
    """
    
    def __init__(self, brand_manager: BrandProfileManager):
        self.brand_manager = brand_manager
    
    async def resolve_policies(
        self, 
        account_policies: Optional[List[AccountPolicy]], 
        account_id: Optional[str]
    ) -> PolicyContext:
        """
        Resolve all policies from account_policies or fallback to BrandProfileManager.
        
        Priority:
        1. Extract brand_guidelines from account_policies if provided
        2. Fallback to BrandProfileManager.get_profile(account_id)
        3. Fallback to default profile if account_id is None
        
        Args:
            account_policies: Optional list of account policies from request
            account_id: Optional account ID for fallback lookup
            
        Returns:
            PolicyContext with all resolved policies
        """
        # Validate account_policies contains brand_guidelines if provided
        if account_policies:
            if len(account_policies) == 0:
                # Empty list provided, fallback
                logger.info(f"Empty account_policies provided, falling back to BrandProfileManager for account {account_id}")
                brand_profile = await self.brand_manager.get_profile(account_id or "default")
            else:
                brand_guidelines_policy = self._extract_brand_guidelines(account_policies)
                if brand_guidelines_policy:
                    brand_profile = self._convert_to_brand_profile(
                        brand_guidelines_policy.brand_guidelines, 
                        account_id
                    )
                    logger.info(f"Using brand_guidelines from account_policies for account {account_id}")
                else:
                    # account_policies provided but no brand_guidelines found - this is an error
                    raise ValueError("account_policies must contain a brand_guidelines policy when provided")
        else:
            # No policies provided, use fallback
            logger.info(f"No account_policies provided, falling back to BrandProfileManager for account {account_id}")
            brand_profile = await self.brand_manager.get_profile(account_id or "default")
        
        return PolicyContext(brand_profile=brand_profile)
    
    def _extract_brand_guidelines(self, policies: List[AccountPolicy]) -> Optional[BrandGuidelinesPolicy]:
        """
        Extract brand_guidelines policy from list. Validates only one exists.
        
        Args:
            policies: List of account policies
            
        Returns:
            BrandGuidelinesPolicy if found, None otherwise
            
        Raises:
            ValueError: If multiple brand_guidelines policies are found
        """
        brand_policies = [p for p in policies if isinstance(p, BrandGuidelinesPolicy)]
        
        if len(brand_policies) > 1:
            raise ValueError("Multiple brand_guidelines policies found. Only one is allowed.")
        
        return brand_policies[0] if brand_policies else None
    
    def _convert_to_brand_profile(self, guidelines: BrandGuidelines, account_id: Optional[str]) -> CompanyBrandProfile:
        """
        Convert BrandGuidelines to CompanyBrandProfile for compatibility.
        Handles missing fields gracefully by using defaults and logs any issues.
        
        Args:
            guidelines: BrandGuidelines model instance
            account_id: Optional account ID
            
        Returns:
            CompanyBrandProfile instance
        """
        # Get fields that were actually provided (exclude_unset=True) vs using defaults
        provided_fields = guidelines.model_dump(exclude_unset=True)
        all_fields = guidelines.model_dump()
        expected_fields = {
            'brand_voice', 'value_proposition', 'core_values', 'grammar_style',
            'banned_keywords', 'competitors', 'regulatory_constraints'
        }
        
        # Check for missing fields (fields that have defaults but weren't provided)
        missing_fields = expected_fields - set(provided_fields.keys())
        if missing_fields:
            logger.debug(
                f"BrandGuidelines missing fields (will use defaults): {missing_fields}. "
                f"Expected fields: {expected_fields}. "
                f"Restyle operation will continue with default values for missing fields."
            )
        
        # Check for extra fields and log them
        extra_fields = set(all_fields.keys()) - expected_fields
        if extra_fields:
            logger.debug(
                f"BrandGuidelines contains extra fields that will be ignored: {extra_fields}. "
                f"Expected fields: {expected_fields}. "
                f"Restyle operation will continue with known fields only."
            )
        
        # Safely extract values with fallbacks to ensure no None values break the conversion
        # All fields have defaults in BrandGuidelines, but we'll be explicit for safety
        brand_voice = guidelines.brand_voice or "Professional and authentic"
        value_proposition = guidelines.value_proposition or ""
        core_values = guidelines.core_values or ""  # NEW: Core Values
        grammar_style = guidelines.grammar_style or ""  # NEW: Grammar & Style
        banned_keywords = guidelines.banned_keywords if guidelines.banned_keywords is not None else []
        competitors = guidelines.competitors if guidelines.competitors is not None else []
        regulatory_constraints = guidelines.regulatory_constraints  # Can be None, which is fine
        
        return CompanyBrandProfile(
            company_id=account_id or "default",
            brand_voice=brand_voice,
            value_proposition=value_proposition,
            core_values=core_values,  # NEW
            grammar_style=grammar_style,  # NEW
            banned_keywords=banned_keywords,
            competitors=competitors,
            regulatory_constraints=regulatory_constraints
        )

