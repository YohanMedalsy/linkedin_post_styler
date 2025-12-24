from typing import List, Optional
from pydantic import BaseModel

class LinkedInValidationResult(BaseModel):
    is_valid: bool
    reasons: List[str]
    current_length: int
    char_limit: int = 3000

class LinkedInValidator:
    """
    Deterministic validator for LinkedIn platform constraints.
    Enforces hard limits that, if violated, would cause the API to reject the post.
    """
    
    LINKEDIN_CHAR_LIMIT = 3000
    
    def validate(self, text: str) -> LinkedInValidationResult:
        """
        Validate text against LinkedIn hard constraints.
        
        Rules:
        1. Length must be <= 3000 characters.
        2. Text must not be empty.
        3. (Hashtag count is explicitly OMITTED from hard validation per user request).
        """
        reasons = []
        is_valid = True
        
        # 1. Empty Check
        if not text or not text.strip():
            is_valid = False
            reasons.append("Post content is empty.")
            return LinkedInValidationResult(
                is_valid=False,
                reasons=reasons,
                current_length=0
            )
            
        # 2. Character Length Check
        # LinkedIn uses simple character count, including spaces and newlines
        current_length = len(text)
        
        if current_length > self.LINKEDIN_CHAR_LIMIT:
            is_valid = False
            excess = current_length - self.LINKEDIN_CHAR_LIMIT
            reasons.append(f"Post exceeds LinkedIn character limit of {self.LINKEDIN_CHAR_LIMIT} (Current: {current_length}, Excess: {excess}).")
        
        return LinkedInValidationResult(
            is_valid=is_valid,
            reasons=reasons,
            current_length=current_length
        )
