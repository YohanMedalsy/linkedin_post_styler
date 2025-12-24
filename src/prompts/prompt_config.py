"""
Prompt Configuration for Local Prompt Labels

This module defines configuration for prompt labels and environments.
"""

import os
from typing import Dict, List, Optional
from enum import Enum

class Environment(Enum):
    """Supported environments for prompt versioning."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"

class PromptConfig:
    """
    Configuration for prompt management across environments.
    
    This class provides:
    1. Environment-specific prompt labels
    2. Prompt name mappings
    3. Environment detection
    4. Configuration validation
    """
    
    # Environment to label mapping
    ENVIRONMENT_LABELS = {
        Environment.DEVELOPMENT: "development",
        Environment.STAGING: "staging", 
        Environment.PRODUCTION: "production"
    }
    
    # Default environment (can be overridden by environment variable)
    DEFAULT_ENVIRONMENT = Environment.PRODUCTION
    
    # Prompt name mappings - maps internal names to Langfuse prompt names
    PROMPT_NAMES = {
        "post_restylizer": "post_restylizer",
        "formality_analysis": "formality_analysis",
        "signature_phrases_analysis": "signature_phrases_analysis",  # DEPRECATED: Kept for backwards compatibility
        "Restyle_Step_1_Analysis": "Restyle_Step_1_Analysis",
        "Restyle_Step_2_Planning": "Restyle_Step_2_Planning",
        "Restyle_Step_3_Rewrite": "Restyle_Step_3_Rewrite",
        "restyle_v3_comprehensive": "restyle_v3_comprehensive",
        "judge_evaluation": "judge_evaluation"
    }
    
    @classmethod
    def get_current_environment(cls) -> Environment:
        """
        Get the current environment based on environment variables or default.
        
        Returns:
            Environment: The current environment
        """
        env_str = os.getenv("ENVIRONMENT", "").lower()
        
        # Map common environment variable values
        env_mapping = {
            "dev": Environment.DEVELOPMENT,
            "development": Environment.DEVELOPMENT,
            "staging": Environment.STAGING,
            "stage": Environment.STAGING,
            "prod": Environment.PRODUCTION,
            "production": Environment.PRODUCTION
        }
        
        return env_mapping.get(env_str, cls.DEFAULT_ENVIRONMENT)
    
    @classmethod
    def get_current_label(cls) -> str:
        """
        Get the current prompt label based on the environment.
        
        Returns:
            str: The current prompt label
        """
        env = cls.get_current_environment()
        return cls.ENVIRONMENT_LABELS[env]
    
    @classmethod
    def get_prompt_name(cls, internal_name: str) -> str:
        """
        Get the Langfuse prompt name for an internal name.
        
        Args:
            internal_name: The internal prompt name
            
        Returns:
            str: The Langfuse prompt name
            
        Raises:
            ValueError: If the internal name is not found
        """
        if internal_name not in cls.PROMPT_NAMES:
            raise ValueError(f"Unknown prompt name: {internal_name}")
        return cls.PROMPT_NAMES[internal_name]
    
    @classmethod
    def get_all_prompt_names(cls) -> List[str]:
        """
        Get all available prompt names.
        
        Returns:
            List[str]: List of all prompt names
        """
        return list(cls.PROMPT_NAMES.keys())
    
    @classmethod
    def validate_config(cls) -> Dict[str, bool]:
        """
        Validate the current configuration.
        
        Returns:
            Dict[str, bool]: Validation results
        """
        results = {}
        
        # Check environment detection
        try:
            env = cls.get_current_environment()
            results["environment_detection"] = True
            results["current_environment"] = env.value
        except Exception as e:
            results["environment_detection"] = False
            results["environment_error"] = str(e)
        
        # Check label mapping
        try:
            label = cls.get_current_label()
            results["label_mapping"] = True
            results["current_label"] = label
        except Exception as e:
            results["label_mapping"] = False
            results["label_error"] = str(e)
        
        # Check prompt names
        try:
            names = cls.get_all_prompt_names()
            results["prompt_names"] = True
            results["available_prompts"] = names
        except Exception as e:
            results["prompt_names"] = False
            results["prompt_names_error"] = str(e)
        
        return results


# Convenience functions for easy access
def get_current_environment() -> Environment:
    """Get the current environment."""
    return PromptConfig.get_current_environment()

def get_current_label() -> str:
    """Get the current prompt label."""
    return PromptConfig.get_current_label()

def get_prompt_name(internal_name: str) -> str:
    """Get the Langfuse prompt name for an internal name."""
    return PromptConfig.get_prompt_name(internal_name)

def is_production() -> bool:
    """Check if we're in production environment."""
    return get_current_environment() == Environment.PRODUCTION

def is_development() -> bool:
    """Check if we're in development environment."""
    return get_current_environment() == Environment.DEVELOPMENT

def is_staging() -> bool:
    """Check if we're in staging environment."""
    return get_current_environment() == Environment.STAGING
