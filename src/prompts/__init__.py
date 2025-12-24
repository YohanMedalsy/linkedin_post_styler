"""
Prompt Management Package

This package provides centralized prompt management using local templates.
"""

from .prompt_manager import PromptManager, prompt_manager, get_current_prompt, get_production_prompt, get_staging_prompt, get_development_prompt
from .prompt_config import PromptConfig, Environment, get_current_environment, get_current_label, get_prompt_name, is_production, is_development, is_staging

__all__ = [
    "PromptManager",
    "prompt_manager", 
    "get_current_prompt",
    "get_production_prompt",
    "get_staging_prompt", 
    "get_development_prompt",
    "PromptConfig",
    "Environment",
    "get_current_environment",
    "get_current_label",
    "get_prompt_name",
    "is_production",
    "is_development", 
    "is_staging"
]
