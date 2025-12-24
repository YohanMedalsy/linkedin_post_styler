"""
Local Prompt Manager

This module provides centralized prompt management using local fallback templates.
"""

import logging
import re
from typing import Optional

from langchain_core.prompts import PromptTemplate

from .prompt_config import get_current_label, get_prompt_name

logger = logging.getLogger(__name__)


def escape_literal_braces(prompt_text: str) -> str:
    """
    Escape literal curly braces in prompt text while preserving template variables.

    LangChain's PromptTemplate interprets {variable} as template variables.
    Any other curly braces (like JSON examples) need to be escaped as {{ and }}.
    """
    template_var_pattern = r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}"

    template_vars = {}
    placeholder_counter = 0

    def replace_var(match):
        nonlocal placeholder_counter
        var_name = match.group(0)
        placeholder = f"__TEMPLATE_VAR_PLACEHOLDER_{placeholder_counter}__"
        placeholder_counter += 1
        template_vars[placeholder] = var_name
        return placeholder

    text_with_placeholders = re.sub(template_var_pattern, replace_var, prompt_text)
    escaped_text = text_with_placeholders.replace("{", "{{").replace("}", "}}")

    for placeholder, var_name in template_vars.items():
        escaped_text = escaped_text.replace(placeholder, var_name)

    return escaped_text


class PromptManager:
    """Manages prompt selection using local fallback templates."""

    def __init__(self):
        self._cache_ttl = 0

    def get_prompt(
        self,
        prompt_name: str,
        label: Optional[str] = None,
        fallback_template: Optional[str] = None,
    ) -> PromptTemplate:
        """
        Get a prompt template from local fallback text.

        Args:
            prompt_name: The internal name of the prompt (e.g., "post_restylizer")
            label: The label/tag to use (defaults to current environment label)
            fallback_template: Local template for the prompt
        """
        _ = get_prompt_name(prompt_name)
        _ = label or get_current_label()

        if not fallback_template:
            raise ValueError(f"Prompt '{prompt_name}' has no fallback template configured")

        escaped_fallback = escape_literal_braces(fallback_template)
        return PromptTemplate.from_template(escaped_fallback)


# Global prompt manager instance
prompt_manager = PromptManager()


def get_current_prompt(prompt_name: str, fallback_template: Optional[str] = None) -> PromptTemplate:
    """Get a prompt with the current environment label."""
    return prompt_manager.get_prompt(prompt_name, fallback_template=fallback_template)


def get_production_prompt(prompt_name: str, fallback_template: Optional[str] = None) -> PromptTemplate:
    """Get a prompt with the 'production' label."""
    return prompt_manager.get_prompt(prompt_name, "production", fallback_template)


def get_staging_prompt(prompt_name: str, fallback_template: Optional[str] = None) -> PromptTemplate:
    """Get a prompt with the 'staging' label."""
    return prompt_manager.get_prompt(prompt_name, "staging", fallback_template)


def get_development_prompt(prompt_name: str, fallback_template: Optional[str] = None) -> PromptTemplate:
    """Get a prompt with the 'development' label."""
    return prompt_manager.get_prompt(prompt_name, "development", fallback_template)
