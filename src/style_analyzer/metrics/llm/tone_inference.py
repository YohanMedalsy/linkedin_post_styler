from typing import List, Tuple, Any
import logging
import json
import re
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, BaseOutputParser
from langchain_core.messages import AIMessage
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)


def extract_text_from_extended_thinking(content: Any) -> str:
    """Extract text from Claude extended thinking response."""
    if isinstance(content, str):
        return content
    if isinstance(content, AIMessage):
        content = content.content
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get('type') == 'text':
                return block.get('text', '')
        for block in content:
            if isinstance(block, dict) and 'text' in block:
                return block['text']
        return str(content)
    return str(content)


class ExtendedThinkingJsonParser(BaseOutputParser[dict]):
    """Parse JSON from Claude extended thinking responses."""
    
    def parse(self, text: Any) -> dict:
        text_content = extract_text_from_extended_thinking(text)
        try:
            return json.loads(text_content)
        except json.JSONDecodeError:
            # Try to find JSON in the text
            json_match = re.search(r'\{[\s\S]*\}', text_content)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            logger.warning(f"Failed to parse JSON: {text_content[:200]}...")
            return {}
    
    @property
    def _type(self) -> str:
        return "extended_thinking_json_parser"


class ToneAnalyzer:
    def __init__(self, model_provider: str = "anthropic"):
        self.model_provider = model_provider
        self.llm = self._get_llm()
        
        self.prompt = PromptTemplate(
            template="""
            Analyze the following LinkedIn posts from a specific author and identify their Primary Tone, Secondary Tone, and English Dialect.
            
            Choose from this list of tones:
            [Professional, Friendly, Empathic, Analytical, Bold, Strategic, Humorous, Educational, Inspirational, Direct]

            Identify the Dialect based on spelling (e.g. 'colour' vs 'color', 'organise' vs 'organize') and vocabulary:
            [US English, UK English, Australian English, Canadian English]
            
            Posts:
            {posts}
            
            Return the result in JSON format:
            {{
                "primary_tone": "Tone1",
                "secondary_tone": "Tone2",
                "dialect": "Dialect",
                "reasoning": "Brief explanation"
            }}
            """,
            input_variables=["posts"]
        )
        
        # Use standard JSON parser (extended thinking disabled for speed)
        self.chain = self.prompt | self.llm | JsonOutputParser()

    def _get_llm(self):
        if self.model_provider == "anthropic":
            # Use Claude Haiku 4.5 for speed and cost-efficiency
            # See: https://www.anthropic.com/news/claude-haiku-4-5
            # Note: Extended thinking disabled for faster inference
            return ChatAnthropic(
                model="claude-haiku-4-5-20251001",  # Claude Haiku 4.5 (Oct 2025)
                max_tokens=1024,
                temperature=0,
            )
        else:
            # Use GPT-4o-mini for cost-efficiency
            return ChatOpenAI(temperature=0, model="gpt-4o-mini")

    async def analyze_tone(self, samples: List[str]) -> Tuple[str, str, str]:
        """
        Infers the primary tone, secondary tone, and dialect from a list of samples.
        Returns: (primary_tone, secondary_tone, dialect)
        """
        if not samples:
            logger.warning("No samples provided for tone analysis. Returning default.")
            return "Professional", "Friendly", "US English"

        # Concatenate samples (limit to first 5 to save tokens/context)
        posts_text = "\n---\n".join(samples[:5])
        
        try:
            result = await self.chain.ainvoke({"posts": posts_text})
            return (
                result.get("primary_tone", "Professional"), 
                result.get("secondary_tone", "Friendly"),
                result.get("dialect", "US English")
            )
        except Exception as e:
            logger.error(f"Tone analysis failed: {e}")
            return "Professional", "Friendly", "US English"
