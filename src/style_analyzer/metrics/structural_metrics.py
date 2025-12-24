import re
from typing import Any, Optional, List

class HashtagFrequencyMetric:
    key = "hashtag_frequency"
    inferable = True
    default = "Moderate"

    def normalize(self, value: Any) -> str:
        return str(value) if value else self.default

    def infer(self, samples: List[str]) -> Optional[str]:
        if not samples: return None
        total = sum(len(re.findall(r'#\w+', s)) for s in samples)
        avg = total / len(samples)
        
        if avg < 0.5: return "None/Low"
        if avg < 3: return "Moderate (1-2)"
        return "High (3+)"

    def describe(self, value: str) -> str:
        """Generate human-readable description of hashtag usage."""
        descriptions = {
            "None/Low": "The author rarely or never uses hashtags, keeping posts clean and uncluttered.",
            "Moderate (1-2)": "The author uses hashtags moderately (1-2 per post) for discoverability without overdoing it.",
            "High (3+)": "The author frequently uses multiple hashtags (3+) to maximize post visibility and reach.",
        }
        return descriptions.get(value, f"The author uses hashtags at a {value.lower()} frequency.")

class LinkFrequencyMetric:
    key = "link_frequency"
    inferable = True
    default = "Rarely"

    def normalize(self, value: Any) -> str:
        return str(value) if value else self.default

    def infer(self, samples: List[str]) -> Optional[str]:
        if not samples: return None
        total = sum(len(re.findall(r'https?://\S+', s)) for s in samples)
        avg = total / len(samples)
        
        if avg < 0.2: return "Rarely"
        if avg < 0.8: return "Occasionally"
        return "Frequently"

    def describe(self, value: str) -> str:
        """Generate human-readable description of link usage."""
        descriptions = {
            "Rarely": "The author rarely includes links, preferring self-contained posts that don't direct readers elsewhere.",
            "Occasionally": "The author occasionally includes links to articles, resources, or external content when relevant.",
            "Frequently": "The author frequently shares links, often curating external content or driving traffic to resources.",
        }
        return descriptions.get(value, f"The author includes links {value.lower()}.")

class MentionFrequencyMetric:
    key = "mention_frequency"
    inferable = True
    default = "Occasionally"

    def normalize(self, value: Any) -> str:
        return str(value) if value else self.default

    def infer(self, samples: List[str]) -> Optional[str]:
        if not samples: return None
        total = sum(len(re.findall(r'@\w+', s)) for s in samples)
        avg = total / len(samples)
        
        if avg < 0.2: return "Rarely"
        if avg < 1.5: return "Occasionally"
        return "Frequently"

    def describe(self, value: str) -> str:
        """Generate human-readable description of mention usage."""
        descriptions = {
            "Rarely": "The author rarely mentions other users or companies, focusing on their own perspective.",
            "Occasionally": "The author occasionally tags relevant people or companies to acknowledge collaborations or references.",
            "Frequently": "The author frequently mentions others, actively engaging the community and building network visibility.",
        }
        return descriptions.get(value, f"The author mentions others {value.lower()}.")

class FormattingMetric:
    key = "formatting_style"
    inferable = True
    default = "Standard Paragraphs"

    def normalize(self, value: Any) -> str:
        return str(value) if value else self.default

    def infer(self, samples: List[str]) -> Optional[str]:
        if not samples: return None
        
        has_bullets = any(re.search(r'^[-*•]\s', s, re.MULTILINE) for s in samples)
        has_numbered = any(re.search(r'^\d+\.\s', s, re.MULTILINE) for s in samples)
        avg_line_breaks = sum(s.count('\n') for s in samples) / len(samples)
        
        if has_bullets or has_numbered:
            return "Structured Lists"
        if avg_line_breaks > 4:
            return "Spaced Out (LinkedIn Bro)"
        return "Standard Paragraphs"

    def describe(self, value: str) -> str:
        """Generate human-readable description of formatting style."""
        descriptions = {
            "Structured Lists": "The author uses bullet points or numbered lists to organize content clearly and improve scannability.",
            "Spaced Out (LinkedIn Bro)": "The author uses frequent line breaks to create white space, making each line stand out individually.",
            "Standard Paragraphs": "The author uses traditional paragraph formatting with minimal line breaks for a clean, professional look.",
        }
        return descriptions.get(value, f"The author formats posts using {value.lower()} style.")

class CTAMetric:
    key = "cta_style"
    inferable = True
    default = "None"

    def normalize(self, value: Any) -> str:
        return str(value) if value else self.default

    def infer(self, samples: List[str]) -> Optional[str]:
        if not samples: return None
        
        cta_patterns = [
            r'link in bio', r'sign up', r'register', r'click here', 
            r'learn more', r'comment below', r'thoughts\?', r'agree\?'
        ]
        
        matches = 0
        for s in samples:
            if any(re.search(p, s.lower()) for p in cta_patterns):
                matches += 1
                
        frequency = matches / len(samples)
        
        if frequency > 0.5:
            return "Frequent & Direct"
        if frequency > 0.2:
            return "Occasional"
        return "Subtle/None"

    def describe(self, value: str) -> str:
        """Generate human-readable description of call-to-action style."""
        descriptions = {
            "Frequent & Direct": "The author frequently includes clear calls-to-action, directly asking readers to engage, comment, or take action.",
            "Occasional": "The author occasionally includes calls-to-action when appropriate, balancing engagement requests with content.",
            "Subtle/None": "The author rarely uses explicit calls-to-action, letting the content speak for itself without direct engagement requests.",
        }
        return descriptions.get(value, f"The author uses {value.lower()} call-to-action style.")
