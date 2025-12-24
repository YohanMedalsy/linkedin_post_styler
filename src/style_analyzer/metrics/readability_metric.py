from typing import Any, Optional, List
import textstat

class ReadabilityMetric:
    """
    Analyzes the readability score (Flesch-Kincaid Grade).
    """
    key = "readability"
    inferable = True
    default = "Standard"

    def normalize(self, value: Any) -> str:
        if not value:
            return self.default
        return str(value)

    def infer(self, samples: List[str]) -> Optional[str]:
        if not samples:
            return None
            
        total_score = 0
        valid_samples = 0
        
        for sample in samples:
            try:
                score = textstat.flesch_kincaid_grade(sample)
                total_score += score
                valid_samples += 1
            except:
                continue
                
        if valid_samples == 0:
            return "Standard"
            
        avg_score = total_score / valid_samples
        
        if avg_score < 6:
            return "Simple (Grade < 6)"
        elif avg_score < 10:
            return "Standard (Grade 6-10)"
        elif avg_score < 14:
            return "Complex (Grade 10-14)"
        else:
            return "Academic (Grade 14+)"

    def describe(self, value: str) -> str:
        """Generate human-readable description of readability level."""
        descriptions = {
            "Simple (Grade < 6)": "The author uses simple, easy-to-read language accessible to a broad audience, with short sentences and common vocabulary.",
            "Standard (Grade 6-10)": "The author writes at a standard readability level, balancing clarity with sophistication suitable for most professional audiences.",
            "Complex (Grade 10-14)": "The author uses more complex sentence structures and vocabulary, appropriate for educated or specialized audiences.",
            "Academic (Grade 14+)": "The author writes at an academic level with sophisticated vocabulary and complex sentence structures.",
        }
        return descriptions.get(value, f"The author writes at a {value.lower()} readability level.")
