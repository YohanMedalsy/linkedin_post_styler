import re
import math
from typing import List, Dict
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import textstat
from src.shared.nlp_utils import get_spacy_model

class StyleVectorCalculator:
    """
    Calculates a normalized 6-dimensional style vector for text.
    Used for structural style matching (cosine similarity).
    """
    
    def __init__(self):
        self.nlp = get_spacy_model()  # Use cached singleton
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        
    def calculate_vector(self, text: str) -> List[float]:
        """
        Calculate the 22-dimensional normalized style vector.
        Returns a list of 22 floats (0.0 - 1.0).
        """
        doc = self.nlp(text)
        sentences = list(doc.sents)
        words = [t for t in doc if not t.is_punct and not t.is_space]
        word_count = max(len(words), 1)
        char_count = len(text)
        
        # --- 1. Structural Metrics (6) ---
        # 1. Hashtag Density (Cap at 0.1)
        hashtags = len(re.findall(r'#\w+', text))
        norm_hashtags = min(hashtags / word_count / 0.1, 1.0)
        
        # 2. Link Density (Cap at 0.05)
        links = len(re.findall(r'https?://\S+', text))
        norm_links = min(links / word_count / 0.05, 1.0)
        
        # 3. Mention Density (Cap at 0.05)
        mentions = len(re.findall(r'@\w+', text))
        norm_mentions = min(mentions / word_count / 0.05, 1.0)
        
        # 4. CTA Presence (Binary-ish)
        cta_patterns = [r'link in bio', r'sign up', r'register', r'click here', r'learn more', r'comment below', r'thoughts\?']
        has_cta = 1.0 if any(re.search(p, text.lower()) for p in cta_patterns) else 0.0
        
        # 5. List Formatting (Binary)
        has_bullets = 1.0 if re.search(r'^[-*•]\s', text, re.MULTILINE) or re.search(r'^\d+\.\s', text, re.MULTILINE) else 0.0
        
        # 6. Line Break Density (Cap at 0.2 per char -> very spaced out)
        line_breaks = text.count('\n')
        norm_line_breaks = min(line_breaks / char_count / 0.05, 1.0)
        
        # --- 2. Communication Metrics (5) ---
        # 7-9. Sentiment (Pos, Neg, Intensity)
        scores = self.sentiment_analyzer.polarity_scores(text)
        total_sent = scores['pos'] + scores['neg'] + scores['neu'] or 1.0
        norm_pos = scores['pos'] / total_sent
        norm_neg = scores['neg'] / total_sent
        norm_intensity = abs(scores['compound']) # Already 0-1
        
        # 10. Hedging Density (Cap at 0.05)
        hedging_terms = ["maybe", "perhaps", "possibly", "might", "could", "seem", "tend", "i think"]
        hedging_count = sum(text.lower().count(t) for t in hedging_terms)
        norm_hedging = min(hedging_count / word_count / 0.05, 1.0)
        
        # 11. Formality (Heuristic: Avg Word Len + Latinate suffixes - Contractions)
        # Simplified: Use Flesch Reading Ease (0-100) inverted and normalized
        try:
            fre = textstat.flesch_reading_ease(text)
        except:
            fre = 60.0
        # Lower FRE = Higher Formality. Map 100->0, 0->1.
        norm_formality = 1.0 - (max(0, min(100, fre)) / 100.0)
        
        # --- 3. Punctuation Metrics (6) ---
        # 12. Exclamation Density (Cap at 0.05)
        norm_excl = min(text.count('!') / word_count / 0.05, 1.0)
        
        # 13. Question Density (Cap at 0.05)
        norm_quest = min(text.count('?') / word_count / 0.05, 1.0)
        
        # 14. Ellipsis Density (Cap at 0.02)
        norm_ellipsis = min(text.count('...') / word_count / 0.02, 1.0)
        
        # 15. Quote Density (Cap at 0.02)
        norm_quotes = min((text.count('"') + text.count("'")) / word_count / 0.05, 1.0)
        
        # 16. Dash Density (Cap at 0.02)
        norm_dashes = min((text.count('-') + text.count('—')) / word_count / 0.02, 1.0)
        
        # 17. Overall Punctuation Density (Cap at 0.2)
        punct_chars = len(re.findall(r'[^\w\s]', text))
        norm_punct_overall = min(punct_chars / word_count / 0.2, 1.0)
        
        # --- 4. Basic Metrics (5) ---
        # 18. Sentence Length (Cap at 40)
        if not sentences:
            avg_sent_len = 0
        else:
            avg_sent_len = sum(len(sent) for sent in sentences) / len(sentences)
        norm_sent_len = min(avg_sent_len / 40.0, 1.0)
        
        # 19. Emoji Density (Cap at 0.1)
        emoji_count = len(re.findall(r'[^\w\s,.]', text)) # Simple heuristic
        norm_emoji = min(emoji_count / word_count / 0.1, 1.0)
        
        # 20. Vocabulary Complexity (Avg Word Length, Cap at 8 chars)
        avg_word_len = sum(len(w) for w in words) / word_count
        norm_vocab = min(avg_word_len / 8.0, 1.0)
        
        # 21. Adjective Density (Cap at 0.15)
        adj_count = sum(1 for t in doc if t.pos_ == 'ADJ')
        norm_adj = min(adj_count / word_count / 0.15, 1.0)
        
        # 22. Adverb Density (Cap at 0.10)
        adv_count = sum(1 for t in doc if t.pos_ == 'ADV')
        norm_adv = min(adv_count / word_count / 0.10, 1.0)
        
        return [
            norm_hashtags, norm_links, norm_mentions, has_cta, has_bullets, norm_line_breaks, # 1-6
            norm_pos, norm_neg, norm_intensity, norm_hedging, norm_formality, # 7-11
            norm_excl, norm_quest, norm_ellipsis, norm_quotes, norm_dashes, norm_punct_overall, # 12-17
            norm_sent_len, norm_emoji, norm_vocab, norm_adj, norm_adv # 18-22
        ]

    def calculate_cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(b * b for b in vec2))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
            
        return dot_product / (magnitude1 * magnitude2)
