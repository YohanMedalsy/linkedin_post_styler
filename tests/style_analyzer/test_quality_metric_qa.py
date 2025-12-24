import unittest
import time
from src.style_analyzer.metrics.quality_metric import WritingQualityMetric

class TestQualityMetricQA(unittest.TestCase):
    def setUp(self):
        self.metric = WritingQualityMetric()

    def test_performance_caching(self):
        """QA: Ensure model is cached and inference is fast on second run."""
        samples = [
            "The quick brown fox jumps over the lazy dog.",
            "Artificial Intelligence is transforming the world.",
            "Good writing is essential for clear communication."
        ]
        
        start_time = time.time()
        self.metric.infer(samples)
        duration_1 = time.time() - start_time
        print(f"\nPerformance: First run took {duration_1:.4f}s")
        
        start_time = time.time()
        self.metric.infer(samples)
        duration_2 = time.time() - start_time
        print(f"Performance: Second run took {duration_2:.4f}s")
        
        # Second run should be significantly faster (no model load)
        # Note: If first run is fast (OS cache), second should still be fast.
        self.assertLess(duration_2, 1.0, "Second run should be sub-second")

    def test_edge_cases(self):
        """QA: Handle empty, short, and weird inputs."""
        self.assertIsNone(self.metric.infer([]))
        self.assertIsNone(self.metric.infer(None))
        
        # Very short (might be skipped by logic > 3 chars)
        score = self.metric.infer(["Hi", "Yo"])
        self.assertIsNone(score, "Should return None for too short inputs")
        
        # Punctuation only
        score = self.metric.infer(["...", "!!!"])
        self.assertIsNone(score, "Should ignore punctuation-only strings")

    def test_adversarial_grammar(self):
        """AI Engineer: Test linguistic acceptability vs meaning."""
        
        # 1. Chomsky's famous sentence: Grammatically correct but nonsense.
        # CoLA might rate this lower than 1.0 because it's semantically weird, but should be > 0.4
        chomsky = ["Colorless green ideas sleep furiously."]
        score_chomsky = self.metric.infer(chomsky)
        print(f"\nChomsky Score (Grammar OK, Nonsense): {score_chomsky}")
        self.assertGreater(score_chomsky, 0.4, "Should rate grammatically correct nonsense as at least Moderate")
        
        # 2. Word salad: Grammatically incorrect.
        salad = ["Furiously sleep ideas green colorless."]
        score_salad = self.metric.infer(salad)
        print(f"Word Salad Score (Grammar Bad): {score_salad}")
        self.assertLess(score_salad, 0.5, "Should rate word salad as Low")

    def test_mixed_content(self):
        """QA: Mixed quality in one batch."""
        samples = [
            "This is a perfect sentence.",
            "Me no like grammar.",
            "Another perfect sentence here."
        ]
        score = self.metric.infer(samples)
        print(f"\nMixed Content Score: {score}")
        # Should be roughly (1.0 + 0.1 + 1.0) / 3 ~= 0.7
        # Allow wider range due to model variance
        self.assertTrue(0.5 < score < 0.9)

if __name__ == "__main__":
    unittest.main()
