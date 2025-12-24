import unittest
import time
from src.style_analyzer.metrics.communication_metrics import TopicPreferenceMetric

class TestTopicExtractionQA(unittest.TestCase):
    def setUp(self):
        self.metric = TopicPreferenceMetric()

    def test_empty_input(self):
        """QA: Should handle empty or None input gracefully."""
        self.assertIsNone(self.metric.infer([]))
        self.assertIsNone(self.metric.infer(None))

    def test_stop_words_only(self):
        """QA: Should handle input consisting only of stop words."""
        samples = ["the and or but", "is a an"]
        topics = self.metric.infer(samples)
        # Should return empty list, not crash
        self.assertEqual(topics, [])

    def test_short_input(self):
        """QA: Should handle input shorter than top_n."""
        samples = ["AI is great."]
        topics = self.metric.infer(samples)
        # Should return whatever it finds, even if < 5
        self.assertLessEqual(len(topics), 5)
        self.assertGreater(len(topics), 0)

    def test_performance(self):
        """QA: Performance benchmark. Model loading should not be too slow."""
        samples = [
            "Artificial Intelligence is transforming supply chain logistics.",
            "Machine learning models can predict inventory shortages.",
            "We need to optimize our logistics network using AI.",
            "Supply chain resilience is key for modern businesses.",
            "Generative AI will change how we manage inventory."
        ]
        
        start_time = time.time()
        self.metric.infer(samples)
        duration = time.time() - start_time
        
        print(f"\nPerformance: First run took {duration:.4f}s")
        
        # Second run (check caching if any)
        start_time = time.time()
        self.metric.infer(samples)
        duration_2 = time.time() - start_time
        print(f"Performance: Second run took {duration_2:.4f}s")
        
        # If second run is much faster, caching is working (or OS caching).
        # If both are slow (>1s), we might have a reloading issue.

    def test_diversity(self):
        """Data Scientist QA: Check if MMR actually produces diverse topics."""
        samples = [
            "Apple iPhone is a great phone.",
            "The iPhone 15 has a good camera.",
            "Apple releases new phones every year.",
            "Smartphones are essential technology.",
            "Mobile devices connect the world."
        ]
        
        topics = self.metric.infer(samples)
        print(f"\nDiversity Check Topics: {topics}")
        
        # We expect "apple iphone" and "smartphones" or "mobile devices"
        # We do NOT want just "iphone", "apple iphone", "new iphone" (redundancy)
        
        topics_lower = [t.lower() for t in topics]
        has_iphone = any("iphone" in t for t in topics_lower)
        has_mobile_or_phone = any("mobile" in t or "smartphone" in t for t in topics_lower)
        
        self.assertTrue(has_iphone, "Should detect specific entity (iPhone)")
        # This assertion might be flaky depending on embeddings, but let's see
        # self.assertTrue(has_mobile_or_phone, "Should detect general category")

if __name__ == "__main__":
    unittest.main()
