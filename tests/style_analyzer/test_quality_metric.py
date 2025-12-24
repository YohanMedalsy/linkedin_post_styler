import unittest
from src.style_analyzer.metrics.quality_metric import WritingQualityMetric

class TestWritingQualityMetric(unittest.TestCase):
    def setUp(self):
        self.metric = WritingQualityMetric()

    def test_good_quality(self):
        """Should score high for grammatically correct sentences."""
        samples = [
            "The quick brown fox jumps over the lazy dog.",
            "Artificial Intelligence is transforming the world.",
            "Good writing is essential for clear communication."
        ]
        score = self.metric.infer(samples)
        print(f"Good Quality Score: {score}")
        self.assertIsNotNone(score)
        self.assertGreater(score, 0.7)

    def test_bad_quality(self):
        """Should score low for grammatically incorrect sentences."""
        samples = [
            "Me go store buy food.",
            "The quick brown fox jump over lazy dog.", # Missing article/agreement
            "Why you no answer me?"
        ]
        score = self.metric.infer(samples)
        print(f"Bad Quality Score: {score}")
        self.assertIsNotNone(score)
        self.assertLess(score, 0.6)

    def test_mixed_quality(self):
        """Should score somewhere in between."""
        samples = [
            "The quick brown fox jumps over the lazy dog.", # Good
            "Me go store." # Bad
        ]
        score = self.metric.infer(samples)
        print(f"Mixed Quality Score: {score}")
        self.assertIsNotNone(score)
        self.assertTrue(0.3 < score < 0.9)

if __name__ == "__main__":
    unittest.main()
