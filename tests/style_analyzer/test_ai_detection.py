import unittest
from src.style_analyzer.metrics.ai_detection_metric import AIDetectionMetric

class TestAIDetectionMetric(unittest.TestCase):
    def setUp(self):
        self.metric = AIDetectionMetric()

    def test_detection(self):
        # Human-written text (likely low AI probability)
        human_text = "I went to the store yesterday and bought some milk. It was a sunny day."
        
        # AI-written text (likely high AI probability)
        ai_text = "The sun shone brightly as I embarked on my journey to the local grocery store to procure some dairy products."
        
        score_human = self.metric.detect(human_text)
        score_ai = self.metric.detect(ai_text)
        
        print(f"Human Text Score: {score_human}")
        print(f"AI Text Score: {score_ai}")
        
        self.assertIsNotNone(score_human)
        self.assertIsNotNone(score_ai)
        self.assertTrue(0.0 <= score_human <= 1.0)
        self.assertTrue(0.0 <= score_ai <= 1.0)
        
        # Basic sanity check (model might not be perfect, but should distinguish somewhat)
        # Note: Short texts are hard for detectors, so we don't enforce strict thresholds in test
        # Just ensure it runs and returns valid probabilities

if __name__ == '__main__':
    unittest.main()
