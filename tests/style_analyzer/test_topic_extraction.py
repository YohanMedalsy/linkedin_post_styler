import unittest
from src.style_analyzer.metrics.communication_metrics import TopicPreferenceMetric

class TestTopicExtraction(unittest.TestCase):
    def test_keybert_extraction(self):
        metric = TopicPreferenceMetric()
        
        # Sample posts about AI and Supply Chain
        samples = [
            "Artificial Intelligence is transforming supply chain logistics.",
            "Machine learning models can predict inventory shortages.",
            "We need to optimize our logistics network using AI.",
            "Supply chain resilience is key for modern businesses.",
            "Generative AI will change how we manage inventory."
        ]
        
        topics = metric.infer(samples)
        print(f"Extracted Topics: {topics}")
        
        self.assertIsInstance(topics, list)
        self.assertGreater(len(topics), 0)
        
        # Check if relevant keywords are found (partial match)
        relevant_keywords = ["supply chain", "artificial intelligence", "logistics", "inventory", "machine learning"]
        topics_lower = [t.lower() for t in topics]
        
        # e.g., "ai supply" contains "ai", "optimize logistics" contains "logistics"
        found = False
        for keyword in relevant_keywords:
            for topic in topics_lower:
                if keyword in topic:
                    found = True
                    break
            if found:
                break
        
        self.assertTrue(found, f"No relevant keywords found in {topics}")

if __name__ == "__main__":
    unittest.main()
