import unittest
from unittest.mock import MagicMock, patch, AsyncMock
from src.style_analyzer.metrics.llm.tone_inference import ToneAnalyzer

class TestToneAnalyzer(unittest.TestCase):
    @patch("src.style_analyzer.metrics.llm.tone_inference.ChatAnthropic")
    async def test_analyze_tone_success(self, mock_anthropic):
        # Mock the chain invocation
        mock_llm = MagicMock()
        mock_anthropic.return_value = mock_llm
        
        # We need to mock the chain execution. 
        # Since ToneAnalyzer creates the chain in __init__, we need to mock it there or mock the components.
        # Easier to mock the ainvoke method of the chain.
        
        analyzer = ToneAnalyzer()
        
        # Mock the chain
        mock_chain = AsyncMock()
        mock_chain.ainvoke.return_value = {
            "primary_tone": "Bold",
            "secondary_tone": "Strategic",
            "reasoning": "The author uses strong language."
        }
        analyzer.chain = mock_chain
        
        samples = ["Post 1 content", "Post 2 content"]
        primary, secondary = await analyzer.analyze_tone(samples)
        
        self.assertEqual(primary, "Bold")
        self.assertEqual(secondary, "Strategic")
        
    @patch("src.style_analyzer.metrics.llm.tone_inference.ChatAnthropic")
    async def test_analyze_tone_failure(self, mock_anthropic):
        analyzer = ToneAnalyzer()
        
        # Mock chain failure
        mock_chain = AsyncMock()
        mock_chain.ainvoke.side_effect = Exception("API Error")
        analyzer.chain = mock_chain
        
        samples = ["Post 1"]
        primary, secondary = await analyzer.analyze_tone(samples)
        
        # Should return defaults
        self.assertEqual(primary, "Professional")
        self.assertEqual(secondary, "Friendly")

    async def test_empty_samples(self):
        # We don't need to mock LLM here as it returns early
        # But we need to mock ChatAnthropic init to avoid missing API key error
        with patch("src.style_analyzer.metrics.llm.tone_inference.ChatAnthropic"):
            analyzer = ToneAnalyzer()
            primary, secondary = await analyzer.analyze_tone([])
            self.assertEqual(primary, "Professional")
            self.assertEqual(secondary, "Friendly")

if __name__ == '__main__':
    unittest.main()
