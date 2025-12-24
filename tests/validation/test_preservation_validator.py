import unittest
from src.validation.preservation_validator import PreservationValidator

class TestPreservationValidator(unittest.TestCase):
    def setUp(self):
        self.validator = PreservationValidator(threshold=0.95)

    def test_exact_preservation(self):
        original = "Check out @oktopost and #B2BMarketing at https://oktopost.com"
        restyled = "You should really check out @oktopost for great #B2BMarketing insights! https://oktopost.com"
        result = self.validator.validate(original, restyled)
        self.assertTrue(result.passed)
        self.assertEqual(result.score, 1.0)
        self.assertEqual(len(result.missing_items), 0)

    def test_missing_mention(self):
        original = "Thanks to @JohnDoe for the help!"
        restyled = "Thanks to John for the help!" # Missing @JohnDoe (entity might be John, but mention is @JohnDoe)
        result = self.validator.validate(original, restyled)
        # @JohnDoe is social pattern. John is PERSON entity.
        # If @JohnDoe is missing, it should fail if it's the only item.
        self.assertFalse(result.passed)
        self.assertIn("@JohnDoe", result.missing_items)

    def test_missing_url(self):
        original = "Read more: https://example.com"
        restyled = "Read more at our website."
        result = self.validator.validate(original, restyled)
        self.assertFalse(result.passed)
        self.assertIn("https://example.com", result.missing_items)

    def test_case_insensitivity(self):
        original = "Meeting with Google today."
        restyled = "meeting with google today."
        result = self.validator.validate(original, restyled)
        self.assertTrue(result.passed)
        self.assertEqual(result.score, 1.0)

    def test_no_entities(self):
        original = "Just a simple post with no entities."
        restyled = "A rewritten simple post."
        result = self.validator.validate(original, restyled)
        self.assertTrue(result.passed)
        self.assertEqual(result.score, 1.0)

if __name__ == '__main__':
    unittest.main()
