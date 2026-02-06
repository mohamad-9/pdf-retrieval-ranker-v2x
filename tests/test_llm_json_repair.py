import unittest

from src.llm.llm_answer_builder import _extract_json_payload


class TestLLMJsonRepair(unittest.TestCase):
    def test_extract_json_payload_repairs_common_key_issues(self):
        raw = (
            '{"answer": "It’s free and doesn’t need a licence. Repeatability. Speed and efﬁciency.", '
            'bullets": ["1. It’s free and doesn’t need a licence.", "2. Repeatability.", "3. Speed and efﬁciency."], '
            'confidence: "high"}'
        )
        parsed = _extract_json_payload(raw)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["confidence"], "high")
        self.assertEqual(len(parsed["bullets"]), 3)


if __name__ == "__main__":
    unittest.main()
