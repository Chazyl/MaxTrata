"""Hermetic tests for tools/inkling_token_text.py (no network, GPU, SSH or third-party libs)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_token_text as tt  # noqa: E402


class SplitTests(unittest.TestCase):
    def test_o200k_split_of_fixed_prompt(self):
        self.assertEqual(tt.split_pretokens("The capital of France is"),
                         ["The", " capital", " of", " France", " is"])

    def test_split_is_a_partition(self):
        text = "  mixed CASE, digits 12345 and naïve café 👋  "
        self.assertEqual("".join(tt.split_pretokens(text)), text)


class SyntheticTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tokenizer_json, self.template = tt._write_synthetic(self.tmp.name)
        self.tok = tt.load_tokenizer(self.tokenizer_json, self.template)

    def test_round_trip_corpus(self):
        for text in ["", "Hello, world!", "你好，世界", "👋🚀", "e\u0301 combining", "  spaces  "]:
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_special_token_scan(self):
        ids = self.tok.encode("<|message_user|>hi<|end_message|>")
        self.assertEqual(ids[0], 258)
        self.assertEqual(ids[-1], 259)

    def test_merge_rank_applied(self):
        self.assertEqual(self.tok.encode("ab"), [256])

    def test_chat_prompt_round_trips(self):
        chat = self.tok.encode_chat("The capital of France is")
        self.assertIn("<|message_user|>", chat["prompt"])
        self.assertEqual(self.tok.decode(chat["ids"]), chat["prompt"])

    def test_decode_outside_vocab_raises(self):
        with self.assertRaises(IndexError):
            self.tok.decode([999999])

    def test_self_test_passes(self):
        self.assertEqual(tt.self_test(), 0)


class BuildPromptTests(unittest.TestCase):
    def test_missing_role_token_raises(self):
        with self.assertRaises(KeyError):
            tt.build_chat_prompt("hi", {})

    def test_prompt_uses_literal_role_tokens(self):
        roles = {"<|message_system|>": 1, "<|message_user|>": 2, "<|message_model|>": 3,
                 "<|content_text|>": 4, "<|end_message|>": 5}
        prompt = tt.build_chat_prompt("hello", roles)
        self.assertTrue(prompt.startswith("<|message_system|><|content_text|>"))
        self.assertIn("hello", prompt)
        self.assertTrue(prompt.endswith("<|message_model|><|content_text|>"))


if __name__ == "__main__":
    unittest.main()
