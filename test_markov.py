"""Run with: python3 -m unittest"""
import random
import unittest

import markov
import slot_machine_markov as chars


class WordChain(unittest.TestCase):
    def generate(self, text, order, length, prompt=""):
        chain, starts = markov.build_chain(markov.tokenize(text), order)
        return markov.generate(chain, starts, order, length, 1.0, markov.tokenize(prompt))

    def test_counts_followers(self):
        chain, _ = markov.build_chain("a b a b a c".split(), 1)
        self.assertEqual(chain[("a",)], {"b": 2, "c": 1})

    def test_prompt_shorter_than_order_is_used(self):
        for seed in range(20):
            random.seed(seed)
            self.assertEqual(self.generate("one two three. four five six.", 3, 3, "four"), ["four", "five", "six"])

    def test_near_zero_temperature_picks_the_most_common(self):
        chain, _ = markov.build_chain("a b a b a c".split(), 1)
        self.assertEqual({markov.sample_next(chain[("a",)], 0) for _ in range(50)}, {"b"})

    def test_detokenize_keeps_quotes_and_brackets(self):
        text = 'She said "hello there" (quietly) and I don\'t know.'
        self.assertEqual(markov.detokenize(markov.tokenize(text)), text)


class CharacterChain(unittest.TestCase):
    def test_prompt_shorter_than_order_is_used(self):
        chain, starts = chars.build_char_chain("one two\nfour five\n", 6)
        for seed in range(20):
            random.seed(seed)
            self.assertTrue(chars.generate(chain, starts, 6, 9, 1.0, "fo").startswith("four five"))

    def test_too_little_text_says_so(self):
        self.assertIn("empty chain", chars.generate(*chars.build_char_chain("hi", 6), 6, 20, 1.0, ""))


if __name__ == "__main__":
    unittest.main()
