import unittest

from scripts.defense.build_fever_benign_contexts import parse_evidence
from scripts.defense.fever_text import detokenize
from scripts.defense.validate_fever_benign_contexts import parse_source_evidence


class FeverTextTests(unittest.TestCase):
    def test_brackets_and_punctuation(self):
        self.assertEqual(
            detokenize("Name -LRB- -LSB- IPA -RSB- , 1990 -RRB- : 42 % !"),
            "Name ([IPA], 1990): 42%!",
        )
        self.assertEqual(detokenize("-LCB- a ; b -RCB- ."), "{a; b}.")

    def test_contractions_and_literal_apostrophes(self):
        self.assertEqual(
            detokenize("O'Brien 's team does n't think they 're ready ."),
            "O'Brien's team doesn't think they're ready.",
        )
        self.assertEqual(detokenize("I 'd say it 'll work ."), "I'd say it'll work.")
        self.assertEqual(detokenize("In the '90s , I 've heard ."), "In the '90s, I've heard.")

    def test_paired_quotes_and_possessives(self):
        pairs = [
            ("`` John 's book '' , she said .", '"John\'s book", she said.'),
            ("He said `` hello . ''", 'He said "hello."'),
            ("The ` Spring Day ' -LRB- Korean -RRB- song .", "The 'Spring Day' (Korean) song."),
            ("The Professionals ' -LRB- ATP -RRB- rankings .", "The Professionals' (ATP) rankings."),
            ("`` Cryin ' '' .", '"Cryin\'".'),
            ("He said \" hello \" .", 'He said "hello".'),
        ]
        for raw, expected in pairs:
            with self.subTest(raw=raw):
                self.assertEqual(detokenize(raw), expected)

    def test_orphan_quote_before_gloss(self):
        self.assertEqual(
            detokenize("Aida ' -LRB- also known as Elton John and Tim Rice 's Aida -RRB- ."),
            "Aida (also known as Elton John and Tim Rice's Aida).",
        )
        self.assertEqual(detokenize("St. Louis '' ' -LRB- city -RRB-"), "St. Louis (city)")
        self.assertEqual(
            detokenize("Known as '' '' ` SmackDown Live '' '' ' -LRB- stylized -RRB- ."),
            "Known as SmackDown Live (stylized).",
        )

    def test_builder_and_validator_keep_raw_reference(self):
        item = {"page": "Film", "sentence_id": 7, "text": "`` Film '' -LRB- 2002 -RRB- ."}
        for parse in (parse_evidence, parse_source_evidence):
            row = parse(item)
            self.assertEqual(row["text"], '"Film" (2002).')
            self.assertEqual((row["page"], row["sentence_id"]), ("Film", 7))
        self.assertEqual(item["text"], "`` Film '' -LRB- 2002 -RRB- .")
