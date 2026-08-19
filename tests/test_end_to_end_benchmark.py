import tempfile
import unittest
from pathlib import Path

from analysis.end_to_end_benchmark import (
    parse_fasta_text,
    read_fasta,
    ungap_sequence,
)
from analysis.run_esmc_end_to_end import token_budget_batches


class EndToEndBenchmarkTest(unittest.TestCase):
    def test_ungap_sequence_matches_embedding_preprocessing(self):
        self.assertEqual(ungap_sequence("AC.-D*?"), "ACDX")

    def test_fasta_round_trip_parser(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "family.fasta"
            path.write_text(">A_HUMAN/1-3\nACD\n>B_MOUSE/1-4\nAC\nDE\n")
            names, sequences = read_fasta(path)
        self.assertEqual(names, ["A_HUMAN/1-3", "B_MOUSE/1-4"])
        self.assertEqual(sequences, ["ACD", "ACDE"])

    def test_mafft_output_parser_requires_equal_lengths(self):
        parsed = parse_fasta_text(">a\nAC-D\n>b\nACGD\n")
        self.assertEqual(parsed, {"a": "AC-D", "b": "ACGD"})
        with self.assertRaises(ValueError):
            parse_fasta_text(">a\nACD\n>b\nACGD\n")

    def test_token_batches_respect_budget_and_cover_sequences(self):
        sequences = ["A" * length for length in [10, 100, 20, 90, 30]]
        batches = token_budget_batches(
            sequences,
            token_budget=250,
            max_batch_size=3,
        )
        flattened = [index for batch in batches for index in batch]
        self.assertEqual(sorted(flattened), list(range(len(sequences))))
        for batch in batches:
            padded = max(len(sequences[index]) + 2 for index in batch) * len(
                batch
            )
            self.assertLessEqual(padded, 250)
            self.assertLessEqual(len(batch), 3)


if __name__ == "__main__":
    unittest.main()
