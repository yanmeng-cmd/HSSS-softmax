import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class MakeInterfaceTests(unittest.TestCase):
    def run_make(self, task, context=None):
        env = {**os.environ, "DRY_RUN": "1", "EVAL_PYTHON": sys.executable, "MAX_SAMPLES": "0", "MODEL_DTYPE": "float32"}
        env.pop("CONTEXT", None)
        return subprocess.run(["make", "longformer", task] + ([context] if context else []), cwd=ROOT / "model",
                              env=env, text=True, capture_output=True)

    def test_imdb_supported_lengths_include_sft_and_full_split(self):
        for length in ("1k", "2k"):
            result = self.run_make("imdb", length)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--include-sft", result.stdout)
            self.assertIn("--max-samples 0", result.stdout)

    def test_imdb_defaults_to_2k(self):
        result = self.run_make("imdb")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--max-length 2048", result.stdout)

    def test_imdb_4k_is_rejected(self):
        result = self.run_make("imdb", "4k")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("IMDb supports 1k and 2k only", result.stderr)

    def test_wiki_keeps_4k_and_sft(self):
        result = self.run_make("wiki", "4k")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--max-length 4096", result.stdout)
        self.assertIn("--include-sft", result.stdout)
        self.assertIn("--model-dtype float32", result.stdout)


if __name__ == "__main__":
    unittest.main()
