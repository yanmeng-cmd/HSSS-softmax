import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from longformer_common.hardware_softmax import DEFAULT_SOFTMAX_PROFILE, HardwareSoftmaxRuntime


class RuntimeTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_matches_reference_outputs_and_pruning(self):
        from longformer_common.cuda_softmax import simulate_q7_cuda
        torch.manual_seed(2029)
        runtime = HardwareSoftmaxRuntime(DEFAULT_SOFTMAX_PROFILE)
        for depth in (8, 520, 1024, 2048, 3072):
            model = runtime._get_model(depth)
            rows = torch.randn(17, depth, device="cuda") * 4
            rows[0] = 0
            rows[1] = -float("inf")
            rows[2, depth // 2:] = -float("inf")
            rows[3] = torch.linspace(-30, 30, depth, device="cuda")
            expected, expected_stats = model.simulate_rows_fast(rows.cpu().numpy())
            actual, actual_stats = simulate_q7_cuda(model, rows)
            np.testing.assert_array_equal(actual.cpu().numpy(), expected)
            self.assertEqual(actual_stats, expected_stats)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers is unavailable")
    def test_surrogate_gradient_matches_exact_softmax(self):
        from longformer_common.adaptation import ApproximateForward
        torch.manual_seed(2029)
        scores = torch.randn(3, 8, requires_grad=True)
        exact = scores.detach().softmax(-1)
        approximate = torch.round(exact * 128) / 128
        upstream = torch.randn_like(scores)
        actual = torch.autograd.grad(ApproximateForward.apply(scores, approximate, exact), scores, upstream)[0]
        reference_scores = scores.detach().clone().requires_grad_()
        expected = torch.autograd.grad(reference_scores.softmax(-1), reference_scores, upstream)[0]
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "Transformers is unavailable")
    def test_recovery_cache_is_reused_across_context_lengths(self):
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import LongformerConfig, LongformerForSequenceClassification, PreTrainedTokenizerFast
        from longformer_common import adaptation
        from longformer_imdb import imdb_eval
        backend = Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "good": 2, "bad": 3, "film": 4}, unk_token="<unk>"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>")
        rows = [{"text": "good film", "label": 1}, {"text": "bad film", "label": 0}]
        config = LongformerConfig(vocab_size=5, hidden_size=8, num_hidden_layers=1,
                                  num_attention_heads=2, intermediate_size=16,
                                  attention_window=8, max_position_embeddings=32,
                                  pad_token_id=0, num_labels=2)
        args = SimpleNamespace(sft_model="", adaptation_steps=1, local_files_only=True,
                               input_format="fp16")
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            LongformerForSequenceClassification(config).save_pretrained(source)
            dev = {1024: rows, 2048: rows}
            with patch.object(adaptation, "CACHE_ROOT", Path(temporary) / "cache"), patch.object(
                    adaptation, "_prepare", return_value=(rows, dev, {"train": "a", "validation": "b", "test": "c"})), patch.object(
                    imdb_eval, "tqdm", side_effect=lambda items, **kwargs: items):
                tokenizer("good film", truncation=True, max_length=1024)
                first = adaptation.ensure_checkpoint("imdb", str(source), tokenizer, args,
                                                     torch.device("cpu"), DEFAULT_SOFTMAX_PROFILE)
                self.assertTrue((first / "config.json").exists())
                tokenizer("good film", truncation=True, max_length=2048)
                with patch.object(adaptation, "_validate", side_effect=AssertionError("Cache hit retrained the model")):
                    second = adaptation.ensure_checkpoint("imdb", str(source), tokenizer, args,
                                                          torch.device("cpu"), DEFAULT_SOFTMAX_PROFILE)
                self.assertEqual(first, second)

    def test_enabling_cuda_twice_preserves_cpu_fallback(self):
        from longformer_common.cuda_softmax import enable_cuda_hsss, _REFERENCE_CALL
        scores = torch.tensor([[1., 2., -1., 0., 3., -2., 1., 0.]])
        expected = _REFERENCE_CALL(HardwareSoftmaxRuntime(DEFAULT_SOFTMAX_PROFILE), scores)
        try:
            enable_cuda_hsss()
            enable_cuda_hsss()
            actual = HardwareSoftmaxRuntime(DEFAULT_SOFTMAX_PROFILE)(scores)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        finally:
            HardwareSoftmaxRuntime.__call__ = _REFERENCE_CALL


if __name__ == "__main__":
    unittest.main()
