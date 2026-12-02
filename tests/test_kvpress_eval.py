"""Optional integration tests: PYTHONPATH must also include the kvpress checkout."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from flag_haystack.kvpress_eval import build_press, read_completed, select_cases
from flag_haystack.__main__ import load_split


class SelectionTests(unittest.TestCase):
    def test_resume_keeps_complete_records_and_repairs_torn_tail(self):
        row = {"id": "a", "prediction": "value", "score": {}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps(row) + '\n{"id":')
            self.assertEqual(read_completed(path, {"a"}), {"a": row})
            self.assertEqual(path.read_text(), json.dumps(row) + '\n')
            path.write_text(json.dumps(row))
            self.assertEqual(read_completed(path, {"a"}), {"a": row})
            self.assertTrue(path.read_bytes().endswith(b'\n'))
            path.write_text((json.dumps(row) + '\n') * 2)
            with self.assertRaises(ValueError):
                read_completed(path, {"a"})
            path.write_text('{broken}\n')
            with self.assertRaises(ValueError):
                read_completed(path, {"a"})

    def test_stratified_and_repeatable(self):
        _, cases, _, _ = load_split("v4")
        selected = select_cases(cases, 32, 42)
        self.assertEqual(selected, select_cases(cases, 32, 42))
        self.assertEqual(len({c["case_id"] for c in selected}), 32)
        self.assertEqual(len({(c["encoding"], c["carrier"]) for c in selected}), 32)
        with self.assertRaises(ValueError):
            select_cases(cases, 0, 42)


@unittest.skipUnless(importlib.util.find_spec("kvpress"), "optional kvpress dependency")
class InferenceTests(unittest.TestCase):
    def test_split_prefill_matches_generate_and_press_reduces_cache(self):
        import torch
        import kvpress
        from types import MethodType, SimpleNamespace
        from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
        from flag_haystack.kvpress_eval import decode

        if not torch.cuda.is_available():
            self.skipTest("decode timing requires CUDA")

        class Tokenizer:
            @staticmethod
            def decode(ids, **kwargs):
                return [int(token) for token in ids]

        for config_class, model_class in ((LlamaConfig, LlamaForCausalLM), (Qwen3Config, Qwen3ForCausalLM)):
            with self.subTest(model=model_class.__name__), torch.inference_mode():
                torch.manual_seed(3)
                config = config_class(vocab_size=128, hidden_size=64, intermediate_size=128,
                                      num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=16, eos_token_id=None,
                                      pad_token_id=0, attention_dropout=0.0)
                config._attn_implementation = "sdpa"
                model = model_class(config).cuda().eval()
                ids = torch.randint(1, 128, (1, 100), device="cuda")
                expected = model.generate(ids, max_new_tokens=5, do_sample=False,
                                          attention_mask=torch.ones_like(ids))[0, 100:].tolist()
                actual, stats = decode(model, Tokenizer(), ids, None, 5)
                self.assertEqual(actual, expected)
                self.assertEqual(stats["cache_tokens_per_layer"], [99, 99])
                _, stats = decode(model, Tokenizer(), ids, kvpress.SnapKVPress(compression_ratio=0.5), 5)
                self.assertEqual(stats["cache_tokens_per_layer"], [49, 49])

                # Compare compressed generation to upstream's exact _forward path.
                pipe = SimpleNamespace(model=model, tokenizer=Tokenizer())
                pipeline = kvpress.KVPressTextGenerationPipeline
                pipe.generate_answer = MethodType(pipeline.generate_answer, pipe)
                pipe._remove_answer_from_cache = MethodType(pipeline._remove_answer_from_cache, pipe)
                for press_class in (kvpress.SnapKVPress, kvpress.ExpectedAttentionPress):
                    actual, _ = decode(model, Tokenizer(), ids, press_class(compression_ratio=0.9), 5)
                    expected = pipeline._forward(
                        pipe, {"context_ids": ids[:, :-1], "questions_ids": [ids[:, -1:]]},
                        max_new_tokens=5, press=press_class(compression_ratio=0.9),
                    )[0]
                    self.assertEqual(str(actual), expected)
                for name in ("adakv", "chunkkv"):
                    actual, stats = decode(model, Tokenizer(), ids, build_press(name, 0.9), 5)
                    expected = pipeline._forward(
                        pipe, {"context_ids": ids[:, :-1], "questions_ids": [ids[:, -1:]]},
                        max_new_tokens=5, press=build_press(name, 0.9),
                    )[0]
                    self.assertEqual(str(actual), expected)
                    self.assertLess(stats["actual_retained_fraction"], 0.25)
                    if name == "adakv":
                        self.assertEqual(stats["physical_retained_fraction"], 1.0)
