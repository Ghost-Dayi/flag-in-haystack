import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('kvpress'), 'optional kvpress')
class BatchTests(unittest.TestCase):
    def test_batch_matches_individual_greedy_sequences(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA required')
        from transformers import LlamaConfig,LlamaForCausalLM,Qwen3Config,Qwen3ForCausalLM
        from flag_haystack.kvpress_eval import decode,build_press
        from flag_haystack.kvpress_batch import decode_batch
        class Tokenizer:
            def decode(self, ids, **kwargs):
                return [int(i) for i in ids]
        for config_class,model_class in [(LlamaConfig,LlamaForCausalLM),(Qwen3Config,Qwen3ForCausalLM)]:
            torch.manual_seed(7)
            config=config_class(vocab_size=128,hidden_size=64,intermediate_size=128,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=16,eos_token_id=None,pad_token_id=0)
            config._attn_implementation='sdpa'
            model=model_class(config).cuda().eval()
            ids=torch.randint(1,128,(2,100),device='cuda')
            with torch.inference_mode():
                for method in ['full','snapkv','expected_attention','knorm','tova','pyramidkv','lagkv','keydiff']:
                    press=lambda: None if method=='full' else build_press(method,.5)
                    values=decode_batch(model,Tokenizer(),ids,press(),5)
                    expected=[decode(model,Tokenizer(),ids[i:i+1],press(),5) for i in range(2)]
                    with self.subTest(model=model_class.__name__,press=method):
                        self.assertEqual([v[0] for v in values],[v[0] for v in expected])
                        self.assertEqual(values[0][1]['cache_tokens_per_layer'],expected[0][1]['cache_tokens_per_layer'])
