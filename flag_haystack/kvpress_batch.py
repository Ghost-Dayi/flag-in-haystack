"""Equal-length batching: preserve each prompt's exact receipt tokens, without padding."""
import contextlib
import time
import torch
from transformers import DynamicCache


@torch.inference_mode()
def decode_batch(model, tokenizer, ids, press, max_new_tokens=128):
    cache = DynamicCache()
    batch, length = ids.shape
    torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    with press(model) if press is not None else contextlib.nullcontext():
        model.model(input_ids=ids[:, :-1], past_key_values=cache, use_cache=True)
    torch.cuda.synchronize(model.device)
    prefill_seconds = time.perf_counter() - start
    lengths = [cache.get_seq_length(i) for i in range(len(cache))]
    effective = []
    for i, layer in enumerate(model.model.layers):
        masked = getattr(layer.self_attn, 'masked_key_indices', None)
        pruned = len(masked[0]) if masked is not None else 0
        effective.append(lengths[i] - pruned / (batch * model.config.num_key_value_heads))
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    generated = [[] for _ in range(batch)]
    done = [False] * batch
    current = ids[:, -1:]
    for position in range(length - 1, length - 1 + max_new_tokens):
        positions = torch.full((batch, 1), position, device=model.device, dtype=torch.long)
        outputs = model(input_ids=current, past_key_values=cache, position_ids=positions,
                        cache_position=positions[0], use_cache=True, logits_to_keep=1)
        current = outputs.logits[:, -1].argmax(-1, keepdim=True)
        for index, token in enumerate(current.flatten().tolist()):
            if not done[index]:
                generated[index].append(token)
                done[index] = token in eos
        if all(done):
            break
    torch.cuda.synchronize(model.device)
    total = time.perf_counter() - start
    stats = {'prefill_seconds': prefill_seconds / batch, 'total_seconds': total / batch,
             'batch_wall_seconds': total, 'batch_size': batch, 'prefill_tokens': length - 1,
             'cache_tokens_per_layer': lengths, 'effective_cache_tokens_per_layer': effective,
             'physical_retained_fraction': sum(lengths)/(len(lengths)*(length-1)),
             'actual_retained_fraction': sum(effective)/(len(lengths)*(length-1))}
    return [(tokenizer.decode(tokens, skip_special_tokens=True), {**stats, 'generated_tokens': len(tokens)})
            for tokens in generated]
