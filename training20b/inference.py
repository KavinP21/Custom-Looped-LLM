"""Checkpoint-native inference shared by evaluation, batched decoding, and interactive chat."""
from __future__ import annotations
from collections import Counter
import contextlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from .cache import QuantizedStaticKVCache, StaticKVCache
from .checkpoint import load_checkpoint_bundle
from .formatting import encode_chat, tokenizer_identity, validate_tokenizer
from .model import TrainingModel, run_sandwich_block
from .reference.config import ModelConfig


class _StagedCacheProxy:
    """Stage coda KV appends without mutating the underlying StaticKVCache until exit."""

    def __init__(self, cache):
        self._cache = cache
        self.position = cache.position
        self.staged = {}

    def append(self, key, k, v):
        self.staged[key] = (k, v)
        previous = self._cache.get_kv(key, dtype=k.dtype) if hasattr(self._cache, 'get_kv') else self._cache.entries.get(key)
        if previous is None:
            return k, v
        return torch.cat((previous[0], k), dim=-2), torch.cat((previous[1], v), dim=-2)


def make_kv_cache(capacity: int, *, kv_cache_type: str = 'bf16'):
    if kv_cache_type == 'bf16':
        return StaticKVCache(capacity)
    if kv_cache_type == 'int8':
        return QuantizedStaticKVCache(capacity)
    raise ValueError(f'Unknown kv_cache_type: {kv_cache_type}')


def _sample_from_logits(logits, *, temperature, top_p, rng):
    """Sample one token per batch item from [B, V] logits."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    bsz = logits.shape[0]
    out = []
    for b in range(bsz):
        scores, indices = (logits[b] / temperature).sort(descending=True)
        probs = scores.softmax(-1)
        remove = probs.cumsum(-1) - probs > top_p
        probs = probs.masked_fill(remove, 0)
        probs = probs / probs.sum()
        if rng.device == probs.device:
            tok = indices[torch.multinomial(probs, 1, generator=rng)]
        else:
            tok = indices[torch.multinomial(probs.cpu(), 1, generator=rng).to(indices.device)]
        out.append(tok)
    return torch.cat(out, dim=0)


class Generator:
    def __init__(self, checkpoint, tokenizer_path='assets/tokenizer', device='cuda', *,
                 context=2048, kv_cache_type='bf16', compile_decode=False):
        from transformers import AutoTokenizer
        if kv_cache_type not in ('bf16', 'int8'):
            raise ValueError('kv_cache_type must be "bf16" or "int8"')
        self.device = torch.device(device)
        self.kv_cache_type = kv_cache_type
        saved = load_checkpoint_bundle(checkpoint)
        cfg = ModelConfig.from_dict(saved.get('model_config') or saved['config']['model'])
        maximum = saved.get('supported_context', 2048)
        if context > maximum:
            raise ValueError(f'Checkpoint was trained up to {maximum} positions; requested {context}')
        if context not in (2048, 8192, 16384, 32768):
            raise ValueError('Use an explicit trained 2K/8K/16K/32K context preset')
        self.model = TrainingModel(cfg, initialize=False)
        self.model.apply_enhancements_from_dict(saved.get('enhancements'))
        self.model.load_state_dict(saved['model'], strict=True)
        dtype = torch.bfloat16 if self.device.type in ('cuda', 'mps') else torch.float32
        self.model.to(device=self.device, dtype=dtype).eval()
        # Build RoPE in float32 AFTER casting weights. Never quantize its positions.
        self.model.set_rope(context, context / 2048)
        self.context = context
        self.compile_decode = bool(compile_decode and self.device.type == 'cuda')
        self._compiled_core_step = (
            torch.compile(self._run_core_iteration_plain, dynamic=True)
            if self.compile_decode and self.model.loop_adapters is None and self.model.kv_share_interval == 1
            else None
        )
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        validate_tokenizer(self.tokenizer)
        self.tokenizer_hash = tokenizer_identity(self.tokenizer)
        expected = saved.get('tokenizer_sha256') or json.loads(
            (Path(tokenizer_path) / 'contract.json').read_text()
        )['tokenizer_sha256']
        if expected != self.tokenizer_hash:
            raise ValueError('Checkpoint/tokenizer mismatch')

    def _build_states(self, batch_size, total_len, rng):
        model = self.model
        dtype = model.embedding.weight.dtype
        dummy = torch.empty(batch_size, total_len, model.config.d_model, device=self.device, dtype=dtype)
        return model.resolve_initial_state(dummy, generator=rng)

    def _run_core_iteration_plain(self, state, h, cos, sin, cache, r):
        model = self.model
        state = model.adapter(torch.cat((state, h), -1))
        for i, block in enumerate(model.core):
            state = block(state, cos, sin, cache=cache, cache_key=('core', r, i))
        return state

    def _run_core_iteration(self, r, state, h, cos, sin, cache, group_kvs):
        model = self.model
        if (model.loop_adapters is None and model.kv_share_interval == 1):
            compiled = getattr(self, '_compiled_core_step', None)
            if compiled is not None and h.shape[1] == 1:
                return compiled(state, h, cos, sin, cache, r), None
            return self._run_core_iteration_plain(state, h, cos, sin, cache, r), None
        cat = torch.cat((state, h), -1)
        state = model.adapter(cat)
        loop_idx = model.loop_adapters.clamp_loop(r) if model.loop_adapters is not None else None
        if loop_idx is not None:
            state = state + model.loop_adapters.adapter_loras[loop_idx](cat)
        interval = model.kv_share_interval
        share_owner = (r % interval) == 0
        new_kvs = [] if (interval > 1 and share_owner) else None
        for i, block in enumerate(model.core):
            lora = model.loop_adapters.block_loras[loop_idx][i] if loop_idx is not None else None
            if interval == 1:
                state = run_sandwich_block(block, state, cos, sin, lora=lora,
                                           cache=cache, cache_key=('core', r, i))
            elif share_owner:
                state, kv_i = run_sandwich_block(block, state, cos, sin, lora=lora,
                                                 cache=cache, cache_key=('core', r, i), return_kv=True)
                new_kvs.append(kv_i)
            else:
                state = run_sandwich_block(block, state, cos, sin, lora=lora,
                                           cache=cache, shared_kv=group_kvs[i])
        return state, (new_kvs if new_kvs is not None else group_kvs)

    @torch.no_grad()
    def cached_logits(self, ids, cache, states, depth):
        model = self.model
        start = cache.position
        cos, sin = model._rope(ids.shape[1], start, ids.device)
        h = model.embedding(ids) * model.embedding_multiplier
        for i, block in enumerate(model.prelude):
            h = block(h, cos, sin, cache=cache, cache_key=('prelude', 0, i))
        state = states[:, start:start + ids.shape[1]]
        group_kvs = None
        for r in range(depth):
            state, group_kvs = self._run_core_iteration(r, state, h, cos, sin, cache, group_kvs)
        x = model.final_norm(state)
        for i, block in enumerate(model.coda):
            x = block(x, cos, sin, cache=cache, cache_key=('coda', 0, i))
        x = model.final_norm(x)
        cache.position += ids.shape[1]
        return model.lm_head(x[:, -1]).float()

    @torch.no_grad()
    def cached_logits_adaptive(self, ids, cache, states, max_depth, *, min_depth=4,
                               early_exit_kl=1e-3, halt_threshold=None):
        """Adaptive early-exit via either O(1) learned HaltingGate or KL convergence."""
        model = self.model
        start = cache.position
        length = ids.shape[1]
        cos, sin = model._rope(length, start, ids.device)
        h = model.embedding(ids) * model.embedding_multiplier
        for i, block in enumerate(model.prelude):
            h = block(h, cos, sin, cache=cache, cache_key=('prelude', 0, i))
        state = states[:, start:start + length]
        use_gate = halt_threshold is not None and model.halting_gate is not None
        prev_log_probs = None
        exit_idx = max_depth - 1
        final_logits = None
        final_staged = None
        group_kvs = None
        for r in range(max_depth):
            state, group_kvs = self._run_core_iteration(r, state, h, cos, sin, cache, group_kvs)
            if r + 1 >= min_depth:
                if use_gate:
                    if r + 1 < max_depth:
                        gate_prob = float(
                            torch.sigmoid(model.halting_gate(model.final_norm(state[:, -1]))).min().item()
                        )
                        if gate_prob >= halt_threshold:
                            exit_idx = r
                            break
                else:
                    proxy = _StagedCacheProxy(cache)
                    x = model.final_norm(state)
                    for i, block in enumerate(model.coda):
                        x = block(x, cos, sin, cache=proxy, cache_key=('coda', 0, i))
                    x = model.final_norm(x)
                    logits = model.lm_head(x[:, -1]).float()
                    log_probs = F.log_softmax(logits, dim=-1)
                    final_logits = logits
                    final_staged = proxy.staged
                    if prev_log_probs is not None:
                        kl = float((prev_log_probs.exp() * (prev_log_probs - log_probs)).sum(dim=-1).max().item())
                        if kl <= early_exit_kl:
                            exit_idx = r
                            break
                    prev_log_probs = log_probs
        if use_gate:
            x = model.final_norm(state)
            for i, block in enumerate(model.coda):
                x = block(x, cos, sin, cache=cache, cache_key=('coda', 0, i))
            x = model.final_norm(x)
            final_logits = model.lm_head(x[:, -1]).float()
        else:
            for key, (k_new, v_new) in final_staged.items():
                cache.append(key, k_new, v_new)
        interval = model.kv_share_interval
        src_r = (exit_idx // interval) * interval
        for r_rem in range(exit_idx + 1, max_depth):
            if r_rem % interval != 0:
                continue
            for i in range(len(model.core)):
                k_src, v_src = (
                    cache.get_kv(('core', src_r, i), dtype=state.dtype)
                    if hasattr(cache, 'get_kv')
                    else cache.entries[('core', src_r, i)]
                )
                cache.append(('core', r_rem, i), k_src[..., -length:, :], v_src[..., -length:, :])
        cache.position += length
        return final_logits, exit_idx + 1

    def _validate_gen_args(self, depth, max_new_tokens, prefill_chunk, temperature, top_p,
                           early_exit_kl, halt_threshold, min_depth):
        if depth not in (4, 6, 8, 16, 24):
            raise ValueError('Use a trained depth (4, 6, 8, 16, or 24)')
        if max_new_tokens < 1 or prefill_chunk < 1:
            raise ValueError('Token budget and prefill chunk must be positive')
        if temperature < 0 or not 0 < top_p <= 1:
            raise ValueError('Temperature must be nonnegative and top_p in (0, 1]')
        if early_exit_kl is not None and early_exit_kl < 0:
            raise ValueError('early_exit_kl must be nonnegative')
        if halt_threshold is not None and not 0.0 < halt_threshold <= 1.0:
            raise ValueError('halt_threshold must lie in (0, 1]')
        if (early_exit_kl is not None or halt_threshold is not None) and not 1 <= min_depth <= depth:
            raise ValueError('min_depth must lie in [1, depth]')

    @torch.no_grad()
    def generate(self, messages=None, *, raw_prompt=None, depth=8, max_new_tokens=256,
                 temperature=0., top_p=.95, seed=42, prefill_chunk=1024,
                 early_exit_kl=None, halt_threshold=None, min_depth=4):
        self._validate_gen_args(depth, max_new_tokens, prefill_chunk, temperature, top_p,
                                early_exit_kl, halt_threshold, min_depth)
        ids = (self.tokenizer.encode(raw_prompt, add_special_tokens=False) if raw_prompt is not None
               else encode_chat(messages, self.tokenizer, generation=True)[0])
        if not ids or len(ids) + max_new_tokens > self.context:
            raise ValueError('Prompt plus generation exceeds context; no silent history truncation')
        cache = make_kv_cache(len(ids) + max_new_tokens, kv_cache_type=self.kv_cache_type)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        states = self._build_states(1, len(ids) + max_new_tokens, rng)
        sequence = torch.tensor([ids], device=self.device)
        logits = None
        for offset in range(0, len(ids), prefill_chunk):
            logits = self.cached_logits(sequence[:, offset:offset + prefill_chunk], cache, states, depth)
        generated = []
        depths_used = []
        adaptive = early_exit_kl is not None or halt_threshold is not None
        for _ in range(max_new_tokens):
            token = int(_sample_from_logits(logits, temperature=temperature, top_p=top_p, rng=rng)[0].item())
            if token in (0, 1, 2):
                break
            generated.append(token)
            if len(generated) == max_new_tokens:
                break
            if adaptive:
                logits, step_depth = self.cached_logits_adaptive(
                    torch.tensor([[token]], device=self.device), cache, states, depth,
                    min_depth=min_depth,
                    early_exit_kl=1e-3 if early_exit_kl is None else early_exit_kl,
                    halt_threshold=halt_threshold,
                )
                depths_used.append(step_depth)
            else:
                logits = self.cached_logits(torch.tensor([[token]], device=self.device), cache, states, depth)
                depths_used.append(depth)
        result = {
            'text': self.tokenizer.decode(generated, skip_special_tokens=True),
            'input_tokens': len(ids),
            'generated_tokens': len(generated),
            'depth': depth,
            'context': self.context,
            'seed': seed,
            'temperature': temperature,
            'kv_cache_bytes': cache.memory_bytes(),
        }
        if adaptive:
            result['depths_used'] = depths_used
        return result

    @torch.no_grad()
    def generate_batch(self, messages=None, *, raw_prompt=None, n=4, depth=8, max_new_tokens=256,
                       temperature=0.7, top_p=0.95, seed=42, prefill_chunk=1024,
                       halt_threshold=None, min_depth=4):
        """Generate `n` completions for one prompt in a single batched parallel pass."""
        if n < 1:
            raise ValueError('n must be positive')
        self._validate_gen_args(depth, max_new_tokens, prefill_chunk, temperature, top_p,
                                None, halt_threshold, min_depth)
        ids = (self.tokenizer.encode(raw_prompt, add_special_tokens=False) if raw_prompt is not None
               else encode_chat(messages, self.tokenizer, generation=True)[0])
        if not ids or len(ids) + max_new_tokens > self.context:
            raise ValueError('Prompt plus generation exceeds context; no silent history truncation')
        total_len = len(ids) + max_new_tokens
        cache = make_kv_cache(total_len, kv_cache_type=self.kv_cache_type)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        states = self._build_states(n, total_len, rng)
        sequence = torch.tensor([ids], device=self.device).expand(n, -1).contiguous()
        logits = None
        for offset in range(0, len(ids), prefill_chunk):
            logits = self.cached_logits(sequence[:, offset:offset + prefill_chunk], cache, states, depth)
        finished = [False] * n
        seqs = [[] for _ in range(n)]
        depths_used = []
        for _ in range(max_new_tokens):
            toks = _sample_from_logits(logits, temperature=temperature, top_p=top_p, rng=rng)
            next_in = []
            for b in range(n):
                t = int(toks[b].item())
                if not finished[b]:
                    if t in (0, 1, 2):
                        finished[b] = True
                    else:
                        seqs[b].append(t)
                next_in.append(0 if finished[b] else t)
            if all(finished) or max(len(s) for s in seqs) >= max_new_tokens:
                break
            inp = torch.tensor(next_in, device=self.device, dtype=torch.long).unsqueeze(1)
            if halt_threshold is not None and self.model.halting_gate is not None:
                logits, step_depth = self.cached_logits_adaptive(
                    inp, cache, states, depth, min_depth=min_depth, halt_threshold=halt_threshold
                )
                depths_used.append(step_depth)
            else:
                logits = self.cached_logits(inp, cache, states, depth)
                depths_used.append(depth)
        outputs = []
        for b in range(n):
            outputs.append({
                'text': self.tokenizer.decode(seqs[b], skip_special_tokens=True),
                'input_tokens': len(ids),
                'generated_tokens': len(seqs[b]),
                'depth': depth,
                'kv_cache_bytes': cache.memory_bytes(),
                **({'depths_used': depths_used} if halt_threshold is not None else {}),
            })
        return outputs

    @torch.no_grad()
    def best_of_n(self, messages=None, *, raw_prompt=None, n=4, verifier=None,
                  depth=8, max_new_tokens=256, temperature=0.7, top_p=0.95, seed=42,
                  halt_threshold=None, min_depth=4):
        """Parallel test-time scaling: verify or numeric majority-vote across `n` batched rollouts."""
        candidates = self.generate_batch(
            messages=messages, raw_prompt=raw_prompt, n=n, depth=depth,
            max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
            seed=seed, halt_threshold=halt_threshold, min_depth=min_depth,
        )
        if verifier is not None:
            scored = [(float(verifier(c['text'])), i, c) for i, c in enumerate(candidates)]
            scored.sort(key=lambda item: (-item[0], item[1]))
            best_score, _, best = scored[0]
            return {**best, 'best_score': best_score, 'candidates': candidates}
        from .evaluate import numeric
        answers = [numeric(c['text']) for c in candidates]
        valid = [a for a in answers if a is not None]
        if valid:
            winner_ans, votes = Counter(valid).most_common(1)[0]
            best = next(c for c, a in zip(candidates, answers) if a == winner_ans)
            return {**best, 'majority_answer': winner_ans, 'votes': votes, 'candidates': candidates}
        return {**candidates[0], 'majority_answer': None, 'votes': 0, 'candidates': candidates}
