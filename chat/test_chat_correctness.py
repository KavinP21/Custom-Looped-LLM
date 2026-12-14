"""Numerical regressions for the production chat implementation (no weights needed)."""
import unittest

import torch

from chat_engine import sample_next_token, Attention, ChatSession, SuperchargedRecurrentModel, precompute_dynamic_ntk_freqs


class SamplingTests(unittest.TestCase):
    def test_penalty_and_ngram_controls(self):
        logits = torch.tensor([[-2., 4., 3., 1.]])
        self.assertEqual(sample_next_token(logits, [1, 1], temperature=0,
                                          repetition_penalty=2, no_repeat_ngram_size=0), 2)
        self.assertEqual(sample_next_token(logits, [1], temperature=0,
                                          repetition_penalty=1, no_repeat_ngram_size=1), 2)
        self.assertEqual(sample_next_token(logits, [1, 2, 3, 1, 2, 3], temperature=0,
                                          repetition_penalty=1, no_repeat_ngram_size=0), 1)
        torch.testing.assert_close(logits, torch.tensor([[-2., 4., 3., 1.]]))


class CachedAttentionTests(unittest.TestCase):
    def test_cached_chunks_match_full_sequence(self):
        torch.manual_seed(123)
        attention = Attention(d_model=32, n_heads=4, n_kv_heads=2).eval()
        x = torch.randn(1, 13, 32)
        cos, sin = precompute_dynamic_ntk_freqs(dim=8, max_position=13)
        with torch.no_grad():
            expected, _ = attention(x, cos, sin)
            for chunks in ([6, 7], [8, 2, 3], [1] * 13):
                with self.subTest(chunks=chunks):
                    cache, offset, outputs = None, 0, []
                    for size in chunks:
                        out, cache = attention(
                            x[:, offset:offset + size], cos[offset:offset + size],
                            sin[offset:offset + size], kv_cache=cache,
                        )
                        outputs.append(out)
                        offset += size
                    torch.testing.assert_close(torch.cat(outputs, dim=1), expected,
                                               atol=1e-6, rtol=1e-5)


def tiny_model(max_context=256):
    torch.manual_seed(17)
    return SuperchargedRecurrentModel(d_model=32, vocab_size=64, n_heads=4,
                                     n_kv_heads=2, d_ff=48, prelude_layers=1,
                                     core_layers=2, coda_layers=1,
                                     max_context=max_context).eval()


class RecurrentCacheTests(unittest.TestCase):
    def test_full_recurrent_logits_match_any_chunking(self):
        model = tiny_model()
        ids = torch.randint(3, 64, (1, 13))
        for seed in (0, 42):
            for depth in (2, 5):
                expected, _ = model.forward_step(ids, 0, num_steps=depth, state_seed=seed)
                for chunks in ([6, 7], [8, 2, 3], [1] * 13):
                    with self.subTest(seed=seed, depth=depth, chunks=chunks):
                        outputs, offset, cache = [], 0, None
                        for size in chunks:
                            out, cache = model.forward_step(ids[:, offset:offset + size],
                                offset, cache, num_steps=depth, state_seed=seed)
                            offset += size
                            outputs.append(out)
                        torch.testing.assert_close(torch.cat(outputs, dim=1), expected,
                                                   atol=5e-5, rtol=5e-5)

    def test_future_tokens_cannot_change_past_logits(self):
        model = tiny_model()
        ids = torch.randint(3, 64, (1, 12))
        original, _ = model.forward_step(ids, 0, num_steps=3)
        ids[:, 7:] = (ids[:, 7:] + 3) % 64
        modified, _ = model.forward_step(ids, 0, num_steps=3)
        torch.testing.assert_close(original[:, :7], modified[:, :7], atol=1e-6, rtol=1e-5)

    def test_rejects_stale_cache_and_overflow(self):
        model = tiny_model(max_context=16)
        ids = torch.tensor([[3, 4, 5]])
        _, cache = model.forward_step(ids, 0, num_steps=2)
        for offset, depth in ((2, 2), (3, 3)):
            with self.assertRaises(ValueError):
                model.forward_step(ids, offset, cache, num_steps=depth)
        with self.assertRaises(ValueError):
            model.forward_step(torch.ones(1, 17, dtype=torch.long), 0)

    def test_weight_tying_and_rope_precision_survive_cast(self):
        model = tiny_model()
        cos = model.cos.clone()
        model.to(dtype=torch.bfloat16)
        self.assertIs(model.lm_head.weight, model.embedding.weight)
        self.assertEqual(model.cos.dtype, torch.float32)
        torch.testing.assert_close(model.cos, cos, atol=0, rtol=0)


class ToyTokenizer:
    def encode(self, text, add_special_tokens=False):
        if text == '<|im_end|>\n':
            return [2, 3]
        return [4 + ord(c) % 60 for c in text]

    def decode(self, ids, **kwargs):
        return ''.join(chr(65 + i % 26) for i in ids)


class SessionTests(unittest.TestCase):
    def test_turns_depth_rebuild_and_terminator_match_full_history(self):
        model = tiny_model()
        session = ChatSession(model, ToyTokenizer(), device='cpu')
        for depth in (4, 5):
            events = list(session.stream_chat('hello', depth_mode=str(depth), max_new_tokens=2,
                                              temperature=0, repetition_penalty=1))
            self.assertEqual(events[-1]['type'], 'stats')
            self.assertEqual(session.seq_len, len(session.conversation_tokens))
            ids = torch.tensor([session.conversation_tokens])
            _, expected = model.forward_step(ids, 0, num_steps=depth)
            for group in ('prelude', 'coda'):
                for actual_pair, expected_pair in zip(session.cache[group], expected[group]):
                    for actual, reference in zip(actual_pair, expected_pair):
                        torch.testing.assert_close(actual, reference, atol=5e-5, rtol=5e-5)
        session.reset()
        self.assertIsNone(session.cache)
        self.assertEqual(session.conversation_tokens, [])

    def test_oversized_turn_is_rejected_without_mutating_session(self):
        session = ChatSession(tiny_model(max_context=32), ToyTokenizer(), device='cpu')
        events = list(session.stream_chat('too long', max_new_tokens=5))
        self.assertEqual(events[0]['type'], 'error')
        self.assertEqual(session.seq_len, 0)
        self.assertIsNone(session.cache)

    def test_generation_budget_reserves_end_of_turn(self):
        session = ChatSession(tiny_model(max_context=68), ToyTokenizer(), device='cpu')
        events = list(session.stream_chat('hi', depth_mode='4', max_new_tokens=100,
                                          temperature=0, repetition_penalty=1))
        self.assertEqual(events[-1]['type'], 'stats')
        self.assertLessEqual(session.seq_len, 68)
        self.assertEqual(session.conversation_tokens[-2:], [2, 3])

    def test_static_kv_buffer_reuse_and_int8_memory_savings(self):
        model = tiny_model(max_context=64)
        ids = torch.randint(3, 64, (1, 10))
        out_fp, cache_fp = model.forward_step(ids[:, :6], 0, num_steps=4, kv_cache_type='bf16')
        ptr_before = cache_fp._buffers[('core', 0, 0)][0].data_ptr()
        for t in range(6, 10):
            out_fp, cache_fp = model.forward_step(ids[:, t:t + 1], t, cache_fp, num_steps=4, kv_cache_type='bf16')
        self.assertEqual(cache_fp._buffers[('core', 0, 0)][0].data_ptr(), ptr_before)

        out_q, cache_q = model.forward_step(ids[:, :6], 0, num_steps=4, kv_cache_type='int8')
        for t in range(6, 10):
            out_q, cache_q = model.forward_step(ids[:, t:t + 1], t, cache_q, num_steps=4, kv_cache_type='int8')
        self.assertLess(cache_q.allocated_bytes(), cache_fp.allocated_bytes() * 0.4)
        self.assertLess(float((out_fp - out_q).abs().max().item()), 0.05)

    def test_base_qa_stop_string_rolls_back_kv_cache_cleanly(self):
        from unittest.mock import patch
        model = tiny_model(max_context=1024)

        class StopTok:
            def __init__(self):
                self._id_to_str = {10: 'O', 11: 'K', 48: '\n', 49: 'User', 50: ':', 51: '\n\n'}

            def encode(self, text, add_special_tokens=False):
                if text == '\n\n':
                    return [51]
                return [4 + (ord(c) % 40) for c in text]

            def decode(self, ids, **kwargs):
                return ''.join(self._id_to_str.get(i, chr(65 + (i % 26))) for i in ids)

        session = ChatSession(model, StopTok(), device='cpu', is_base_model=True, kv_cache_type='bf16')
        scripted_turn1 = iter([10, 11, 48, 49, 50])
        with patch('chat_engine.sample_next_token', side_effect=lambda *a, **kw: next(scripted_turn1)):
            events1 = list(session.stream_chat('What is 2+2?', depth_mode='4', max_new_tokens=10,
                                               temperature=0, repetition_penalty=1, prompt_mode='base_qa'))
        self.assertEqual(events1[-1]['type'], 'stats')
        self.assertEqual(events1[-1]['stats']['full_response'], 'OK')
        self.assertEqual(session.seq_len, len(session.conversation_tokens))
        self.assertEqual(session.cache.position, session.seq_len)
        # Stop-string tokens (48, 49, 50) must be rolled back before closing \n\n (51)
        self.assertEqual(session.conversation_tokens[-3:], [10, 11, 51])

        # Turn 2 must continue cleanly on the rolled-back KV cache
        scripted_turn2 = iter([10, 11, 48, 49, 50])
        with patch('chat_engine.sample_next_token', side_effect=lambda *a, **kw: next(scripted_turn2)):
            events2 = list(session.stream_chat('And 3+3?', depth_mode='4', max_new_tokens=10,
                                               temperature=0, repetition_penalty=1, prompt_mode='base_qa'))
        self.assertEqual(events2[-1]['type'], 'stats')
        self.assertEqual(events2[-1]['stats']['full_response'], 'OK')
        self.assertEqual(session.seq_len, len(session.conversation_tokens))
        self.assertEqual(session.cache.position, session.seq_len)
        self.assertEqual(session.conversation_tokens[-3:], [10, 11, 51])


if __name__ == '__main__':
    unittest.main()
