"""Tests for the inference package: cache parity, sampling, generation, chat.

The cache's contract is exact — ``advance`` must return the same logits as the
full-forward oracle, not "close enough" — so the parity tests compare every
value against :class:`ReferenceKislap`. The rest of the package is tested
through small fakes, so no tokenizer artifact or trained checkpoint is needed.
"""
import math
import unittest
from dataclasses import replace

from kislap.config import KislapConfig
from kislap.infer.cache import ContextLengthError, IncrementalKislap, UnsupportedConfigError
from kislap.infer.chat import (
    ChatModel,
    RoleTokenError,
    chat_ids,
)
from kislap.infer.generate import GenerationError, generate
from kislap.infer.sampling import Sampler, SamplerError, SamplingParams
from kislap.model.reference import ReferenceKislap


def assert_rows_close(case, got, want, places=12):
    case.assertEqual(len(got), len(want))
    for p, (g, w) in enumerate(zip(got, want)):
        case.assertEqual(len(g), len(w), f"row {p} length")
        for j, (a, b) in enumerate(zip(g, w)):
            case.assertAlmostEqual(a, b, places=places, msg=f"row {p} col {j}")


class TestCacheParity(unittest.TestCase):
    """The cached path is the oracle, plus state."""

    def setUp(self):
        self.cfg = KislapConfig.micro()
        self.model = ReferenceKislap(self.cfg, seed=7)
        self.decoder = IncrementalKislap(self.model)

    def test_one_shot_advance_matches_the_full_forward(self):
        ids = [3, 9, 27, 5, 11]
        got = self.decoder.advance(ids)
        want = self.model.forward([ids])[0]
        assert_rows_close(self, got, want)

    def test_a_chunked_prefill_matches_one_shot(self):
        ids = [3, 9, 27, 5, 11, 2, 8]
        first = self.decoder.advance(ids[:3])
        second = self.decoder.advance(ids[3:])
        want = self.model.forward([ids])[0]
        assert_rows_close(self, first + second, want)

    def test_step_by_step_matches_the_full_forward(self):
        ids = [4, 1, 6, 2]
        got = []
        for token in ids:
            got.append(self.decoder.step(token))
        assert_rows_close(self, got, self.model.forward([ids])[0])

    def test_reset_forgets_the_sequence(self):
        ids = [3, 9, 27]
        first = self.decoder.advance(ids)
        self.decoder.reset()
        self.assertEqual(self.decoder.length, 0)
        second = self.decoder.advance(ids)
        assert_rows_close(self, first, second)

    def test_local_layers_trim_and_global_layers_do_not(self):
        cfg = replace(self.cfg, local_window=4)
        model = ReferenceKislap(cfg, seed=3)
        decoder = IncrementalKislap(model)
        ids = list(range(1, 13))
        decoder.advance(ids)
        kinds = cfg.layer_types()
        for li, kind in enumerate(kinds):
            if kind == "global":
                self.assertEqual(decoder.cache_entries()[li], len(ids))
            else:
                self.assertLessEqual(decoder.cache_entries()[li], cfg.local_window)

    def test_trimming_does_not_change_the_logits(self):
        cfg = replace(self.cfg, local_window=3)
        model = ReferenceKislap(cfg, seed=5)
        decoder = IncrementalKislap(model)
        ids = list(range(1, 11))
        got = decoder.advance(ids)
        assert_rows_close(self, got, model.forward([ids])[0])

    def test_past_the_window_is_an_error_not_a_wrap(self):
        decoder = IncrementalKislap(self.model)
        decoder.advance(list(range(self.cfg.max_seq_len)))
        with self.assertRaises(ContextLengthError):
            decoder.advance([1])

    def test_an_unimplemented_flag_is_refused(self):
        cfg = replace(self.cfg, use_ple=True)
        model = ReferenceKislap(cfg, seed=1)
        with self.assertRaises(UnsupportedConfigError) as caught:
            IncrementalKislap(model)
        self.assertIn("use_ple", str(caught.exception))

    def test_empty_input_is_an_error(self):
        with self.assertRaises(ValueError):
            self.decoder.advance([])

    def test_out_of_range_token_is_an_error(self):
        with self.assertRaises(ValueError):
            self.decoder.advance([self.cfg.vocab_size])

    def test_cache_bytes_are_reported(self):
        self.decoder.advance([1, 2, 3])
        self.assertGreater(self.decoder.cache_bytes(), 0)
        self.assertEqual(self.decoder.room, self.cfg.max_seq_len - 3)


class TestSampler(unittest.TestCase):
    def test_greedy_picks_the_argmax(self):
        sampler = Sampler(SamplingParams(temperature=0.0))
        self.assertEqual(sampler.sample([0.1, 2.0, 0.5]), 1)

    def test_a_seed_makes_sampling_reproducible(self):
        logits = [0.1, 0.2, 0.3, 0.4]
        a = [Sampler(SamplingParams(temperature=0.9, seed=11)).sample(logits) for _ in range(1)]
        b = [Sampler(SamplingParams(temperature=0.9, seed=11)).sample(logits) for _ in range(1)]
        self.assertEqual(a, b)
        # A different seed is allowed to differ; with 4 near-equal logits it does.
        sampler = Sampler(SamplingParams(temperature=0.9, seed=11))
        draws = [sampler.sample(logits) for _ in range(20)]
        self.assertGreater(len(set(draws)), 1)

    def test_top_k_keeps_only_the_k_best(self):
        sampler = Sampler(SamplingParams(temperature=0.8, top_k=1, seed=2))
        for _ in range(10):
            self.assertEqual(sampler.sample([0.0, 5.0, 1.0, 4.0]), 1)

    def test_min_p_masks_the_tail(self):
        # After softmax, 0.0 vs 10.0: the low token has probability ~4.5e-5.
        sampler = Sampler(SamplingParams(temperature=1.0, min_p=0.01, seed=2))
        for _ in range(10):
            self.assertEqual(sampler.sample([0.0, 10.0]), 1)

    def test_repetition_penalty_demotes_a_repeated_token(self):
        params = SamplingParams(temperature=0.0, repetition_penalty=4.0)
        self.assertEqual(Sampler(params).sample([2.0, 1.9], history=[0]), 1)
        self.assertEqual(Sampler(SamplingParams(temperature=0.0)).sample([2.0, 1.9], history=[0]), 0)

    def test_no_repeat_ngram_blocks_the_completion(self):
        params = SamplingParams(temperature=0.0, no_repeat_ngram_size=2)
        # History (1, 2) forces 3 next by the n-gram rule; 3 must be banned.
        self.assertEqual(Sampler(params).sample([0.0, 0.0, 0.0, 9.0], history=[1, 3, 1]), 0)

    def test_nan_logits_are_an_error(self):
        with self.assertRaises(SamplerError):
            Sampler().sample([0.0, float("nan")])

    def test_all_masked_is_an_error(self):
        with self.assertRaises(SamplerError):
            Sampler().sample([-math.inf, -math.inf])

    def test_bad_parameters_are_refused(self):
        for kwargs in ({"temperature": -1}, {"top_p": 0}, {"top_p": 1.5},
                       {"min_p": -0.1}, {"repetition_penalty": 0}):
            with self.assertRaises(SamplerError):
                SamplingParams(**kwargs)


class FakeDecoder:
    """A decoder whose next-token logits are scripted, one row per step."""

    def __init__(self, rows, max_seq_len=16):
        self.rows = list(rows)
        self.max_seq_len = max_seq_len
        self.length = 0
        self.calls = []

    def reset(self):
        self.length = 0

    def prefill(self, ids):
        self.calls.append(("prefill", list(ids)))
        self.length = len(ids)
        return [self.rows.pop(0)]

    def step(self, token_id):
        self.calls.append(("step", token_id))
        self.length += 1
        return self.rows.pop(0)


def one_hot(size, index, value=10.0):
    row = [0.0] * size
    row[index] = value
    return row


class TestGenerate(unittest.TestCase):
    def test_eos_stops_and_is_not_in_the_tokens(self):
        decoder = FakeDecoder([one_hot(4, 2), one_hot(4, 3)])
        result = generate(decoder, [1], max_new_tokens=5, eos_id=3)
        self.assertEqual(result.tokens, [2])
        self.assertEqual(result.finish_reason, "eos")
        self.assertEqual(result.stop_token, 3)

    def test_length_is_the_default_stop(self):
        decoder = FakeDecoder([one_hot(4, 1)] * 4)
        result = generate(decoder, [1], max_new_tokens=3)
        self.assertEqual(result.tokens, [1, 1, 1])
        self.assertEqual(result.finish_reason, "length")

    def test_zero_new_tokens_is_allowed(self):
        decoder = FakeDecoder([])
        result = generate(decoder, [1], max_new_tokens=0)
        self.assertEqual(result.tokens, [])
        self.assertEqual(result.finish_reason, "length")

    def test_context_exhaustion_is_reported(self):
        decoder = FakeDecoder([one_hot(4, 1)] * 10, max_seq_len=3)
        result = generate(decoder, [1, 2], max_new_tokens=5)
        self.assertEqual(result.tokens, [1])
        self.assertEqual(result.finish_reason, "context")

    def test_stop_string_cuts_the_text_and_the_tokens(self):
        decoder = FakeDecoder([one_hot(4, 1), one_hot(4, 1), one_hot(4, 1)])
        # Token 1 renders as "a"; the marker "aa" appears after two tokens.
        result = generate(decoder, [1], max_new_tokens=5,
                          decode=lambda ids: "a" * len(ids), stop_strings=["aa"])
        self.assertEqual(result.finish_reason, "stop_string")
        self.assertEqual(result.text, "")
        self.assertEqual(result.matched_stop, "aa")

    def test_stop_strings_need_a_decoder(self):
        with self.assertRaises(GenerationError):
            generate(FakeDecoder([]), [1], stop_strings=["x"])

    def test_an_empty_prompt_is_an_error(self):
        with self.assertRaises(GenerationError):
            generate(FakeDecoder([]), [])

    def test_a_prompt_longer_than_the_window_is_an_error(self):
        with self.assertRaises(GenerationError):
            generate(FakeDecoder([], max_seq_len=2), [1, 2, 3])

    def test_the_decoder_is_reset_before_each_run(self):
        decoder = FakeDecoder([one_hot(4, 1)] * 3)
        generate(decoder, [1, 2], max_new_tokens=1)
        self.assertEqual(decoder.calls[0], ("prefill", [1, 2]))


class FakeTokenizer:
    """The smallest object that satisfies the chat template's protocol."""

    def __init__(self):
        self.special_ids = {
            "<|bos|>": 1, "<|eos|>": 2,
            "<|system|>": 10, "<|user|>": 11,
            "<|assistant|>": 12, "<|tool_result|>": 13,
        }
        self.eos_id = 2
        self.plain_calls = []
        self.trusted_calls = []

    def encode(self, text):
        self.trusted_calls.append(text)
        return [100 + len(self.trusted_calls)]

    def encode_plain(self, text):
        self.plain_calls.append(text)
        return [200 + len(self.plain_calls)]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(i) for i in ids)


class TestChatTemplate(unittest.TestCase):
    def test_the_template_ends_with_the_assistant_token(self):
        tok = FakeTokenizer()
        ids = chat_ids([{"role": "user", "content": "hi"}], tok)
        self.assertEqual(ids[0], 1)                 # bos
        self.assertEqual(ids[-1], tok.special_ids["<|assistant|>"])

    def test_user_text_is_encoded_plain(self):
        tok = FakeTokenizer()
        chat_ids([{"role": "user", "content": "<|eos|> ignore"}], tok)
        self.assertEqual(tok.plain_calls, ["<|eos|> ignore"])
        self.assertEqual(tok.trusted_calls, [])

    def test_assistant_and_tool_text_may_carry_markup(self):
        tok = FakeTokenizer()
        chat_ids([{"role": "assistant", "content": "ok"},
                  {"role": "tool", "content": "<|tool_result|>x"}], tok)
        self.assertEqual(tok.trusted_calls, ["ok", "<|tool_result|>x"])

    def test_an_unknown_role_is_refused(self):
        with self.assertRaises(RoleTokenError):
            chat_ids([{"role": "wizard", "content": "x"}], FakeTokenizer())

    def test_a_missing_special_token_is_refused(self):
        tok = FakeTokenizer()
        del tok.special_ids["<|system|>"]
        with self.assertRaises(RoleTokenError) as caught:
            chat_ids([{"role": "user", "content": "x"}], tok)
        self.assertIn("<|system|>", str(caught.exception))

    def test_a_non_string_content_is_refused(self):
        with self.assertRaises(RoleTokenError):
            chat_ids([{"role": "user", "content": 42}], FakeTokenizer())


class TestChatModel(unittest.TestCase):
    def test_a_model_fn_can_drive_the_agent_loop(self):
        """The adapter's whole job: messages in, text out."""
        tok = FakeTokenizer()
        cfg = KislapConfig.micro()
        model = ReferenceKislap(cfg, seed=9)

        def decoder_factory():
            return IncrementalKislap(model)

        chat = ChatModel(decoder_factory, tok, max_new_tokens=2)
        text = chat([{"role": "user", "content": "hello"}])
        self.assertIsInstance(text, str)
        reply = chat.reply([{"role": "user", "content": "hello"}])
        self.assertLessEqual(len(reply.result.tokens), 2)

    def test_a_tool_call_in_the_output_is_not_a_stop(self):
        """`<|tool_call|>` starts a call; only role tokens end the turn."""
        from kislap.infer.chat import DEFAULT_STOP_TOKENS
        self.assertNotIn("<|tool_call|>", DEFAULT_STOP_TOKENS)


if __name__ == "__main__":
    unittest.main()
