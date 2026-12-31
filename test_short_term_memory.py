"""Offline unit and integration tests for Milestone 5.3: Short-Term Window & Chatbot."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import chatbot
from llm.base import BaseLLMProvider, LLMResponse
from memory import (
    SessionWorkingState,
    ShortTermMemory,
    bound_persisted_history,
    build_bounded_messages,
)


class _FakeProvider(BaseLLMProvider):
    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__(model="fake-model")
        self.name = "fake"
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, prompt: str, **kwargs) -> LLMResponse:
        self.calls.append({"prompt": prompt, "kwargs": dict(kwargs)})
        if not self._responses:
            raise AssertionError("Unexpected extra LLM call.")
        return self._responses.pop(0)


class TestShortTermMemory(unittest.TestCase):
    def test_sliding_window_enforces_max_turns_and_preserves_recent(self) -> None:
        history = []
        for i in range(1, 7):
            history.append({"role": "user", "parts": [{"text": f"Q{i}"}]})
            history.append({"role": "model", "parts": [{"text": f"A{i}"}]})

        stm = ShortTermMemory(max_turns=2, max_chars=5_000)
        pending = {"role": "user", "parts": [{"text": "Q7"}]}
        msgs = stm.build_context_messages(history, pending_user_message=pending)

        # max_turns=2 -> at most 4 messages: A5, Q6, A6, Q7
        self.assertEqual(
            [m["content"] for m in msgs],
            ["A5", "Q6", "A6", "Q7"],
        )

    def test_sliding_window_enforces_max_chars(self) -> None:
        history = [
            {"role": "user", "parts": [{"text": "A" * 40}]},
            {"role": "model", "parts": [{"text": "B" * 40}]},
            {"role": "user", "parts": [{"text": "C" * 30}]},
        ]
        msgs = build_bounded_messages(history, max_turns=10, max_chars=75)
        self.assertEqual([m["content"] for m in msgs], ["B" * 40, "C" * 30])
        self.assertLessEqual(sum(len(m["content"]) for m in msgs), 75)

        # Even if latest message alone exceeds max_chars, it is safely clipped.
        oversized = [{"role": "user", "parts": [{"text": "Z" * 120}]}]
        clipped = build_bounded_messages(oversized, max_turns=5, max_chars=50)
        self.assertEqual(len(clipped), 1)
        self.assertEqual(len(clipped[0]["content"]), 50)

    def test_handles_malformed_history_entries_safely(self) -> None:
        malformed = [
            "not-a-dict",
            123,
            None,
            {"role": None, "parts": "bad"},
            {"role": "user", "parts": [{"text": 999}]},
            {"role": "model", "parts": [{"text": "Valid reply"}]},
        ]
        msgs = build_bounded_messages(malformed, max_turns=5, max_chars=1_000)
        self.assertEqual(
            msgs,
            [
                {"role": "user", "content": ""},
                {"role": "user", "content": ""},
                {"role": "model", "content": "Valid reply"},
            ],
        )

    def test_persisted_history_is_bounded_and_secret_redacted(self) -> None:
        raw = [
            {"role": "user", "parts": [{"text": f"Turn {i} gsk_secret_1234567890"}
            ]}
            for i in range(1, 10)
        ]
        bounded = bound_persisted_history(raw, max_messages=4)
        self.assertEqual(len(bounded), 4)
        self.assertEqual(bounded[0]["parts"][0]["text"], "Turn 6 [REDACTED_KEY]")
        self.assertEqual(bounded[-1]["parts"][0]["text"], "Turn 9 [REDACTED_KEY]")

    def test_session_working_state_is_in_memory_and_redacted(self) -> None:
        state = SessionWorkingState()
        state.add_note("Using Bearer secret_token_123456")
        self.assertEqual(len(state.notes), 1)
        self.assertNotIn("secret_token_123456", state.notes[0])
        state.clear()
        self.assertEqual(state.notes, [])
        self.assertIsNone(state.active_goal)


class TestChatbotShortTermIntegration(unittest.TestCase):
    def test_save_history_redacts_secrets_and_preserves_format(self) -> None:
        sample = [
            {"role": "user", "parts": [{"text": "My key is gsk_1234567890abcdef"}]},
            {"role": "model", "parts": [{"text": "I will not store secrets."}]},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "history.json")
            chatbot.save_history(sample, path)
            loaded = chatbot.load_history(path)
            self.assertNotIn("gsk_1234567890abcdef", json.dumps(loaded))
            self.assertIn("[REDACTED_KEY]", loaded[0]["parts"][0]["text"])
            self.assertEqual(loaded[1], {"role": "model", "parts": [{"text": "I will not store secrets."}]})

    def test_chatbot_main_sends_bounded_context_and_persists_bounded_redacted_history(self) -> None:
        old_history = []
        for i in range(1, 6):
            old_history.append({"role": "user", "parts": [{"text": f"OldQ{i}"}]})
            old_history.append({"role": "model", "parts": [{"text": f"OldA{i}"}]})

        provider = _FakeProvider(
            [LLMResponse(text="Reply with Bearer token_abcdef123456", provider="fake", model="fake-model")]
        )
        saved_snapshots: list[list[dict]] = []
        buf = io.StringIO()
        with (
            patch("chatbot.get_llm_provider", return_value=provider),
            patch("chatbot.load_history", return_value=list(old_history)),
            patch("chatbot.save_history", side_effect=lambda h: saved_snapshots.append(list(h))),
            patch("builtins.input", side_effect=["NewQ gsk_secret_1234567890", "exit"]),
            redirect_stdout(buf),
        ):
            chatbot.main(max_turns=2, max_chars=5_000, max_persisted_messages=4)

        # LLM received only bounded window (4 messages: OldA4, OldQ5, OldA5, NewQ [redacted])
        sent_messages = provider.calls[0]["kwargs"]["messages"]
        self.assertEqual(len(sent_messages), 4)
        self.assertNotIn("OldQ1", json.dumps(sent_messages))
        self.assertNotIn("gsk_secret_1234567890", json.dumps(sent_messages))

        # Persisted snapshot is bounded to 4 messages and secret-redacted
        self.assertEqual(len(saved_snapshots), 1)
        self.assertEqual(len(saved_snapshots[0]), 4)
        dumped = json.dumps(saved_snapshots[0])
        self.assertNotIn("gsk_secret_1234567890", dumped)
        self.assertNotIn("token_abcdef123456", dumped)


if __name__ == "__main__":
    unittest.main()
