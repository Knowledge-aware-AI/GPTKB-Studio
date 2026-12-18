"""Tests of the recognition of requests that do not fit a model's context window."""

from __future__ import annotations

import io
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

from app import server
from app.disambig.runner import ELICITATION_MAX_TOKENS, DisambigConfig, LLMClient, StopRequested
from app.llm_errors import (
    ContextWindowExceeded,
    EndpointUnusable,
    context_window_error,
    cut_off_error,
    endpoint_unusable_error,
)


class BadRequest(Exception):
    status_code = 400


class ContextWindowTest(unittest.TestCase):
    def test_prompt_too_long_is_recognized(self):
        for message in (
            "This model's maximum context length is 32768 tokens. However, you requested 40000 tokens",
            "Error code: 400 - {'error': {'code': 'context_length_exceeded'}}",
            "litellm.ContextWindowExceededError: prompt is too long",
        ):
            error = context_window_error(BadRequest(message), "m")
            self.assertIsInstance(error, ContextWindowExceeded, message)
            self.assertIn("context window of m", str(error))

    def test_other_failures_are_not(self):
        self.assertIsNone(context_window_error(BadRequest("invalid model name"), "m"))
        server_error = BadRequest("maximum context length")
        server_error.status_code = 500
        self.assertIsNone(context_window_error(server_error, "m"))

    def test_cut_off_answer(self):
        def response(reason):
            return SimpleNamespace(
                choices=[SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content='[{"s": "a"'))],
                usage=SimpleNamespace(prompt_tokens=900, completion_tokens=31100),
            )
        self.assertIsNone(cut_off_error(response("stop"), "m"))
        error = cut_off_error(response("length"), "m")
        self.assertIn("900 prompt tokens + 31100 answer tokens", str(error))
        self.assertEqual(error.text, '[{"s": "a"')


class ZipTest(unittest.TestCase):
    def test_report_link_at_the_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "html").mkdir()
            (run / "html" / "index.html").write_text("report")
            names = zipfile.ZipFile(io.BytesIO(server._zip_directory(run))).namelist()
            self.assertIn("REPORT.html", names)
            self.assertIn("html/index.html", names)

    def test_no_link_without_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "runConfig.json").write_text("{}")
            names = zipfile.ZipFile(io.BytesIO(server._zip_directory(Path(tmp)))).namelist()
            self.assertEqual(names, ["runConfig.json"])


if __name__ == "__main__":
    unittest.main()


def status_error(status, message):
    error = Exception(message)
    error.status_code = status
    return error


class UnusableKeyTest(unittest.TestCase):
    def test_no_credits_and_rejected_keys_are_recognized(self):
        for status, message, reason in (
            (402, "Error code: 402 - {'error': {'message': 'Insufficient credits. Add more using https://openrouter.ai/settings/credits'}}", "no_credits"),
            (403, "Error code: 403 - {'error': {'message': 'Key limit exceeded (total limit)'}}", "no_credits"),
            (429, "Error code: 429 - {'error': {'code': 'insufficient_quota', 'message': 'You exceeded your current quota'}}", "no_credits"),
            (401, "Error code: 401 - {'error': {'message': 'Incorrect API key provided'}}", "key_rejected"),
        ):
            error = endpoint_unusable_error(status_error(status, message), "OpenRouter")
            self.assertIsInstance(error, EndpointUnusable, message)
            self.assertEqual(error.reason, reason)
            self.assertIn("resume", str(error))

    def test_other_failures_are_not(self):
        for status, message in (
            (429, "Rate limit exceeded: 20 requests per minute"),
            (403, "Input flagged by moderation"),
            (500, "Internal server error"),
            (None, "Connection reset by peer"),
        ):
            self.assertIsNone(endpoint_unusable_error(status_error(status, message), "OpenRouter"), message)

    def test_chat_stops_the_run_at_the_first_refusal(self):
        config = DisambigConfig(llm_url="https://openrouter.ai/api/v1", api_key="sk-or-x", model="m/1",
                                topic="t", seed_entity="s")
        stop = threading.Event()
        llm = LLMClient(config, stop, lambda message, level="info": None)
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            raise status_error(402, "Error code: 402 - Insufficient credits")

        for endpoint in llm.endpoints.values():
            endpoint.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=create))))
        with self.assertRaises(StopRequested):
            llm.chat("elicitation", "", "facts about s")
        self.assertEqual(len(calls), 1)  # no retries
        self.assertEqual(llm.unusable.reason, "no_credits")
        self.assertTrue(stop.is_set())
        with self.assertRaises(StopRequested):
            llm.chat("ner", "system", "user")
        self.assertEqual(len(calls), 1)  # nothing more is sent


class RequestShapeTest(unittest.TestCase):
    def client(self, url, answers):
        """An LLMClient whose endpoint answers with `answers` in turn (exceptions are raised)."""
        config = DisambigConfig(llm_url=url, api_key="k", model="m", topic="t", seed_entity="s")
        llm = LLMClient(config, threading.Event(), lambda message, level="info": None)
        llm.capabilities = {role: None for role in llm.capabilities}
        sent = []

        def create(**kwargs):
            sent.append(kwargs)
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        class Raw:
            def __init__(self, response): self.response, self.headers = response, {}
            def parse(self): return self.response

        for endpoint in llm.endpoints.values():
            endpoint.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=lambda **kw: Raw(create(**kw))))))
        return llm, sent

    @staticmethod
    def answer(text="[]"):
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=text))],
                               usage=None)

    def test_elicitation_answers_are_capped(self):
        llm, sent = self.client("https://openrouter.ai/api/v1", [self.answer(), self.answer()])
        llm.chat("elicitation", "", "facts")
        llm.chat("ner", "system", "user")
        self.assertEqual(sent[0]["max_tokens"], ELICITATION_MAX_TOKENS)
        self.assertNotIn("max_tokens", sent[1])  # NER/NED answers are short anyway

    def test_openai_takes_max_completion_tokens(self):
        llm, sent = self.client("https://api.openai.com/v1", [self.answer()])
        llm.chat("elicitation", "", "facts")
        self.assertEqual(sent[0]["max_completion_tokens"], ELICITATION_MAX_TOKENS)
        self.assertNotIn("max_tokens", sent[0])

    def test_answer_cut_off_by_the_cap_says_so(self):
        cut = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content='[{"s": "a'))],
                              usage=SimpleNamespace(prompt_tokens=281, completion_tokens=ELICITATION_MAX_TOKENS))
        llm, sent = self.client("https://openrouter.ai/api/v1", [cut])
        with self.assertRaises(ContextWindowExceeded) as caught:
            llm.chat("elicitation", "", "facts")
        self.assertTrue(caught.exception.at_answer_limit)
        self.assertIn(f"GPTKB Studio's answer limit of {ELICITATION_MAX_TOKENS:,} tokens", str(caught.exception))

    def test_small_context_window_asks_again_without_the_cap(self):
        too_small = status_error(400, "This model's maximum context length is 8192 tokens. "
                                      "However, you requested 16500 tokens.")
        llm, sent = self.client("https://openrouter.ai/api/v1", [too_small, self.answer("[1]")])
        self.assertEqual(llm.chat("elicitation", "", "facts"), "[1]")
        self.assertEqual(len(sent), 2)
        self.assertNotIn("max_tokens", sent[1])


class ThinkingDefaultTest(unittest.TestCase):
    def test_thinking_is_off_unless_turned_on(self):
        from app.runner import resolve_reasoning_settings
        thinks_by_default = {"toggle": {"default_on": True, "on_value": True, "off_value": False,
                                        "target": ["extra_body", "chat_template_kwargs", "enable_thinking"]},
                             "effort": None}
        self.assertEqual(resolve_reasoning_settings(thinks_by_default, None, None), (None, False))
        self.assertEqual(resolve_reasoning_settings(thinks_by_default, None, True), (None, True))
