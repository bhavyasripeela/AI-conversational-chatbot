"""Offline tests for the provider-independent LLM layer and agent integration."""

import json
import os
import sys
import unittest
import urllib.error
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors

import planner
import research_agent
from llm.base import (
    BaseLLMProvider,
    LLMConfigError,
    LLMConnectionError,
    LLMError,
    LLMQuotaError,
    LLMResponse,
)
from llm.factory import get_llm_provider
from llm.gemini_provider import GeminiProvider
from llm.groq_provider import GroqProvider
from llm.ollama_provider import OllamaProvider


def _grounded(text, chunks):
    return SimpleNamespace(
        text=text,
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    grounding_chunks=[
                        SimpleNamespace(web=SimpleNamespace(**chunk)) for chunk in chunks
                    ],
                    web_search_queries=["query"],
                )
            )
        ],
    )


class ScriptedProvider(BaseLLMProvider):
    def __init__(self, responses):
        super().__init__("scripted-model")
        self._responses = list(responses)
        self.calls = 0

    def generate(self, prompt: str, **kwargs):
        self.calls += 1
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class TestProviderSelection(unittest.TestCase):
    def test_explicit_names_select_the_matching_provider(self):
        with patch("llm.factory.GroqProvider", return_value="groq") as groq, patch(
            "llm.factory.GeminiProvider", return_value="gemini"
        ) as gemini, patch("llm.factory.OllamaProvider", return_value="ollama") as ollama:
            self.assertEqual(get_llm_provider("groq"), "groq")
            self.assertEqual(get_llm_provider("gemini"), "gemini")
            self.assertEqual(get_llm_provider("ollama"), "ollama")
        groq.assert_called_once_with()
        gemini.assert_called_once_with()
        ollama.assert_called_once_with()

    def test_environment_variable_selects_provider(self):
        with patch("llm.factory.load_dotenv"), patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}):
            with patch("llm.factory.GeminiProvider", return_value="from-env") as gemini:
                self.assertEqual(get_llm_provider(), "from-env")
        gemini.assert_called_once_with()

    def test_missing_provider_defaults_to_groq(self):
        with patch("llm.factory.load_dotenv"), patch.dict(os.environ, {"LLM_PROVIDER": ""}):
            with patch("llm.factory.GroqProvider", return_value="default") as groq:
                self.assertEqual(get_llm_provider(), "default")
        groq.assert_called_once_with()

    def test_unknown_provider_is_rejected(self):
        with patch("llm.factory.load_dotenv"):
            with self.assertRaises(LLMConfigError) as ctx:
                get_llm_provider("not-a-provider")
        self.assertIn("not-a-provider", str(ctx.exception))
        self.assertIn("groq", str(ctx.exception))


class TestMissingConfiguration(unittest.TestCase):
    def test_groq_missing_key(self):
        with self.assertRaises(LLMConfigError) as ctx:
            GroqProvider(api_key="")
        self.assertIn("GROQ_API_KEY", str(ctx.exception))

    def test_gemini_missing_key(self):
        with self.assertRaises(LLMConfigError) as ctx:
            GeminiProvider(api_key="   ")
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))

    def test_ollama_missing_model(self):
        with self.assertRaises(LLMConfigError) as ctx:
            OllamaProvider(model="")
        self.assertIn("OLLAMA_MODEL", str(ctx.exception))

    def test_factory_reports_missing_groq_key(self):
        with patch("llm.factory.load_dotenv"), patch("llm.groq_provider.load_dotenv"):
            with patch.dict(os.environ, {"LLM_PROVIDER": "groq", "GROQ_API_KEY": ""}, clear=False):
                with self.assertRaises(LLMConfigError) as ctx:
                    get_llm_provider()
        self.assertIn("GROQ_API_KEY", str(ctx.exception))


class TestProviderResponses(unittest.TestCase):
    def test_groq_response_uses_common_format(self):
        client = MagicMock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  hello from groq  "))]
        )
        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b", client=client)
        response = provider.generate("Say hello", temperature=0.2, json_mode=True)

        self.assertIsInstance(response, LLMResponse)
        self.assertEqual(response.text, "  hello from groq  ")
        self.assertEqual(response.provider, "groq")
        self.assertEqual(response.model, "openai/gpt-oss-20b")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "openai/gpt-oss-20b")
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertEqual(request["messages"][0]["role"], "user")

    def test_groq_sdk_retries_are_disabled(self):
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
        )
        mock_groq = MagicMock()
        mock_groq.return_value.chat.completions.create.return_value = completion
        fake_groq_module = ModuleType("groq")
        fake_groq_module.Groq = mock_groq
        with patch.dict(sys.modules, {"groq": fake_groq_module}):
            provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b")
            response = provider.generate("hello")
        mock_groq.assert_called_once_with(api_key="test-key", timeout=60.0, max_retries=0)
        self.assertEqual(response.provider, "groq")
        self.assertEqual(response.text, "ok")

    def test_groq_rate_limit_is_not_retried(self):
        class RateLimitError(Exception):
            status_code = 429

        client = MagicMock()
        client.chat.completions.create.side_effect = RateLimitError("slow down")
        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b", client=client)
        with self.assertRaises(LLMQuotaError):
            provider.generate("hello")
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_groq_api_failure_is_a_clear_error(self):
        class StatusError(Exception):
            status_code = 500

        client = MagicMock()
        client.chat.completions.create.side_effect = StatusError("backend down")
        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b", client=client)
        with self.assertRaises(LLMError) as ctx:
            provider.generate("hello")
        self.assertNotIsInstance(ctx.exception, LLMQuotaError)
        self.assertIn("500", str(ctx.exception))
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_gemini_response_uses_common_format(self):
        sdk_response = SimpleNamespace(text="gemini text", candidates=[])
        with patch("llm.gemini_provider.genai.Client") as mock_client:
            mock_client.return_value.models.generate_content.return_value = sdk_response
            provider = GeminiProvider(api_key="test-key", model="gemini-3.5-flash-lite")
            response = provider.generate("hello", temperature=0.2, json_mode=True)

        self.assertIsInstance(response, LLMResponse)
        self.assertEqual(response.text, "gemini text")
        self.assertEqual(response.provider, "gemini")
        self.assertEqual(response.model, "gemini-3.5-flash-lite")
        self.assertIs(response.raw, sdk_response)
        http_options = mock_client.call_args.kwargs["http_options"]
        self.assertEqual(http_options.timeout, 60_000)
        self.assertEqual(http_options.retry_options.attempts, 1)

    def test_gemini_quota_is_not_retried(self):
        with patch("llm.gemini_provider.genai.Client") as mock_client:
            generate = mock_client.return_value.models.generate_content
            generate.side_effect = errors.APIError(
                429,
                {"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota exhausted"}},
            )
            provider = GeminiProvider(api_key="test-key", model="gemini-2.5-flash-lite")
            with self.assertRaises(LLMQuotaError) as ctx:
                provider.generate("hello")
        self.assertEqual(generate.call_count, 1)
        self.assertIn("not retried", str(ctx.exception).lower())
        self.assertIn("quota", str(ctx.exception).lower())

    def test_gemini_api_failure_is_a_clear_error(self):
        with patch("llm.gemini_provider.genai.Client") as mock_client:
            generate = mock_client.return_value.models.generate_content
            generate.side_effect = errors.APIError(
                500,
                {"error": {"status": "INTERNAL", "message": "backend failed"}},
            )
            provider = GeminiProvider(api_key="test-key", model="gemini-3.5-flash-lite")
            with self.assertRaises(LLMError) as ctx:
                provider.generate("hello")
        self.assertEqual(generate.call_count, 1)
        self.assertNotIsInstance(ctx.exception, LLMQuotaError)
        self.assertIn("500", str(ctx.exception))

    def test_ollama_response_uses_common_format(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def read(self):
                return json.dumps(
                    {"message": {"role": "assistant", "content": "local answer"}}
                ).encode("utf-8")

        provider = OllamaProvider(model="llama3.2", host="http://127.0.0.1:11434", timeout=5)
        with patch("llm.ollama_provider.urllib.request.urlopen", return_value=FakeResponse()) as urlopen:
            response = provider.generate("hello", json_mode=True, temperature=0.2)

        self.assertIsInstance(response, LLMResponse)
        self.assertEqual(response.text, "local answer")
        self.assertEqual(response.provider, "ollama")
        self.assertEqual(response.model, "llama3.2")
        sent = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(sent["model"], "llama3.2")
        self.assertFalse(sent["stream"])
        self.assertEqual(sent["format"], "json")
        self.assertEqual(sent["options"]["temperature"], 0.2)

    def test_ollama_unavailable_is_a_clear_error(self):
        provider = OllamaProvider(model="llama3.2", host="http://127.0.0.1:11434")
        with patch(
            "llm.ollama_provider.urllib.request.urlopen",
            side_effect=urllib.error.URLError(ConnectionRefusedError("refused")),
        ):
            with self.assertRaises(LLMConnectionError) as ctx:
                provider.generate("hello")
        message = str(ctx.exception)
        self.assertIn("Ollama is not available", message)
        self.assertIn("optional", message)

    def test_ollama_think_defaults_false_and_supports_override(self):
        class FakeResponse:
            def __init__(self, content: str):
                self._content = content

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def read(self):
                return json.dumps(
                    {"message": {"role": "assistant", "content": self._content}, "done_reason": "stop"}
                ).encode("utf-8")

        provider = OllamaProvider(model="qwen3.5:4b", host="http://127.0.0.1:11434")
        with patch(
            "llm.ollama_provider.urllib.request.urlopen",
            side_effect=[FakeResponse("plain reply"), FakeResponse('{"status":"ok"}'), FakeResponse("reasoned")],
        ) as urlopen:
            text_resp = provider.generate("hello", temperature=0.2)
            json_resp = provider.generate("return json", json_mode=True, max_completion_tokens=256)
            think_resp = provider.generate("reason", think=True)

        self.assertEqual(text_resp.text, "plain reply")
        self.assertEqual(json_resp.text, '{"status":"ok"}')
        self.assertEqual(think_resp.text, "reasoned")

        sent_text = json.loads(urlopen.call_args_list[0].args[0].data.decode("utf-8"))
        sent_json = json.loads(urlopen.call_args_list[1].args[0].data.decode("utf-8"))
        sent_think = json.loads(urlopen.call_args_list[2].args[0].data.decode("utf-8"))
        self.assertIs(sent_text["think"], False)
        self.assertIs(sent_json["think"], False)
        self.assertEqual(sent_json["format"], "json")
        self.assertEqual(sent_json["options"], {"num_predict": 256})
        self.assertIs(sent_think["think"], True)

        think_provider = OllamaProvider(model="qwen3.5:4b", host="http://127.0.0.1:11434", think=True)
        with patch(
            "llm.ollama_provider.urllib.request.urlopen",
            return_value=FakeResponse("constructor think"),
        ) as urlopen:
            think_provider.generate("hello")
        sent_ctor = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
        self.assertIs(sent_ctor["think"], True)

    def test_ollama_invalid_think_raises_config_error(self):
        for bad_value in ("false", "true", 0, 1, None):
            with self.assertRaises(LLMConfigError):
                OllamaProvider(model="qwen3.5:4b", host="http://127.0.0.1:11434", think=bad_value)  # type: ignore[arg-type]

        provider = OllamaProvider(model="qwen3.5:4b", host="http://127.0.0.1:11434")
        with self.assertRaises(LLMConfigError):
            provider.generate("hello", think="no")

    def test_ollama_empty_content_with_done_reason_length_raises_error(self):
        class FakeResponse:
            def __init__(self, body: dict):
                self._body = body

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def read(self):
                return json.dumps(self._body).encode("utf-8")

        provider = OllamaProvider(model="qwen3.5:4b", host="http://127.0.0.1:11434")

        with patch(
            "llm.ollama_provider.urllib.request.urlopen",
            return_value=FakeResponse(
                {
                    "message": {"role": "assistant", "content": "", "thinking": "Long reasoning..."},
                    "done_reason": "length",
                }
            ),
        ):
            with self.assertRaises(LLMError) as ctx:
                provider.generate("hello", max_completion_tokens=256)
        self.assertIn("done_reason='length'", str(ctx.exception))
        self.assertIn("thinking", str(ctx.exception).lower())

        with patch(
            "llm.ollama_provider.urllib.request.urlopen",
            return_value=FakeResponse(
                {
                    "message": {"role": "assistant", "content": "   "},
                    "done_reason": "length",
                }
            ),
        ):
            with self.assertRaises(LLMError) as ctx:
                provider.generate("hello", max_completion_tokens=256)
        self.assertIn("done_reason='length'", str(ctx.exception))

    def test_ollama_http_404_and_429_errors(self):
        provider = OllamaProvider(model="missing:model", host="http://127.0.0.1:11434")
        err_404 = urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/chat",
            404,
            "Not Found",
            {},
            None,
        )
        with patch("llm.ollama_provider.urllib.request.urlopen", side_effect=err_404):
            with self.assertRaises(LLMError) as ctx:
                provider.generate("hello")
        self.assertEqual(ctx.exception.code, 404)
        self.assertIn("missing:model", str(ctx.exception))

        err_429 = urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/chat",
            429,
            "Too Many Requests",
            {},
            None,
        )
        with patch("llm.ollama_provider.urllib.request.urlopen", side_effect=err_429):
            with self.assertRaises(LLMQuotaError) as ctx:
                provider.generate("hello")
        self.assertEqual(ctx.exception.code, 429)

    def test_empty_prompt_is_rejected(self):
        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b", client=MagicMock())
        with self.assertRaises(LLMError) as ctx:
            provider.generate("   ")
        self.assertIn("empty", str(ctx.exception).lower())

    def test_groq_forwards_max_completion_tokens_only_when_provided(self):
        client = MagicMock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
        )
        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b", client=client)

        provider.generate("hello")
        self.assertNotIn("max_completion_tokens", client.chat.completions.create.call_args.kwargs)

        provider.generate("hello", max_completion_tokens=4096)
        self.assertEqual(client.chat.completions.create.call_args.kwargs["max_completion_tokens"], 4096)

    def test_groq_json_validate_failed_token_exhaustion_is_clear_error(self):
        class BadRequestError(Exception):
            status_code = 400

        client = MagicMock()
        client.chat.completions.create.side_effect = BadRequestError(
            "json_validate_failed: max completion tokens reached before generating a valid document"
        )
        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b", client=client)
        with self.assertRaises(LLMError) as ctx:
            provider.generate("hello", json_mode=True, max_completion_tokens=4096)
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertEqual(ctx.exception.code, 400)
        self.assertIn("completion-token limit", str(ctx.exception).lower())
        self.assertIn("json_validate_failed", str(ctx.exception).lower())

    def test_groq_413_tpm_limit_is_clear_error_and_not_retried(self):
        class PayloadTooLargeError(Exception):
            status_code = 413

        client = MagicMock()
        client.chat.completions.create.side_effect = PayloadTooLargeError(
            "Request too large for model openai/gpt-oss-20b on tokens per minute (TPM): Limit 8000, Requested 9073"
        )
        provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b", client=client)
        with self.assertRaises(LLMError) as ctx:
            provider.generate("hello", json_mode=True, max_completion_tokens=3584)
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertEqual(ctx.exception.code, 413)
        self.assertIn("tpm", str(ctx.exception).lower())
        self.assertIn("413", str(ctx.exception))

    def test_gemini_maps_max_completion_tokens_only_when_provided(self):
        sdk_response = SimpleNamespace(text="gemini text", candidates=[])
        with patch("llm.gemini_provider.genai.Client") as mock_client:
            generate = mock_client.return_value.models.generate_content
            generate.return_value = sdk_response
            provider = GeminiProvider(api_key="test-key", model="gemini-3.5-flash-lite")

            provider.generate("hello")
            self.assertNotIn("config", generate.call_args.kwargs)

            provider.generate("hello", max_completion_tokens=4096)
            config = generate.call_args.kwargs["config"]
            self.assertEqual(config.max_output_tokens, 4096)

    def test_ollama_maps_max_completion_tokens_only_when_provided(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def read(self):
                return json.dumps(
                    {"message": {"role": "assistant", "content": "local answer"}}
                ).encode("utf-8")

        provider = OllamaProvider(model="llama3.2", host="http://127.0.0.1:11434", timeout=5)
        with patch("llm.ollama_provider.urllib.request.urlopen", return_value=FakeResponse()) as urlopen:
            provider.generate("hello")
            sent_default = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
            self.assertNotIn("options", sent_default)

            provider.generate("hello", temperature=0.2, max_completion_tokens=4096)
            sent_with_tokens = json.loads(urlopen.call_args.args[0].data.decode("utf-8"))
            self.assertEqual(
                sent_with_tokens["options"],
                {"temperature": 0.2, "num_predict": 4096},
            )

    def test_invalid_max_completion_tokens_raises_config_error(self):
        groq_provider = GroqProvider(api_key="test-key", model="openai/gpt-oss-20b", client=MagicMock())
        ollama_provider = OllamaProvider(model="llama3.2", host="http://127.0.0.1:11434")
        with patch("llm.gemini_provider.genai.Client"):
            gemini_provider = GeminiProvider(api_key="test-key", model="gemini-3.5-flash-lite")

        for provider in (groq_provider, gemini_provider, ollama_provider):
            for bad_value in (0, -100, True, False, "4096", 12.5):
                with self.assertRaises(LLMConfigError) as ctx:
                    provider.generate("hello", max_completion_tokens=bad_value)
                self.assertIn("max_completion_tokens", str(ctx.exception))


class TestPlannerIntegration(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "goal": "Prepare for an AI internship in 30 days",
            "complexity": "complex",
            "status": "planned",
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Assess current skills",
                    "description": "Evaluate Python and machine learning knowledge.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "Identified skill gaps",
                    "suggested_agent": "analysis_agent",
                }
            ],
        }

    def test_create_plan_accepts_any_provider(self):
        provider = ScriptedProvider(
            [LLMResponse(text=json.dumps(self.plan), provider="scripted", model="scripted-model")]
        )
        result = planner.create_plan(provider, provider.model, "Prepare for an AI internship")
        self.assertEqual(result["goal"], self.plan["goal"])
        self.assertEqual(result["status"], "planned")
        self.assertEqual(result["tasks"][0]["suggested_agent"], "analysis_agent")
        self.assertEqual(provider.calls, 1)

    def test_provider_quota_error_is_not_retried(self):
        provider = ScriptedProvider(
            [LLMQuotaError("Gemini quota exhausted. The request was not retried.", provider="gemini", code=429)]
        )
        with self.assertRaises(planner.PlannerError) as ctx:
            planner.create_plan(provider, provider.model, "Build a study plan")
        self.assertEqual(provider.calls, 1)
        self.assertIn("not retried", str(ctx.exception).lower())

    def test_legacy_gemini_quota_is_not_retried(self):
        client = MagicMock()
        client.models.generate_content.side_effect = errors.APIError(
            429,
            {"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota exhausted"}},
        )
        with self.assertRaises(planner.PlannerError) as ctx:
            planner.create_plan(client, "gemini-3.5-flash-lite", "Build a study plan")
        self.assertEqual(client.models.generate_content.call_count, 1)
        self.assertIn("not retried", str(ctx.exception).lower())


class TestResearchIntegration(unittest.TestCase):
    def test_provider_without_grounding_does_not_invent_sources(self):
        provider = ScriptedProvider(
            [
                LLMResponse(
                    text="Ungrounded notes.",
                    provider="groq",
                    model="openai/gpt-oss-20b",
                    metadata={"grounding_supported": False},
                )
            ]
        )
        with patch(
            "google.genai.types.GenerateContentConfig",
            side_effect=AssertionError("Gemini config should not be constructed for non-Gemini providers"),
        ):
            report = research_agent.conduct_research(provider, provider.model, "Fusion policy")
        self.assertEqual(report["status"], "insufficient_sources")
        self.assertEqual(report["sources"], [])
        self.assertEqual(provider.calls, 1)
        self.assertIn("does not support Google Search grounding", report["limitations"][0])

    def test_provider_grounding_metadata_still_supplies_urls(self):
        analysis = {
            "topic": "Python 3.14",
            "objective": "Summarize Python 3.14",
            "status": "completed",
            "summary": "Summary text.",
            "key_findings": [
                {
                    "finding": "Official docs cover Python 3.14.",
                    "explanation": "Grounded in retrieved docs.",
                    "source_ids": ["source_1"],
                }
            ],
            "detailed_report": "Detailed text.",
            "limitations": [],
            "conclusion": "Conclusion text.",
        }
        provider = ScriptedProvider(
            [
                LLMResponse(
                    text="Grounded notes.",
                    provider="gemini",
                    model="gemini-2.5-flash-lite",
                    raw=_grounded(
                        "Grounded notes.",
                        [{"uri": "https://docs.python.org/3.14/", "title": "Python 3.14 Docs"}],
                    ),
                    metadata={"grounding_supported": True},
                ),
                LLMResponse(
                    text=json.dumps(analysis),
                    provider="gemini",
                    model="gemini-2.5-flash-lite",
                ),
            ]
        )
        report = research_agent.conduct_research(provider, provider.model, "Python 3.14")
        self.assertEqual(report["sources"][0]["url"], "https://docs.python.org/3.14/")
        self.assertEqual(provider.calls, 2)

    def test_legacy_research_quota_is_not_retried(self):
        client = MagicMock()
        client.models.generate_content.side_effect = errors.APIError(
            429,
            {"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota exhausted"}},
        )
        with self.assertRaises(research_agent.ResearchError) as ctx:
            research_agent.conduct_research(client, "gemini-2.5-flash-lite", "AI news")
        self.assertEqual(client.models.generate_content.call_count, 1)
        self.assertIn("not retried", str(ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
