import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from google.genai import errors
import research_agent


def make_grounded_response(text, chunks, queries=None):
    return SimpleNamespace(
        text=text,
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    grounding_chunks=[
                        SimpleNamespace(web=SimpleNamespace(**c)) for c in chunks
                    ],
                    web_search_queries=queries or [],
                )
            )
        ],
    )


class TestResearchAgentOffline(unittest.TestCase):
    def test_empty_input(self):
        with self.assertRaises(ValueError):
            research_agent.conduct_research(MagicMock(), "gemini-2.5-flash-lite", "   ")

    def test_extract_sources_deduplicates_and_preserves_metadata(self):
        resp = make_grounded_response(
            "Notes",
            [
                {"uri": "https://example.org/a", "title": "Source A", "domain": "example.org"},
                {"uri": "https://example.org/a", "title": "Dup A", "domain": "example.org"},
                {"uri": "https://www.docs.python.org/3/", "title": "Python Docs"},
            ],
            queries=["python grounding"],
        )
        sources = research_agent.extract_sources(resp)
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["source_id"], "source_1")
        self.assertEqual(sources[1]["publisher"], "docs.python.org")
        self.assertIsNone(sources[0]["published_date"])
        self.assertEqual(research_agent.extract_search_queries(resp), ["python grounding"])

    def test_missing_grounding_returns_insufficient_sources(self):
        client = MagicMock()
        client.models.generate_content.return_value = make_grounded_response("Some text", [])
        report = research_agent.conduct_research(client, "gemini-2.5-flash-lite", "Obscure topic")
        self.assertEqual(report["status"], "insufficient_sources")
        self.assertEqual(report["sources"], [])

    def test_api_failure(self):
        client = MagicMock()
        client.models.generate_content.side_effect = errors.APIError(
            400, {"error": {"status": "INVALID_ARGUMENT", "message": "Bad request"}}
        )
        with self.assertRaises(research_agent.ResearchError):
            research_agent.conduct_research(client, "gemini-2.5-flash-lite", "AI news")

    def test_urls_always_come_from_grounding_metadata(self):
        analysis_json = json.dumps({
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
            "sources": [{"source_id": "fake", "url": "https://fake.invalid", "title": "Fake"}],
        })
        client = MagicMock()
        client.models.generate_content.side_effect = [
            make_grounded_response(
                "Grounded notes.",
                [{"uri": "https://docs.python.org/3.14/", "title": "Python 3.14 Docs"}],
                queries=["Python 3.14 release notes"],
            ),
            SimpleNamespace(text=analysis_json),
        ]
        report = research_agent.conduct_research(client, "gemini-2.5-flash-lite", "Python 3.14")
        self.assertEqual(report["sources"][0]["url"], "https://docs.python.org/3.14/")
        self.assertNotIn("fake.invalid", json.dumps(report["sources"]))

    def test_invalid_json(self):
        with self.assertRaises(research_agent.ResearchError):
            research_agent._parse_json_object("{invalid json")

    def test_unknown_source_id_rejected(self):
        bad = {
            "topic": "Test",
            "status": "completed",
            "summary": "Summary",
            "key_findings": [
                {"finding": "Claim", "explanation": "Detail", "source_ids": ["source_99"]}
            ],
            "detailed_report": "Body",
            "limitations": [],
            "sources": [
                {
                    "source_id": "source_1",
                    "title": "Real Source",
                    "url": "https://example.org",
                    "publisher": "example.org",
                    "published_date": None,
                }
            ],
        }
        with self.assertRaises(ValueError):
            research_agent.validate_research_report(bad)

    def test_detailed_report_must_be_string(self):
        base = {
            "topic": "AI Agents 2026",
            "status": "completed",
            "summary": "Summary",
            "key_findings": [
                {"finding": "Claim", "explanation": "Detail", "source_ids": ["source_1"]}
            ],
            "detailed_report": "## Section 1\nValid multiline string report.",
            "limitations": [],
            "sources": [
                {
                    "source_id": "source_1",
                    "title": "Real Source",
                    "url": "https://example.org",
                    "publisher": "example.org",
                    "published_date": None,
                }
            ],
        }
        validated = research_agent.validate_research_report(base)
        self.assertEqual(validated["detailed_report"], "## Section 1\nValid multiline string report.")
        self.assertEqual(validated["key_findings"][0]["source_ids"], ["source_1"])

        for invalid_value in ({"intro": "nested dict"}, ["para 1", "para 2"], 42, None):
            bad = dict(base, detailed_report=invalid_value)
            with self.assertRaises(ValueError) as ctx:
                research_agent.validate_research_report(bad)
            self.assertIn("detailed_report", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
