import json
import unittest
from unittest.mock import MagicMock

from google.genai import errors
import planner


class TestPlannerOffline(unittest.TestCase):
    def setUp(self):
        self.valid_plan = {
            "goal": "Prepare for an AI internship in 30 days",
            "complexity": "complex",
            "status": "planned",
            "clarification_question": None,
            "tasks": [
                {
                    "task_id": 1,
                    "title": "Assess current skills",
                    "description": "Evaluate Python, ML and data analysis knowledge.",
                    "priority": "high",
                    "dependencies": [],
                    "expected_outcome": "Identified skill gaps",
                    "suggested_agent": "analysis_agent",
                },
                {
                    "task_id": 2,
                    "title": "Create a learning schedule",
                    "description": "Develop a 30-day learning roadmap.",
                    "priority": "high",
                    "dependencies": [1],
                    "expected_outcome": "Structured learning schedule",
                    "suggested_agent": "planner_agent",
                },
            ],
        }

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            planner.create_plan(MagicMock(), "gemini-3.5-flash-lite", "   ")

    def test_api_failure(self):
        client = MagicMock()
        client.models.generate_content.side_effect = errors.APIError(
            400, {"error": {"status": "INVALID_ARGUMENT", "message": "Bad request"}}
        )
        with self.assertRaises(planner.PlannerError):
            planner.create_plan(client, "gemini-3.5-flash-lite", "Build a study plan")

    def test_invalid_json(self):
        with self.assertRaises(planner.PlannerError):
            planner.parse_plan("{broken json")

    def test_incomplete_plan(self):
        bad = {"goal": "Test", "complexity": "simple", "status": "planned", "tasks": []}
        with self.assertRaises(ValueError):
            planner.validate_plan(bad)

    def test_dependency_cycle(self):
        cyclic = json.loads(json.dumps(self.valid_plan))
        cyclic["tasks"][0]["dependencies"] = [2]
        with self.assertRaises(ValueError):
            planner.validate_plan(cyclic)

    def test_clarification_plan(self):
        clar = {
            "goal": "Help me with my project",
            "complexity": "moderate",
            "status": "needs_clarification",
            "clarification_question": "What kind of project are you working on?",
            "tasks": [],
        }
        result = planner.validate_plan(clar)
        self.assertEqual(result["status"], "needs_clarification")
        self.assertEqual(result["tasks"], [])


if __name__ == "__main__":
    unittest.main()