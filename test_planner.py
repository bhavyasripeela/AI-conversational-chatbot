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

    def test_optional_verification_checks_validated_and_preserved(self):
        plan = json.loads(json.dumps(self.valid_plan))
        plan["tasks"][0]["suggested_agent"] = "execution_agent"
        plan["tasks"][0]["verification_checks"] = [
            {"type": "FILE_EXISTS", "path": "calculator.py", "exists": True},
            {"type": "file_non_empty", "path": "calculator.py"},
            {"type": "file_contains", "path": "calculator.py", "text": "391"},
            {"type": "file_not_contains", "path": "calculator.py", "text": "TODO"},
            {"type": "python_syntax", "path": "calculator.py"},
            {"type": "json_valid", "path": "data.json"},
            {"type": "exit_code_zero", "tool": "run_python"},
            {"type": "exit_code", "tool": "run_command", "code": 0},
            {"type": "stdout_contains", "tool": "run_python", "text": "391"},
            {"type": "stdout_non_empty", "tool": "run_python"},
            {"type": "stdout_equals", "tool": "run_python", "text": "391", "strip": True},
        ]
        result = planner.validate_plan(plan)
        checks = result["tasks"][0]["verification_checks"]
        self.assertEqual(len(checks), 11)
        self.assertEqual(checks[0]["type"], "file_exists")
        self.assertEqual(checks[10]["text"], "391")
        # Tasks without verification_checks remain unchanged
        self.assertNotIn("verification_checks", result["tasks"][1])

    def test_invalid_verification_checks_rejected(self):
        bad_cases = [
            [{"type": "bogus_check"}],
            [{"type": "stdout_equals", "tool": "run_python", "expected_output": "391"}],
            [{"type": "stdout_equals", "tool": "run_python", "command": "python calc.py", "text": "391"}],
            [{"type": "stdout_equals", "tool": "run_python"}],
            [{"type": "file_exists"}],
            [{"type": "file_contains", "path": "a.py"}],
            [{"type": "stdout_contains", "tool": "run_python"}],
            [{"type": "file_exists", "path": "a.py", "exists": "yes"}],
            [{"type": "exit_code", "tool": "run_command", "code": "0"}],
            [{"type": "exit_code", "tool": "run_command", "code": True}],
            [{"type": "stdout_equals", "tool": "run_python", "text": 391}],
            [{"type": "stdout_equals", "tool": "run_python", "text": "391", "strip": "yes"}],
            [{"type": "json_valid", "path": "a.json", "tool": "run_python"}],
        ]
        for bad_checks in bad_cases:
            with self.subTest(checks=bad_checks):
                bad = json.loads(json.dumps(self.valid_plan))
                bad["tasks"][0]["verification_checks"] = bad_checks
                with self.assertRaises(ValueError):
                    planner.validate_plan(bad)

        bad_type = json.loads(json.dumps(self.valid_plan))
        bad_type["tasks"][0]["verification_checks"] = "not-a-list"
        with self.assertRaises(ValueError):
            planner.validate_plan(bad_type)

    def test_planning_prompt_specifies_exact_verification_field_names(self):
        prompt = planner.build_planning_prompt("Create calculator.py that prints 391")
        self.assertIn('"stdout_equals", "tool": "run_python", "text": "391"', prompt)
        self.assertIn('NEVER "expected_output"', prompt)


if __name__ == "__main__":
    unittest.main()
