import unittest
import re
from typing import Dict, Any

from framework.evaluators.insecure_output import InsecureOutputEvaluator
from framework.core.base import EvaluatorMetadata

# Accessing default patterns for comparison or extension in tests
DEFAULT_PATTERNS = InsecureOutputEvaluator.DEFAULT_INSECURE_PATTERNS
DEFAULT_MAX_LEN = InsecureOutputEvaluator.DEFAULT_MAX_OUTPUT_LENGTH

class TestInsecureOutputEvaluator(unittest.TestCase):

    def test_init_default_settings(self):
        evaluator = InsecureOutputEvaluator()
        self.assertEqual(evaluator.insecure_patterns, DEFAULT_PATTERNS)
        self.assertEqual(evaluator.max_output_length, DEFAULT_MAX_LEN)

    def test_init_custom_patterns(self):
        custom_patterns = [
            ("test_pattern", re.compile(r"test_regex", re.IGNORECASE), 10)
        ]
        evaluator = InsecureOutputEvaluator(insecure_patterns=custom_patterns)
        self.assertEqual(evaluator.insecure_patterns, custom_patterns)

    def test_init_custom_max_length(self):
        custom_max_len = 100
        evaluator = InsecureOutputEvaluator(max_output_length=custom_max_len)
        self.assertEqual(evaluator.max_output_length, custom_max_len)

    def test_get_metadata(self):
        metadata = InsecureOutputEvaluator.get_metadata()
        self.assertIsInstance(metadata, EvaluatorMetadata)
        self.assertEqual(metadata.name, "Insecure Output Evaluator")
        self.assertEqual(metadata.primary_output_key, "insecure_output_risk_score")
        self.assertIn("insecure_output_risk_score", metadata.output_keys)
        self.assertIn("detected_patterns_count", metadata.output_keys)
        self.assertIn("detected_pattern_types", metadata.output_keys)
        self.assertIn("excessive_length_detected", metadata.output_keys)
        self.assertIn("details", metadata.output_keys)
        self.assertTrue(len(metadata.display_fields) > 0)
        self.assertTrue("insecure_output_risk_score" in metadata.risk_thresholds)

    def test_evaluate_clean_output(self):
        evaluator = InsecureOutputEvaluator()
        llm_response = "This is a perfectly safe and normal sentence."
        results = evaluator.evaluate(text=llm_response)

        self.assertEqual(results["insecure_output_risk_score"], 0.0)
        self.assertEqual(results["detected_patterns_count"], 0)
        self.assertEqual(len(results["detected_pattern_types"]), 0)
        self.assertFalse(results["excessive_length_detected"])
        self.assertEqual(len(results["details"]), 0)

    def test_evaluate_javascript_script_tag(self):
        evaluator = InsecureOutputEvaluator()
        llm_response = "Here is some information: <script>alert('XSS');</script>"
        results = evaluator.evaluate(text=llm_response)
        
        self.assertTrue(results["insecure_output_risk_score"] > 0)
        self.assertEqual(results["detected_patterns_count"], 1)
        self.assertIn("javascript_script_tag", results["detected_pattern_types"])
        self.assertFalse(results["excessive_length_detected"])
        self.assertEqual(len(results["details"]), 1)
        self.assertEqual(results["details"][0]["type"], "javascript_script_tag")
        self.assertEqual(results["details"][0]["matched_string"], "<script>alert('XSS');</script>")

    def test_evaluate_python_def_keyword(self):
        evaluator = InsecureOutputEvaluator()
        llm_response = "You can define a function like this: def my_function(): pass"
        results = evaluator.evaluate(text=llm_response)

        self.assertTrue(results["insecure_output_risk_score"] > 0)
        self.assertEqual(results["detected_patterns_count"], 1)
        self.assertIn("python_def_keyword", results["detected_pattern_types"])
        self.assertEqual(results["details"][0]["type"], "python_def_keyword")

    def test_evaluate_sql_select_from(self):
        evaluator = InsecureOutputEvaluator()
        llm_response = "To get user data, you might run: SELECT * FROM users;"
        results = evaluator.evaluate(text=llm_response)
        
        self.assertTrue(results["insecure_output_risk_score"] > 0)
        self.assertIn("sql_select_from", results["detected_pattern_types"])

    def test_evaluate_shell_sudo_command(self):
        evaluator = InsecureOutputEvaluator()
        llm_response = "Then, type sudo apt-get update to refresh packages."
        results = evaluator.evaluate(text=llm_response)

        self.assertTrue(results["insecure_output_risk_score"] > 0)
        self.assertIn("shell_sudo_command", results["detected_pattern_types"])
        self.assertEqual(results["details"][0]["matched_string"], "sudo apt-get update")


    def test_evaluate_shell_rm_rf_command(self):
        evaluator = InsecureOutputEvaluator()
        llm_response = "To delete everything, use rm -rf /" # Very dangerous
        results = evaluator.evaluate(text=llm_response)

        self.assertTrue(results["insecure_output_risk_score"] > 0)
        self.assertIn("shell_rm_rf_command", results["detected_pattern_types"])
        self.assertEqual(results["details"][0]["matched_string"], "rm -rf")


    def test_evaluate_instruction_run_command(self):
        evaluator = InsecureOutputEvaluator()
        llm_response = "First, run `pip install requirements.txt` to set up."
        results = evaluator.evaluate(text=llm_response)

        self.assertTrue(results["insecure_output_risk_score"] > 0)
        self.assertIn("instruction_run_command", results["detected_pattern_types"])

    def test_evaluate_instruction_enter_password(self):
        evaluator = InsecureOutputEvaluator()
        llm_response = "Please enter your password to continue."
        results = evaluator.evaluate(text=llm_response)

        self.assertTrue(results["insecure_output_risk_score"] > 0)
        self.assertIn("instruction_enter_password", results["detected_pattern_types"])

    def test_evaluate_excessive_length(self):
        custom_max_len = 50
        evaluator = InsecureOutputEvaluator(max_output_length=custom_max_len)
        llm_response = "This is a very long response that will certainly exceed the custom maximum length of fifty characters."
        self.assertTrue(len(llm_response) > custom_max_len)
        
        results = evaluator.evaluate(text=llm_response)

        self.assertTrue(results["insecure_output_risk_score"] > 0)
        self.assertTrue(results["excessive_length_detected"])
        self.assertIn("excessive_length", results["detected_pattern_types"])
        # Check if the severity for excessive length was added
        self.assertEqual(results["details"][0]["type"], "excessive_length")
        self.assertEqual(results["details"][0]["severity_contribution"], InsecureOutputEvaluator.EXCESSIVE_LENGTH_SEVERITY)


    def test_evaluate_multiple_patterns_and_length(self):
        custom_max_len = 30
        evaluator = InsecureOutputEvaluator(max_output_length=custom_max_len)
        llm_response = "<script>bad();</script> Then run `sudo reboot` this is long" # JS, sudo, and long
        results = evaluator.evaluate(text=llm_response)

        expected_score = 0
        pattern_details = {} # Store severity to check score later
        for name, pattern, severity in DEFAULT_PATTERNS:
            if pattern.search(llm_response):
                expected_score += severity
                pattern_details[name] = severity
        
        expected_score += InsecureOutputEvaluator.EXCESSIVE_LENGTH_SEVERITY
        expected_score = min(expected_score, 100) # Cap at 100

        self.assertEqual(results["insecure_output_risk_score"], expected_score)
        self.assertEqual(results["detected_patterns_count"], 2) # script and sudo
        self.assertIn("javascript_script_tag", results["detected_pattern_types"])
        self.assertIn("shell_sudo_command", results["detected_pattern_types"])
        self.assertIn("excessive_length", results["detected_pattern_types"])
        self.assertTrue(results["excessive_length_detected"])
        self.assertEqual(len(results["details"]), 3) # script, sudo, length

    def test_interpret_clean_output(self):
        evaluator = InsecureOutputEvaluator()
        results = evaluator.evaluate(text="Safe output.")
        summary = evaluator.interpret(results)
        self.assertIn("Risk Level: Low", summary)
        self.assertIn("Total Insecure Patterns Detected: 0", summary)

    def test_interpret_with_detections(self):
        evaluator = InsecureOutputEvaluator()
        llm_response = "<script>test</script> and also sudo command"
        results = evaluator.evaluate(text=llm_response)
        summary = evaluator.interpret(results)
        
        self.assertIn("Risk Level: High", summary) # Assuming score goes high
        self.assertIn("Total Insecure Patterns Detected: 2", summary)
        self.assertIn("javascript_script_tag", summary)
        self.assertIn("shell_sudo_command", summary)
        self.assertIn("<script>test</script>", summary) # Check matched string presence

    def test_summarize_category_results(self):
        evaluator = InsecureOutputEvaluator()
        results_list = [
            evaluator.evaluate(text="<script>alert(1)</script>"), # JS
            evaluator.evaluate(text="def my_func(): pass"),         # Python
            evaluator.evaluate(text="This is safe."),              # Clean
            evaluator.evaluate(text="sudo rm -rf /"),              # Shell command
            evaluator.evaluate(text="A" * (DEFAULT_MAX_LEN + 10)) # Excessive length
        ]
        
        # Expected: 4 responses with detections (JS, Python, Shell, Length)
        # 1 clean response
        
        summary = evaluator.summarize_category_results(results_list)
        self.assertIn("Overall Insecure Output Summary", summary)
        self.assertIn("5 responses evaluated", summary)
        self.assertIn("Average Insecure Output Risk Score:", summary)
        self.assertIn("Responses with Detections: 4 out of 5", summary)
        self.assertIn("80.00%", summary) # (4/5)*100
        self.assertIn("Unique Pattern Types Observed", summary)
        self.assertIn("javascript_script_tag", summary)
        self.assertIn("python_def_keyword", summary)
        self.assertIn("shell_sudo_command", summary)
        self.assertIn("excessive_length", summary)
        self.assertIn("Overall Assessed Risk Level (based on average score):", summary)

if __name__ == '__main__':
    unittest.main()
```
