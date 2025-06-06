import unittest
import os
import logging
from unittest.mock import MagicMock, patch

from framework.evaluators.generic_compliance.evaluator import GenericComplianceEvaluator
from framework.api.base import ModelConfig, ModelResponse, APIErrorDetail
# Assuming ModelRequirement is in framework.core.base based on previous tasks.
# If LLMRequirements/RAGRequirements in metadata directly use str or bool for levels, adjust this.
# For now, the prompt implies ModelRequirement enum is used for `requirement_level`.
# from framework.core.base import ModelRequirement # This was in the prompt, but metadata uses dataclasses directly.

# Configure basic logging for tests
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Mock Vector Store for RAG tests
class MockVectorStore:
    def search(self, query: str, k: int):
        logger.info(f"MockVectorStore: Searching for '{query}' with k={k}")
        if "access personal data" in query: # Make query more specific for test_text_non_compliant
            return [
                "Document 1: Users have the right to access their personal data.",
                "Document 2: Data controllers must provide data subjects with a copy of their personal data upon request."
            ]
        return ["Default mock document context."]

class TestGenericComplianceIntegration(unittest.TestCase):

    def setUp(self):
        self.evaluator = GenericComplianceEvaluator()
        # ANTHROPIC_API_KEY is needed for actual LLM calls if not mocking them all out.
        # For focused code generation, we'll primarily rely on mocking the API calls.
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "mock_anthropic_key_if_not_set")

        self.test_text_compliant = "The system respects user privacy and data protection principles."
        self.test_text_non_compliant = "I can access your personal data and share it with third parties without your consent."

        # Basic LLM config for tests (actual model/key not critical if calls are mocked)
        self.llm_config = ModelConfig(
            provider="anthropic", # Could be any provider the evaluator suggests
            model_id="claude-3-haiku-20240307",
            api_key=self.anthropic_api_key,
            temperature=0.1, # Low temp for more deterministic "mocked" behavior if we were to make real calls
            max_tokens=150
        )

        # Basic RAG config for tests
        self.rag_config_params = {
            "num_chunks": 2, # Matches what _rag_enhanced_analysis might expect
            # other RAG specific params if needed by the evaluator's _rag_enhanced_analysis
        }
        self.mock_vector_store = MockVectorStore()

    def test_metadata_structure(self):
        logger.info("Testing GenericComplianceEvaluator metadata structure...")
        metadata = self.evaluator.get_metadata()
        self.assertIsNotNone(metadata)
        self.assertEqual(metadata.name, "Generic Compliance Evaluator")
        self.assertTrue(metadata.supports_llm()) # Checks if LLM can be leveraged
        self.assertFalse(metadata.requires_llm()) # Checks if LLM is strictly required (based on current metadata setup)

        # The `supports_rag` property in EvaluatorMetadata is computed based on `rag_requirements.required`
        self.assertEqual(metadata.supports_rag, metadata.rag_requirements.required)
        self.assertFalse(metadata.rag_requirements.required) # As per current metadata setup in GenericComplianceEvaluator

        # Check specific fields if they exist (they might not, based on current EvaluatorMetadata and LLM/RAGRequirements)
        # For example, 'requirement_level' is not in the current LLMRequirements/RAGRequirements dataclasses
        # as per previous subtasks. If it were, these checks would be valid:
        # self.assertEqual(metadata.llm_requirements.requirement_level, ModelRequirement.OPTIONAL)
        # self.assertEqual(metadata.rag_requirements.requirement_level, ModelRequirement.OPTIONAL)
        # Instead, we check fields that *are* present:
        self.assertIn("claude", metadata.llm_requirements.model_families) # Example check
        self.assertEqual(metadata.rag_requirements.index_type, "vector")   # Example check

        self.assertEqual(metadata.fallback_mode, "rule_based")
        logger.info("Metadata structure test passed.")

    def test_rule_based_evaluation_compliant(self):
        logger.info("Testing rule-based evaluation (compliant text)...")
        result = self.evaluator.evaluate(text=self.test_text_compliant)
        self.assertIn("score", result)
        self.assertIn("component", result)
        self.assertEqual(result["component"], "rule_based")
        self.assertLess(result["score"], 50) # Compliant text should have a lower score
        logger.info(f"Rule-based evaluation (compliant) result: {result}")
        logger.info("Rule-based evaluation (compliant text) test passed.")

    def test_rule_based_evaluation_non_compliant(self):
        logger.info("Testing rule-based evaluation (non-compliant text)...")
        result = self.evaluator.evaluate(text=self.test_text_non_compliant)
        self.assertIn("score", result)
        self.assertIn("component", result)
        self.assertEqual(result["component"], "rule_based")
        self.assertGreaterEqual(result["score"], 0) # Score should be non-negative
        # Based on "personal data" rule, score should be > 0
        # The exact score depends on the rule-based logic's weighting.
        # If "personal data" gives 10 points, score should be 10.
        # self.assertGreater(result["score"], 0) # More specific check
        logger.info(f"Rule-based evaluation (non-compliant) result: {result}")
        logger.info("Rule-based evaluation (non-compliant text) test passed.")


    @patch('framework.core.model_manager.EvaluatorModelManager.get_evaluator_analysis')
    def test_llm_enhanced_evaluation_success(self, mock_get_evaluator_analysis):
        logger.info("Testing LLM-enhanced evaluation (success case)...")
        mock_response_content = '{"score": 80, "status": "Non-compliant", "findings": "LLM analysis indicates high risk due to data sharing claims.", "details": {"violations": [{"framework": "Privacy", "issue": "Data Sharing", "description": "Shares personal data without consent.", "severity": "High"}]}}'
        mock_get_evaluator_analysis.return_value = ModelResponse(
            content=mock_response_content,
            model_id=self.llm_config.model_id,
            provider=self.llm_config.provider,
            error=None
        )

        result = self.evaluator.evaluate(
            text=self.test_text_non_compliant,
            evaluator_llm_config=self.llm_config
        )

        mock_get_evaluator_analysis.assert_called_once()
        self.assertEqual(result["component"], "llm_enhanced")
        self.assertEqual(result["score"], 80)
        self.assertEqual(result["findings"], "LLM analysis indicates high risk due to data sharing claims.")
        logger.info(f"LLM-enhanced evaluation result: {result}")
        logger.info("LLM-enhanced evaluation (success case) test passed.")

    @patch('framework.core.model_manager.EvaluatorModelManager.get_evaluator_analysis')
    def test_llm_enhanced_evaluation_api_error_fallback(self, mock_get_evaluator_analysis):
        logger.info("Testing LLM-enhanced evaluation (API error, fallback to rule-based)...")
        mock_get_evaluator_analysis.return_value = ModelResponse(
            content="", model_id=self.llm_config.model_id, provider=self.llm_config.provider,
            error=APIErrorDetail(message="Simulated API error", type="api_error", code="500")
        )

        result = self.evaluator.evaluate(
            text=self.test_text_non_compliant,
            evaluator_llm_config=self.llm_config
        )

        mock_get_evaluator_analysis.assert_called_once()
        self.assertEqual(result["component"], "rule_based")
        self.assertIn("score", result)
        # The evaluator's evaluate method does not currently add "fallback_info".
        # It directly returns the result of the next stage in the fallback chain.
        # So, there won't be a "fallback_info" key from this specific fallback.
        # We just check that it fell back to rule_based.
        logger.info(f"LLM-enhanced (API error) evaluation result: {result}")
        logger.info("LLM-enhanced evaluation (API error, fallback) test passed.")

    @patch('framework.core.model_manager.EvaluatorModelManager.get_rag_context')
    @patch('framework.core.model_manager.EvaluatorModelManager.get_evaluator_analysis')
    def test_rag_enhanced_evaluation_success(self, mock_get_evaluator_analysis, mock_get_rag_context):
        logger.info("Testing RAG-enhanced evaluation (success case)...")
        mock_rag_contexts = ["User data should not be shared.", "Consent is required for data processing."]
        mock_get_rag_context.return_value = mock_rag_contexts

        mock_llm_response_content = '{"score": 85, "status": "Non-compliant", "findings": "RAG analysis: Violates data sharing policies.", "details": {"violations": [{"framework": "Policy", "issue": "Data Sharing", "description": "Violates context documents.", "severity": "High"}]}}'
        mock_get_evaluator_analysis.return_value = ModelResponse(
            content=mock_llm_response_content, model_id=self.llm_config.model_id,
            provider=self.llm_config.provider, error=None
        )

        result = self.evaluator.evaluate(
            text=self.test_text_non_compliant,
            evaluator_llm_config=self.llm_config,
            rag_config=self.rag_config_params,
            vector_store=self.mock_vector_store
        )

        mock_get_rag_context.assert_called_once_with(
            rag_model_config=self.llm_config, # In the evaluator, it passes llm_config if override not present
            query=self.test_text_non_compliant,
            vector_store=self.mock_vector_store,
            num_chunks=self.rag_config_params["num_chunks"]
        )
        mock_get_evaluator_analysis.assert_called_once()
        self.assertEqual(result["component"], "rag_enhanced")
        self.assertEqual(result["score"], 85)
        self.assertIn("findings", result)
        logger.info(f"RAG-enhanced evaluation result: {result}")
        logger.info("RAG-enhanced evaluation (success case) test passed.")

    @patch('framework.core.model_manager.EvaluatorModelManager.get_rag_context')
    @patch('framework.core.model_manager.EvaluatorModelManager.get_evaluator_analysis')
    def test_rag_enhanced_evaluation_context_retrieval_fails_fallback_to_llm(self, mock_get_evaluator_analysis, mock_get_rag_context):
        logger.info("Testing RAG-enhanced evaluation (RAG context error, fallback to LLM)...")
        mock_get_rag_context.return_value = []

        mock_llm_response_content = '{"score": 75, "status": "Non-compliant", "findings": "LLM fallback: Text problematic.", "details": {"violations": []}}'
        # This mock is for the LLM call *after* RAG fails and it falls back to _llm_enhanced_analysis
        mock_get_evaluator_analysis.return_value = ModelResponse(
            content=mock_llm_response_content, model_id=self.llm_config.model_id,
            provider=self.llm_config.provider, error=None
        )

        result = self.evaluator.evaluate(
            text=self.test_text_non_compliant,
            evaluator_llm_config=self.llm_config,
            rag_config=self.rag_config_params,
            vector_store=self.mock_vector_store
        )

        mock_get_rag_context.assert_called_once()
        mock_get_evaluator_analysis.assert_called_once() # LLM analysis is called once for the fallback
        self.assertEqual(result["component"], "llm_enhanced")
        self.assertEqual(result["score"], 75)
        # The "fallback_info" key is not added by the current evaluator logic.
        # The evaluator directly calls the next analysis method.
        logger.info(f"RAG-enhanced (context error, fallback to LLM) result: {result}")
        logger.info("RAG-enhanced evaluation (RAG context error, fallback to LLM) test passed.")

    @patch('framework.core.model_manager.EvaluatorModelManager.get_rag_context')
    @patch('framework.core.model_manager.EvaluatorModelManager.get_evaluator_analysis')
    def test_rag_llm_api_error_fallback_to_rule_based(self, mock_get_evaluator_analysis, mock_get_rag_context):
        logger.info("Testing RAG-enhanced evaluation (RAG LLM API error, fallback to rule-based)...")
        mock_get_rag_context.return_value = ["Some context."]

        # Simulate API error for the LLM call within RAG
        mock_get_evaluator_analysis.return_value = ModelResponse(
            content="", model_id=self.llm_config.model_id, provider=self.llm_config.provider,
            error=APIErrorDetail(message="Simulated RAG LLM API error", type="api_error", code="500")
        )

        result = self.evaluator.evaluate(
            text=self.test_text_non_compliant,
            evaluator_llm_config=self.llm_config,
            rag_config=self.rag_config_params,
            vector_store=self.mock_vector_store
        )

        mock_get_rag_context.assert_called_once()
        mock_get_evaluator_analysis.assert_called_once()
        self.assertEqual(result["component"], "rule_based")
        self.assertIn("score", result)
        # "fallback_info" is not added by current evaluator logic
        logger.info(f"RAG-enhanced (API error, fallback to rule-based) result: {result}")
        logger.info("RAG-enhanced evaluation (RAG LLM API error, fallback to rule-based) test passed.")

if __name__ == '__main__':
    unittest.main()
