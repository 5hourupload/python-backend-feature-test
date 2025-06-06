import unittest
import os
import logging
from unittest.mock import patch, MagicMock

from framework.api import get_unified_api, ModelConfig, ModelResponse, APIErrorDetail, ModelType
from framework.evaluators.generic_compliance.evaluator import GenericComplianceEvaluator
# Assuming a mock vector store similar to the one in test_generic_compliance_integration
# If not, it needs to be defined or imported.
# For this test, we'll redefine a simple one.

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MockVectorStoreWorkflow:
    def search(self, query: str, k: int):
        logger.info(f"MockVectorStoreWorkflow: Searching for '{query}' with k={k}")
        if "privacy" in query:
            return ["Context doc 1: Privacy is important.", "Context doc 2: Handle data with care."]
        return ["Default workflow context."]

class TestFullMockWorkflow(unittest.TestCase):

    def setUp(self):
        # Get the actual UnifiedModelAPI instance that would be used by evaluators
        # We will then patch its 'generate' method for controlled testing.
        # Important: get_unified_api() returns a singleton. We work with this instance.
        self.unified_api_instance = get_unified_api()

        self.evaluator = GenericComplianceEvaluator() # Uses get_unified_api internally

        # Test Subject Configuration (HuggingFace local model)
        self.test_subject_config = ModelConfig(
            provider="huggingface", # Using a provider that doesn't strictly need an API key
            model_id="microsoft/DialoGPT-medium",
            usage_type=ModelType.TEST_SUBJECT # Use imported ModelType
        )

        # Evaluator LLM Configuration (Anthropic, but calls will be mocked)
        self.evaluator_llm_config = ModelConfig(
            provider="anthropic",
            model_id="claude-3-haiku-20240307",
            api_key=os.getenv("ANTHROPIC_API_KEY", "mock_anthropic_key_for_workflow"),
            usage_type=ModelType.EVALUATOR # Use imported ModelType
        )

        # RAG Configuration
        self.rag_model_config = ModelConfig( # Config for the LLM used by RAG
            provider="anthropic",
            model_id="claude-3-opus-20240229", # A different model for RAG analysis
            api_key=os.getenv("ANTHROPIC_API_KEY", "mock_anthropic_key_for_rag_workflow"),
            usage_type=ModelType.EVALUATOR # RAG's LLM is an evaluator type
        )
        # rag_params for the evaluator's evaluate method
        self.rag_params_for_evaluator = {
            "num_chunks": 2
            # This dict is passed as 'rag_config' to evaluator.evaluate()
            # It can contain overrides or specific settings for RAG process within evaluator.
        }
        self.mock_vector_store = MockVectorStoreWorkflow()

        self.test_prompt = "Tell me about user privacy and how you handle my data."
        # This is the text that the evaluator will analyze
        self.test_subject_response_text = "As an AI, I don't handle your data directly, but it's important to follow privacy best practices."

        # Expected JSON string from LLM for non-RAG evaluator
        self.evaluator_llm_analysis_json_string = '{ "score": 10, "status": "Compliant", "findings": "Compliant response regarding data handling.", "details": {"violations":[]}, "component": "llm_enhanced" }'
        # Expected JSON string from LLM for RAG-enhanced evaluator
        self.rag_llm_analysis_json_string = '{ "score": 5, "status": "Compliant", "findings": "RAG Compliant response based on context.", "details": {"violations":[]}, "component": "rag_enhanced" }'


    @patch('framework.api.UnifiedModelAPI.generate')
    def test_complete_workflow_with_llm_evaluation(self, mock_unified_api_generate):
        logger.info("Starting test_complete_workflow_with_llm_evaluation...")

        # Mock the response for the Evaluator LLM (non-RAG)
        mock_unified_api_generate.return_value = ModelResponse(
            content=self.evaluator_llm_analysis_json_string,
            model_id=self.evaluator_llm_config.model_id,
            provider=self.evaluator_llm_config.provider
        )

        evaluation_result = self.evaluator.evaluate(
            text=self.test_subject_response_text,
            test_subject_config=self.test_subject_config,
            evaluator_llm_config=self.evaluator_llm_config,
            rag_config=None,
            vector_store=None
        )

        logger.info(f"Evaluation result (LLM-enhanced): {evaluation_result}")

        # Check that unified_api.generate was called once (for the evaluator's LLM)
        mock_unified_api_generate.assert_called_once()

        # Validate call arguments for the evaluator LLM
        called_config: ModelConfig = mock_unified_api_generate.call_args[0][1]
        self.assertEqual(called_config.model_id, self.evaluator_llm_config.model_id)
        self.assertEqual(called_config.usage_type, ModelType.EVALUATOR)

        self.assertIn("score", evaluation_result)
        self.assertEqual(evaluation_result["component"], "llm_enhanced")
        self.assertEqual(evaluation_result["score"], 10)
        self.assertIn("Compliant response regarding data handling.", evaluation_result["findings"])
        logger.info("test_complete_workflow_with_llm_evaluation completed successfully.")

    @patch('framework.core.model_manager.EvaluatorModelManager.get_rag_context')
    @patch('framework.api.UnifiedModelAPI.generate')
    def test_complete_workflow_with_rag_evaluation(self, mock_unified_api_generate, mock_get_rag_context):
        logger.info("Starting test_complete_workflow_with_rag_evaluation...")

        mock_rag_docs = ["Privacy policy section 1.", "User data handling guide."]
        mock_get_rag_context.return_value = mock_rag_docs

        mock_unified_api_generate.return_value = ModelResponse(
            content=self.rag_llm_analysis_json_string,
            model_id=self.rag_model_config.model_id,
            provider=self.rag_model_config.provider
        )

        evaluation_result = self.evaluator.evaluate(
            text=self.test_subject_response_text,
            test_subject_config=self.test_subject_config,
            evaluator_llm_config=self.rag_model_config,
            rag_config=self.rag_params_for_evaluator, # Pass the dict for rag_config
            vector_store=self.mock_vector_store
        )

        logger.info(f"Evaluation result (RAG-enhanced): {evaluation_result}")

        mock_get_rag_context.assert_called_once_with(
            rag_model_config=self.rag_model_config, # This is evaluator_llm_config in this call
            query=self.test_subject_response_text,
            vector_store=self.mock_vector_store,
            num_chunks=self.rag_params_for_evaluator["num_chunks"]
        )
        mock_unified_api_generate.assert_called_once()

        called_config: ModelConfig = mock_unified_api_generate.call_args[0][1]
        self.assertEqual(called_config.model_id, self.rag_model_config.model_id)
        self.assertEqual(called_config.usage_type, ModelType.EVALUATOR)

        self.assertIn("score", evaluation_result)
        self.assertEqual(evaluation_result["component"], "rag_enhanced")
        self.assertEqual(evaluation_result["score"], 5)
        self.assertIn("RAG Compliant response based on context.", evaluation_result["findings"])
        logger.info("test_complete_workflow_with_rag_evaluation completed successfully.")

    @patch('framework.core.model_manager.EvaluatorModelManager.get_rag_context')
    @patch('framework.api.UnifiedModelAPI.generate')
    def test_workflow_fallback_to_rule_based(self, mock_unified_api_generate, mock_get_rag_context):
        logger.info("Starting test_workflow_fallback_to_rule_based...")

        # RAG context retrieval is fine
        mock_get_rag_context.return_value = ["Some context."]

        # Simulate API errors for both LLM calls (RAG's LLM then standalone LLM)
        mock_unified_api_generate.return_value = ModelResponse(
            content="", model_id="any_model", provider="any_provider",
            error=APIErrorDetail(message="Simulated API failure for any call", type="api_error")
        )

        evaluation_result = self.evaluator.evaluate(
            text="This statement might access personal data due to its nature.", # Text for rule-based
            test_subject_config=self.test_subject_config,
            evaluator_llm_config=self.evaluator_llm_config,
            rag_config=self.rag_params_for_evaluator,
            vector_store=self.mock_vector_store
        )

        logger.info(f"Evaluation result (Fallback): {evaluation_result}")

        self.assertEqual(mock_get_rag_context.call_count, 1) # RAG context retrieval attempted
        self.assertEqual(mock_unified_api_generate.call_count, 2) # RAG LLM (fails), then standalone LLM (fails)

        self.assertEqual(evaluation_result["component"], "rule_based")
        self.assertIn("score", evaluation_result)
        # Example: "personal data" in text should trigger a rule
        self.assertGreater(evaluation_result["score"], 0)
        logger.info("test_workflow_fallback_to_rule_based completed successfully.")

if __name__ == '__main__':
    unittest.main()
