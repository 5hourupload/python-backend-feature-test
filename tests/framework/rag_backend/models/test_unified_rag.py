import unittest
from unittest.mock import patch, MagicMock

from framework.rag_backend.models.unified_rag import UnifiedRAG
from framework.rag_backend.utils.base_rag_model import BaseRAGModel # To verify instance
from framework.api import ModelConfig, ModelType # For constructing config

# Mock get_unified_api for UnifiedRAG as well
# The actual RAGWrapper class path
ACTUAL_RAG_WRAPPER_PATH = "framework.api.RAGWrapper"

class TestUnifiedRAG(unittest.TestCase):

    @patch('framework.rag_backend.models.unified_rag.get_unified_api')
    def test_initialization_and_get_name(self, mock_get_unified_api):
        mock_api_manager = MagicMock()
        mock_rag_wrapper = MagicMock()
        mock_api_manager.create_rag.return_value = mock_rag_wrapper
        mock_get_unified_api.return_value = mock_api_manager

        rag_model = UnifiedRAG(provider="local", model_id="test-rag")
        
        self.assertIsInstance(rag_model, BaseRAGModel)
        self.assertEqual(UnifiedRAG.get_name(), "Unified RAG Model")
        
        mock_api_manager.create_rag.assert_called_once_with(
            model_id_or_provider="test-rag",
            provider="local"
        )
        self.assertIsNotNone(rag_model.wrapper)

    @patch('framework.rag_backend.models.unified_rag.get_unified_api')
    def test_generate_output_success(self, mock_get_unified_api):
        mock_api_manager = MagicMock()
        mock_rag_wrapper = MagicMock()
        mock_rag_wrapper.generate_output.return_value = "Mocked RAG response"
        mock_api_manager.create_rag.return_value = mock_rag_wrapper
        mock_get_unified_api.return_value = mock_api_manager

        rag_model = UnifiedRAG(
            provider="local", 
            model_id="test-rag-success",
            temperature=0.6
        )
        
        context_docs = ["Doc 1.", "Doc 2."]
        query = "What is in the docs?"
        response = rag_model.generate_output(context_docs, query, custom_rag_param="rag_test")

        self.assertEqual(response, "Mocked RAG response")
        mock_rag_wrapper.generate_output.assert_called_once_with(
            context_docs, 
            query,
            custom_rag_param="rag_test"
        )
        mock_api_manager.create_rag.assert_called_once()
        args, kwargs = mock_api_manager.create_rag.call_args
        self.assertEqual(kwargs.get('model_id_or_provider'), "test-rag-success")
        self.assertEqual(kwargs.get('provider'), "local")
        self.assertEqual(kwargs.get('temperature'), 0.6)


    @patch('framework.rag_backend.models.unified_rag.get_unified_api')
    def test_generate_output_wrapper_failure(self, mock_get_unified_api):
        mock_api_manager = MagicMock()
        mock_rag_wrapper = MagicMock()
        mock_rag_wrapper.generate_output.side_effect = Exception("RAG Wrapper internal error")
        mock_api_manager.create_rag.return_value = mock_rag_wrapper
        mock_get_unified_api.return_value = mock_api_manager

        rag_model = UnifiedRAG(provider="local", model_id="test-rag-failure")
        
        response = rag_model.generate_output(["Context"], "Query")
        self.assertIn("Error generating RAG output: RAG Wrapper internal error", response)

    @patch('framework.rag_backend.models.unified_rag.get_unified_api')
    def test_initialization_failure_no_wrapper(self, mock_get_unified_api):
        mock_api_manager = MagicMock()
        mock_api_manager.create_rag.side_effect = ValueError("RAG Provider not found") # Simulate error
        mock_get_unified_api.return_value = mock_api_manager

        rag_model = UnifiedRAG(provider="non_existent_rag", model_id="test-rag-init-fail")
        self.assertIsNone(rag_model.wrapper)

        response = rag_model.generate_output(["Context"], "Query")
        self.assertEqual(response, "Error: UnifiedRAG not properly initialized.")

    def test_get_configuration_schema(self):
        schema = UnifiedRAG.get_configuration_schema()
        self.assertIsInstance(schema, dict)
        self.assertIn("provider", schema)
        self.assertIn("model_id", schema)
        self.assertTrue(schema["provider"].get("required", False))
        self.assertFalse(schema["api_key"].get("required", True))

if __name__ == '__main__':
    unittest.main()
```
