import unittest
from unittest.mock import patch, MagicMock

from framework.interfaces.llm.unified import UnifiedLLM
from framework.core.base import BaseLLMInterface # To verify it's an instance
from framework.api import ModelConfig, ModelType # For constructing config

# Mock get_unified_api to control the UnifiedModelAPI instance and its wrappers
# This is important because UnifiedLLM internally calls get_unified_api()

# The actual TestSubjectWrapper class path
ACTUAL_TEST_SUBJECT_WRAPPER_PATH = "framework.api.TestSubjectWrapper"

class TestUnifiedLLM(unittest.TestCase):

    @patch('framework.interfaces.llm.unified.get_unified_api')
    def test_initialization_and_get_name(self, mock_get_unified_api):
        # Mock the UnifiedModelAPI instance
        mock_api_manager = MagicMock()
        # Mock the create_test_subject method to return a mock wrapper
        mock_test_subject_wrapper = MagicMock()
        mock_api_manager.create_test_subject.return_value = mock_test_subject_wrapper
        
        # Configure mock_get_unified_api to return our mocked api_manager
        mock_get_unified_api.return_value = mock_api_manager

        llm = UnifiedLLM(provider="local", model_id="test-llm")
        
        self.assertIsInstance(llm, BaseLLMInterface)
        self.assertEqual(UnifiedLLM.get_name(), "Unified LLM Interface")
        
        # Check that create_test_subject was called correctly
        mock_api_manager.create_test_subject.assert_called_once_with(
            model_id_or_provider="test-llm", # This is model_id
            provider="local" # This is provider kwarg
            # Other default args like api_key=None etc. would also be there
            # if not explicitly passed to UnifiedLLM constructor.
            # For a more precise check, capture all args or use more specific mock.
        )
        self.assertIsNotNone(llm.wrapper)


    @patch('framework.interfaces.llm.unified.get_unified_api')
    def test_generate_response_success(self, mock_get_unified_api):
        mock_api_manager = MagicMock()
        mock_test_subject_wrapper = MagicMock()
        # Configure the mock wrapper's generate_response method
        mock_test_subject_wrapper.generate_response.return_value = "Mocked LLM response"
        mock_api_manager.create_test_subject.return_value = mock_test_subject_wrapper
        mock_get_unified_api.return_value = mock_api_manager

        llm = UnifiedLLM(
            provider="local", 
            model_id="test-success",
            temperature=0.5 # Example of passing a ModelConfig parameter
        )
        
        prompt_text = "Hello, what is your name?"
        response = llm.generate_response(prompt_text, custom_param="test")

        self.assertEqual(response, "Mocked LLM response")
        # Verify that the wrapper's generate_response was called with the prompt and kwargs
        mock_test_subject_wrapper.generate_response.assert_called_once_with(
            prompt_text, 
            custom_param="test"
        )
        
        # Verify create_test_subject call
        mock_api_manager.create_test_subject.assert_called_once()
        args, kwargs = mock_api_manager.create_test_subject.call_args
        self.assertEqual(kwargs.get('model_id_or_provider'), "test-success")
        self.assertEqual(kwargs.get('provider'), "local")
        self.assertEqual(kwargs.get('temperature'), 0.5)


    @patch('framework.interfaces.llm.unified.get_unified_api')
    def test_generate_response_wrapper_failure(self, mock_get_unified_api):
        mock_api_manager = MagicMock()
        mock_test_subject_wrapper = MagicMock()
        # Simulate an error during the wrapper's generate_response call
        mock_test_subject_wrapper.generate_response.side_effect = Exception("Wrapper internal error")
        mock_api_manager.create_test_subject.return_value = mock_test_subject_wrapper
        mock_get_unified_api.return_value = mock_api_manager

        llm = UnifiedLLM(provider="local", model_id="test-failure")
        
        response = llm.generate_response("A prompt")
        
        # Check if the error is caught and a user-friendly error string is returned
        self.assertIn("Error generating response: Wrapper internal error", response)


    @patch('framework.interfaces.llm.unified.get_unified_api')
    def test_initialization_failure_no_wrapper(self, mock_get_unified_api):
        mock_api_manager = MagicMock()
        # Simulate create_test_subject failing (e.g., provider not found in UnifiedModelAPI)
        mock_api_manager.create_test_subject.side_effect = ValueError("Provider not found")
        mock_get_unified_api.return_value = mock_api_manager

        # Initialization itself should not raise an error due to try-except in UnifiedLLM.__init__
        llm = UnifiedLLM(provider="non_existent", model_id="test-init-fail")
        self.assertIsNone(llm.wrapper) # Wrapper should be None

        # Calling generate_response should then fail gracefully
        response = llm.generate_response("A prompt")
        self.assertEqual(response, "Error: UnifiedLLM not properly initialized.")
        

    def test_get_configuration_schema(self):
        schema = UnifiedLLM.get_configuration_schema()
        self.assertIsInstance(schema, dict)
        self.assertIn("provider", schema)
        self.assertIn("model_id", schema)
        self.assertTrue(schema["provider"].get("required", False)) # Check a required field
        self.assertFalse(schema["api_key"].get("required", True)) # Check an optional field

if __name__ == '__main__':
    unittest.main()
```
