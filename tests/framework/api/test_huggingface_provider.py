import unittest
from unittest.mock import patch, MagicMock

from framework.api.providers.huggingface import HuggingFaceProvider
from framework.api.base import ModelConfig, ModelRequest, ModelResponse, ModelAPIError

# Ensure transformers and torch are importable or gracefully handled if not installed
# This might require adding to the try-except import block in HuggingFaceProvider
# or ensuring the test environment has them. For tests, usually, we assume they are.
try:
    from transformers import pipeline as hf_pipeline # Alias to avoid conflict
except ImportError:
    hf_pipeline = None


class TestHuggingFaceProvider(unittest.TestCase):

    def setUp(self):
        self.model_id = "test-model/test-variant"
        self.base_config = ModelConfig(
            provider="huggingface",
            model_id=self.model_id,
            provider_options={"device": "cpu"} # Ensure CPU for tests
        )
        # Mock successful pipeline call by default for some tests
        self.mock_pipeline_instance = MagicMock()
        # self.mock_pipeline_instance.return_value = [{"generated_text": "mocked response"}]
        # The actual pipeline call returns a list of dicts, or a list of lists of dicts,
        # or a string, depending on the task and pipeline type.
        # For a standard text-generation pipeline, it's typically List[Dict[str, str]]
        # For example: [{'generated_text': 'Mocked output text'}]
        self.mock_pipeline_instance.return_value = [{'generated_text': "mocked response"}]


        self.mock_tokenizer_instance = MagicMock()
        self.mock_tokenizer_instance.encode.return_value = [1, 2, 3]


    @patch('framework.api.providers.huggingface.torch', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.AutoTokenizer', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.pipeline', new_callable=MagicMock)
    def test_successful_initialization_and_generation(self, mock_hf_pipeline_module, mock_auto_tokenizer_module, mock_torch_module):
        # Configure mocks
        # The mock_hf_pipeline_module is now the mock for the 'pipeline' function itself
        # The mock_auto_tokenizer_module is now the mock for the 'AutoTokenizer' class itself
        mock_hf_pipeline_module.return_value = self.mock_pipeline_instance
        mock_auto_tokenizer_module.from_pretrained.return_value = self.mock_tokenizer_instance

        # Initialize provider
        provider = HuggingFaceProvider(self.base_config)
        self.assertIsNotNone(provider.pipeline, "Pipeline should be initialized.")
        self.assertEqual(provider.pipeline, self.mock_pipeline_instance)
        self.assertIsNotNone(provider.tokenizer, "Tokenizer should be initialized.")

        # Test generation
        request = ModelRequest(prompt="Hello")
        response = provider.generate(request)

        self.assertIsInstance(response, ModelResponse)
        self.assertEqual(response.content, "mocked response")
        self.assertIsNone(response.error)
        mock_hf_pipeline_module.assert_called_once()
        # Default max_tokens for ModelConfig is 1000.
        # The HuggingFaceProvider uses "max_new_tokens" for text-generation by default.
        self.mock_pipeline_instance.assert_called_with("Hello", max_new_tokens=1000)

    @patch('framework.api.providers.huggingface.torch', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.AutoTokenizer', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.pipeline', new_callable=MagicMock)
    def test_pipeline_creation_returns_none(self, mock_hf_pipeline_module, mock_auto_tokenizer_module, mock_torch_module):
        # Configure mocks
        mock_hf_pipeline_module.return_value = None # Critical part of this test
        mock_auto_tokenizer_module.from_pretrained.return_value = self.mock_tokenizer_instance

        # Expect ModelAPIError due to the fix
        # The default task is 'text-generation' if not specified in provider_options
        expected_task = self.base_config.provider_options.get("task", "text-generation")
        with self.assertRaisesRegex(ModelAPIError, f"Pipeline creation failed as 'pipeline\(\)' returned None for model {self.model_id}, task {expected_task}."):
            HuggingFaceProvider(self.base_config)

        mock_hf_pipeline_module.assert_called_once() # Ensure pipeline was attempted

    @patch('framework.api.providers.huggingface.torch', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.AutoTokenizer', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.pipeline', new_callable=MagicMock)
    def test_pipeline_creation_raises_other_exception(self, mock_hf_pipeline_module, mock_auto_tokenizer_module, mock_torch_module):
        # Configure mocks
        mock_hf_pipeline_module.side_effect = RuntimeError("HF pipeline internal error")
        mock_auto_tokenizer_module.from_pretrained.return_value = self.mock_tokenizer_instance

        # Expect ModelAPIError wrapping the original error
        with self.assertRaisesRegex(ModelAPIError, f"Failed to load model '{self.model_id}'. Error: HF pipeline internal error"):
            HuggingFaceProvider(self.base_config)

        mock_hf_pipeline_module.assert_called_once()

    @patch('framework.api.providers.huggingface.torch', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.AutoTokenizer', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.pipeline', new_callable=MagicMock)
    def test_tokenizer_fails_to_load(self, mock_hf_pipeline_module, mock_auto_tokenizer_module, mock_torch_module):
        # Configure mocks
        mock_hf_pipeline_module.return_value = self.mock_pipeline_instance
        mock_auto_tokenizer_module.from_pretrained.side_effect = RuntimeError("Tokenizer load failed")

        provider = HuggingFaceProvider(self.base_config)
        self.assertIsNotNone(provider.pipeline, "Pipeline should still be initialized.")
        self.assertIsNone(provider.tokenizer, "Tokenizer should be None due to load failure.")

        # Generation should still work, but token counting might be affected (tested separately if needed)
        request = ModelRequest(prompt="Test prompt")
        response = provider.generate(request)
        self.assertEqual(response.content, "mocked response")
        self.assertIsNone(response.error)

        # Check that the pipeline was called with the model_id as tokenizer
        # when self.tokenizer is None
        mock_hf_pipeline_module.assert_called_with(
            task=provider.task,
            model=self.model_id,
            tokenizer=self.model_id, # This is key for this test
            device=-1, # cpu
            token=None,
            model_kwargs=None,
            trust_remote_code=False
        )
        self.mock_pipeline_instance.assert_called_with("Test prompt", max_new_tokens=1000)


    @patch('framework.api.providers.huggingface.torch', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.AutoTokenizer', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.pipeline', new_callable=MagicMock)
    def test_task_inference_text2text_generation(self, mock_hf_pipeline_module, mock_auto_tokenizer_module, mock_torch_module):
        mock_hf_pipeline_module.return_value = self.mock_pipeline_instance
        mock_auto_tokenizer_module.from_pretrained.return_value = self.mock_tokenizer_instance

        config_t5 = ModelConfig(
            provider="huggingface",
            model_id="t5-small", # A model name that triggers text2text-generation
            provider_options={"device": "cpu"}
        )
        provider = HuggingFaceProvider(config_t5)
        self.assertEqual(provider.task, "text2text-generation")

        # Verify pipeline was called with the inferred task
        mock_hf_pipeline_module.assert_called_with(
            task="text2text-generation",
            model="t5-small",
            tokenizer=self.mock_tokenizer_instance,
            device=-1,
            token=None,
            model_kwargs=None,
            trust_remote_code=False
        )

    @patch('framework.api.providers.huggingface.torch', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.AutoTokenizer', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.pipeline', new_callable=MagicMock)
    def test_device_selection_gpu(self, mock_hf_pipeline_module, mock_auto_tokenizer_module, mock_torch_module):
        mock_hf_pipeline_module.return_value = self.mock_pipeline_instance
        mock_auto_tokenizer_module.from_pretrained.return_value = self.mock_tokenizer_instance
        mock_torch_module.cuda.is_available.return_value = True # Simulate GPU available

        config_gpu = ModelConfig(
            provider="huggingface",
            model_id=self.model_id,
            provider_options={"device": "gpu"}
        )
        provider = HuggingFaceProvider(config_gpu)
        self.assertIsNotNone(provider)
        mock_torch_module.cuda.is_available.assert_called()
        # Check that pipeline was called with device 0 (first GPU)
        # Provider task will be 'text-generation' by default for self.model_id
        mock_hf_pipeline_module.assert_called_with(
            task="text-generation", model=self.model_id, tokenizer=self.mock_tokenizer_instance,
            device=0, token=None, model_kwargs=None, trust_remote_code=False
        )

    @patch('framework.api.providers.huggingface.torch', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.AutoTokenizer', new_callable=MagicMock)
    @patch('framework.api.providers.huggingface.pipeline', new_callable=MagicMock)
    def test_device_selection_specific_gpu_unavailable(self, mock_hf_pipeline_module, mock_auto_tokenizer_module, mock_torch_module):
        mock_hf_pipeline_module.return_value = self.mock_pipeline_instance
        mock_auto_tokenizer_module.from_pretrained.return_value = self.mock_tokenizer_instance
        mock_torch_module.cuda.is_available.return_value = False # Simulate GPU *not* available

        config_gpu = ModelConfig(
            provider="huggingface",
            model_id=self.model_id,
            provider_options={"device": "1"} # Specific GPU, but cuda not available
        )
        provider = HuggingFaceProvider(config_gpu)
        self.assertIsNotNone(provider)
        mock_torch_module.cuda.is_available.assert_called()
        # Check that pipeline was called with device -1 (CPU) due to unavailability
        # Provider task will be 'text-generation' by default for self.model_id
        mock_hf_pipeline_module.assert_called_with(
            task="text-generation", model=self.model_id, tokenizer=self.mock_tokenizer_instance,
            device=-1, token=None, model_kwargs=None, trust_remote_code=False
        )

if __name__ == '__main__':
    unittest.main()
