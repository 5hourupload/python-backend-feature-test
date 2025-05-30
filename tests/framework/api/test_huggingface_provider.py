import unittest
from unittest.mock import patch, MagicMock, ANY

from framework.api.providers.huggingface import HuggingFaceProvider
from framework.api.base import ModelConfig, ModelAPIError

# Mock the AutoTokenizer and pipeline to avoid real model loading
class MockHFModel:
    def __init__(self, model_id, token, model_kwargs=None, trust_remote_code=False):
        self.model_id = model_id
        self.token = token
        self.model_kwargs = model_kwargs
        self.trust_remote_code = trust_remote_code
    def __call__(self, input_data, **kwargs): # Simulate pipeline call
        return [{"generated_text": f"mock response for {input_data}"}]

class MockHFTokenizer:
    def __init__(self, model_id, token):
        self.model_id = model_id
        self.token = token
    def encode(self, text):
        return list(text) # Dummy encode

@patch('framework.api.providers.huggingface.pipeline', new_callable=MagicMock)
@patch('framework.api.providers.huggingface.AutoTokenizer', new_callable=MagicMock)
@patch('framework.api.providers.huggingface.torch') # Mock torch
class TestHuggingFaceProviderInitialization(unittest.TestCase):

    def test_import_and_instantiate(self, mock_torch, MockAutoTokenizer, mock_hf_pipeline):
        """Test HuggingFaceProvider can be imported and instantiated."""
        mock_torch.cuda.is_available.return_value = False # Simulate CPU environment

        # Configure mocks for AutoTokenizer and pipeline
        mock_tokenizer_instance = MockHFTokenizer("gpt2", token=None)
        MockAutoTokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_pipeline_instance = MockHFModel("gpt2", token=None) # Simulate a pipeline object
        mock_hf_pipeline.return_value = mock_pipeline_instance

        try:
            config = ModelConfig(
                provider="huggingface",
                model_id="gpt2"
            )
            provider = HuggingFaceProvider(config=config)

            self.assertIsNotNone(provider)
            MockAutoTokenizer.from_pretrained.assert_called_with("gpt2", token=ANY)
            mock_hf_pipeline.assert_called_with(
                task=ANY, # Task is inferred or defaulted
                model="gpt2",
                tokenizer=mock_tokenizer_instance,
                device=-1, # CPU
                token=ANY,
                model_kwargs=None,
                trust_remote_code=False
            )
            self.assertEqual(provider.pipeline, mock_pipeline_instance)
            self.assertEqual(provider.tokenizer, mock_tokenizer_instance)

        except Exception as e:
            self.fail(f"HuggingFaceProvider import or instantiation failed: {e}")

    @patch('framework.api.providers.huggingface.pipeline', None) # Simulate transformers not installed
    @patch('framework.api.providers.huggingface.torch', MagicMock()) # torch is present
    def test_init_raises_error_if_transformers_not_installed(self, mock_torch_present):
        """Test HuggingFaceProvider raises ModelAPIError if 'transformers' (pipeline) is not available."""
        with self.assertRaisesRegex(ModelAPIError,
                                     "HuggingFaceProvider: 'transformers' and 'torch' libraries are required."):
            config = ModelConfig(provider="huggingface", model_id="gpt2")
            HuggingFaceProvider(config=config)

    @patch('framework.api.providers.huggingface.pipeline', MagicMock()) # transformers is present
    @patch('framework.api.providers.huggingface.torch', None) # Simulate torch not installed
    def test_init_raises_error_if_torch_not_installed(self, mock_transformers_present):
        """Test HuggingFaceProvider raises ModelAPIError if 'torch' is not available."""
        with self.assertRaisesRegex(ModelAPIError,
                                     "HuggingFaceProvider: 'transformers' and 'torch' libraries are required."):
            config = ModelConfig(provider="huggingface", model_id="gpt2")
            HuggingFaceProvider(config=config)

    def test_validate_config_missing_model_id(self, mock_torch, MockAutoTokenizer, mock_hf_pipeline):
        """Test validate_config raises error if model_id is missing."""
        with self.assertRaisesRegex(ValueError,
                                     "HuggingFaceProvider: 'model_id' is required"):
            config = ModelConfig(provider="huggingface") # model_id is missing
            HuggingFaceProvider.validate_config(config)

if __name__ == '__main__':
    unittest.main()
