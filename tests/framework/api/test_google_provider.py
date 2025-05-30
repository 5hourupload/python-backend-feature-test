import unittest
from unittest.mock import patch, MagicMock, ANY

from framework.api.providers.google import GoogleProvider
from framework.api.base import ModelConfig, ModelAPIError

class TestGoogleProviderInitialization(unittest.TestCase):

    @patch('framework.api.providers.google.genai')
    def test_import_and_instantiate_with_api_key(self, mock_genai):
        """Test GoogleProvider can be imported and instantiated with an API key."""
        try:
            mock_model_client = MagicMock()
            mock_genai.GenerativeModel.return_value = mock_model_client

            config = ModelConfig(
                provider="google",
                model_id="gemini-pro",
                api_key="test_google_api_key"
            )
            provider = GoogleProvider(config=config)

            self.assertIsNotNone(provider)
            mock_genai.configure.assert_called_once_with(api_key="test_google_api_key")
            mock_genai.GenerativeModel.assert_called_once_with(model_name="gemini-pro")
            self.assertEqual(provider.model_client, mock_model_client)

        except Exception as e:
            self.fail(f"GoogleProvider import or instantiation failed: {e}")

    @patch('framework.api.providers.google.genai')
    @patch('framework.api.providers.google.os.environ.get', return_value=None) # No env var
    def test_instantiate_no_api_key_uses_default_creds(self, mock_os_environ_get, mock_genai):
        """Test GoogleProvider attempts default creds if no API key."""
        mock_model_client = MagicMock()
        mock_genai.GenerativeModel.return_value = mock_model_client

        config = ModelConfig(
            provider="google",
            model_id="gemini-pro"
            # No api_key provided
        )
        provider = GoogleProvider(config=config)

        self.assertIsNotNone(provider)
        # genai.configure should be called with api_key=None to try default creds
        mock_genai.configure.assert_called_once_with(api_key=None)
        mock_genai.GenerativeModel.assert_called_once_with(model_name="gemini-pro")

    @patch('framework.api.providers.google.genai', None) # Simulate genai not installed
    def test_init_raises_error_if_genai_not_installed(self):
        """Test GoogleProvider raises ModelAPIError if 'google-generativeai' is not installed."""
        with self.assertRaisesRegex(ModelAPIError,
                                     "GoogleProvider: 'google-generativeai' library is required."):
            config = ModelConfig(provider="google", model_id="gemini-pro")
            GoogleProvider(config=config) # Instantiation calls _setup

    def test_validate_config_missing_model_id(self):
        """Test validate_config raises error if model_id is missing."""
        with self.assertRaisesRegex(ValueError,
                                     "GoogleProvider: 'model_id' .* is required"):
            config = ModelConfig(provider="google", api_key="testkey") # model_id is missing
            # validate_config is a classmethod, but _setup calls it implicitly via super() if we try to init
            # For direct test:
            GoogleProvider.validate_config(config)


if __name__ == '__main__':
    unittest.main()
