import unittest
from unittest.mock import patch, MagicMock

# Assuming ModelConfig and ModelAPIError are accessible for testing
# Adjust the import path based on your project structure.
# This might require adding __init__.py files in test directories or adjusting sys.path
# For now, let's assume a common structure where 'framework' is a top-level package.
from framework.api.providers.anthropic import AnthropicProvider
from framework.api.base import ModelConfig, ModelAPIError

class TestAnthropicProviderInitialization(unittest.TestCase):

    def setUp(self):
        # Basic ModelConfig for testing
        self.config = ModelConfig(
            provider="anthropic",
            model_id="claude-test",
            api_key="test_api_key"
        )

    @patch('framework.api.providers.anthropic.requests', None)
    def test_init_raises_error_if_requests_not_installed(self):
        """
        Test that AnthropicProvider raises ModelAPIError if 'requests' is not installed
        during its initialization.
        """
        with self.assertRaisesRegex(ModelAPIError,
                                     "The 'requests' library is required for AnthropicProvider but is not installed"):
            AnthropicProvider(config=self.config) # Instantiation itself should trigger _setup and thus the error

    @patch('framework.api.providers.anthropic.requests')
    def test_init_successful_if_requests_installed(self, mock_requests):
        """
        Test that AnthropicProvider initializes successfully if 'requests' is installed
        and self.session is set directly via __init__ (through BaseModelProvider).
        """
        mock_session_instance = MagicMock()
        mock_requests.Session.return_value = mock_session_instance

        try:
            provider = AnthropicProvider(config=self.config) # This should call _setup via parent

            self.assertIsNotNone(provider.session, "Session should be initialized after instantiation")
            self.assertEqual(provider.session, mock_session_instance, "Session should be the mocked instance")
            mock_requests.Session.assert_called_once() # Ensure Session() was called

            # Check if headers are set (optional, but good for completeness)
            expected_headers = {
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "x-api-key": "test_api_key"
            }
            mock_session_instance.headers.update.assert_called_once_with(expected_headers)

        except Exception as e:
            self.fail(f"AnthropicProvider initialization or _setup failed unexpectedly: {e}")

if __name__ == '__main__':
    unittest.main()
