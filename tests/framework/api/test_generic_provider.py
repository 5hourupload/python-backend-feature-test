import unittest
from unittest.mock import patch, MagicMock

from framework.api.providers.generic import GenericRestProvider
from framework.api.base import ModelConfig, ModelAPIError

class TestGenericRestProviderInitialization(unittest.TestCase):

    def test_import_and_instantiate(self):
        """Test that GenericRestProvider can be imported and instantiated."""
        try:
            # Basic ModelConfig for instantiation
            config = ModelConfig(
                provider="generic_rest",
                model_id="test-generic-model",
                api_url="http://fakeapi.com/generate"
            )

            # Mock requests.Session to prevent actual network calls during _setup
            with patch('requests.Session') as mock_session:
                mock_session_instance = MagicMock()
                mock_session.return_value = mock_session_instance

                provider = GenericRestProvider(config=config)
                self.assertIsNotNone(provider)
                self.assertEqual(provider.config.api_url, "http://fakeapi.com/generate")
                # _setup should have been called by BaseModelProvider's __init__
                mock_session.assert_called_once()
                mock_session_instance.headers.update.assert_called()
                self.assertIsNotNone(provider.session)

        except Exception as e:
            self.fail(f"GenericRestProvider import or instantiation failed: {e}")

    def test_init_missing_api_url(self):
        """Test GenericRestProvider raises error if api_url is missing."""
        with self.assertRaisesRegex(ModelAPIError, "GenericRestProvider: 'api_url' must be specified in ModelConfig."):
            config = ModelConfig(
                provider="generic_rest",
                model_id="test-generic-model"
                # api_url is missing
            )
            # Instantiation should call _setup which performs this check
            GenericRestProvider(config=config)

if __name__ == '__main__':
    unittest.main()
