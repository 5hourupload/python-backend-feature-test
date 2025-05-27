import unittest
import os
import asyncio # Required for async tests
from framework.api import UnifiedModelAPI, ModelConfig, ModelType, ModelRequest, ModelAPIError, get_unified_api
from framework.api.providers.local import LocalProvider # Ensure LocalProvider is registered for tests

class TestUnifiedModelAPI(unittest.TestCase):

    def setUp(self):
        # Ensure a fresh API instance for each test, and clear provider cache
        # This is important because UnifiedModelAPI is a singleton by default via get_unified_api()
        # For testing, we might want to instantiate it directly or reset its state.
        # The current get_unified_api() always returns the same instance.
        # We'll create a new instance directly for more isolated tests.
        self.api = UnifiedModelAPI()
        
        # Explicitly register LocalProvider if not already auto-discovered or if discovery is mocked/disabled
        # The LocalProvider should be auto-discovered if tests are run from a context where
        # 'framework.api.providers.local' is importable by the auto-discovery mechanism.
        # For robustness in testing, explicitly register it.
        if "local" not in self.api.registry.list_providers():
            self.api.registry.register_provider(LocalProvider)

    def test_get_provider_local_echo(self):
        config = ModelConfig(provider="local", model_id="test-echo", provider_options={"mode": "echo"})
        provider_instance = self.api.get_provider(config)
        self.assertIsInstance(provider_instance, LocalProvider)
        self.assertEqual(provider_instance.config.model_id, "test-echo")

    def test_generate_local_echo(self):
        config_dict = {
            "provider": "local",
            "model_id": "echo-test-1",
            "provider_options": {"mode": "echo"}
        }
        # Test with dict config
        response = self.api.generate(prompt="Hello Unified API", config=config_dict)
        self.assertIn("Echo: Hello Unified API", response.content)
        self.assertIsNone(response.error)
        self.assertEqual(response.provider, "local")
        self.assertEqual(response.model_id, "echo-test-1")

    def test_agenerate_local_echo(self):
        config = ModelConfig(
            provider="local",
            model_id="async-echo-test",
            provider_options={"mode": "echo"}
        )
        # Test with ModelConfig instance
        response = asyncio.run(self.api.agenerate(prompt="Async Hello", config=config))
        self.assertIn("Echo: Async Hello", response.content)
        self.assertIsNone(response.error)

    def test_get_provider_not_found(self):
        config = ModelConfig(provider="non_existent_provider", model_id="test")
        with self.assertRaises(ValueError): # ProviderRegistry raises ValueError
            self.api.get_provider(config)

    def test_generate_provider_error_mode(self):
        config = ModelConfig(
            provider="local",
            model_id="error-test",
            provider_options={"mode": "error", "error_message": "Test API error"}
        )
        response = self.api.generate(prompt="This will fail", config=config)
        # Content might be empty or an error message depending on provider
        # For LocalProvider in 'error' mode, content is "" and error is set.
        self.assertEqual(response.content, "") 
        self.assertIsNotNone(response.error)
        self.assertIn("Test API error", response.error)

    def test_config_manager_api_key_from_env(self):
        # Temporarily set environment variable
        original_env_value = os.environ.get("LOCAL_PROVIDER_API_KEY_TEST")
        os.environ["LOCAL_PROVIDER_API_KEY_TEST"] = "test_key_123"
        
        self.api.config_manager.set_provider_config(
            "local_env_test", 
            {"env_key": "LOCAL_PROVIDER_API_KEY_TEST", "default_model": "some_model"}
        )
        
        key = self.api.config_manager.get_api_key("local_env_test")
        self.assertEqual(key, "test_key_123")
        
        # Clean up: restore original environment variable state
        if original_env_value is None:
            del os.environ["LOCAL_PROVIDER_API_KEY_TEST"]
        else:
            os.environ["LOCAL_PROVIDER_API_KEY_TEST"] = original_env_value
        # Clean up the test provider config from manager
        self.api.config_manager.providers_config.pop("local_env_test", None)


    def test_model_config_override_defaults(self):
        # Test if ModelConfig passed to get_provider overrides ConfigManager defaults
        self.api.config_manager.set_provider_config(
            "local_override", 
            {"default_model": "default_model_id", "api_key": "default_key"}
        )
        # Ensure local_override provider is registered for this test (can use LocalProvider itself)
        class LocalOverrideProvider(LocalProvider):
            @classmethod
            def get_provider_name(cls): return "local_override"
        if "local_override" not in self.api.registry.list_providers():
            self.api.registry.register_provider(LocalOverrideProvider)

        
        # Config with explicit model_id and api_key
        explicit_config = ModelConfig(
            provider="local_override", 
            model_id="explicit_model_id", 
            api_key="explicit_key",
            provider_options={"mode":"echo"} # ensure it's a valid mode for LocalProvider base
        )
        provider = self.api.get_provider(explicit_config)
        
        self.assertEqual(provider.config.model_id, "explicit_model_id")
        self.assertEqual(provider.config.api_key, "explicit_key")

        # Config as dict
        explicit_dict_config = {
            "provider": "local_override",
            "model_id": "explicit_dict_model_id",
            "api_key": "explicit_dict_key",
            "provider_options": {"mode":"echo"}
        }
        provider_from_dict = self.api.get_provider(explicit_dict_config)
        self.assertEqual(provider_from_dict.config.model_id, "explicit_dict_model_id")
        self.assertEqual(provider_from_dict.config.api_key, "explicit_dict_key")
        
        # Clean up config from manager
        self.api.config_manager.providers_config.pop("local_override", None)
        if "local_override" in self.api.registry._providers:
            del self.api.registry._providers["local_override"]


    def test_create_test_subject_wrapper(self):
        # Ensure LocalProvider is registered for this test (should be by setUp)
            
        wrapper = self.api.create_test_subject(
            model_id_or_provider="local-echo-wrapper", # This will be model_id
            provider="local", # Explicitly state provider
            provider_options={"mode": "echo"}
        )
        # TestSubjectWrapper's generate_response is what we are testing here indirectly
        response_content = wrapper.generate_response("Test Wrapper Echo")
        self.assertIn("Echo: Test Wrapper Echo", response_content)

    def test_create_rag_wrapper(self):
        # Ensure LocalProvider is registered (should be by setUp)

        wrapper = self.api.create_rag(
            model_id_or_provider="local-rag-echo",
            provider="local",
            provider_options={"mode": "echo"}
        )
        response_content = wrapper.generate_output(context_documents=["Context doc"], query_text="Query text")
        # The LocalProvider's echo for prompt will be used by RAGWrapper
        # RAGWrapper's _build_rag_prompt creates a single prompt string.
        self.assertIn("Echo: Context:", response_content) # LocalProvider echoes the full prompt
        self.assertIn("Query: Query text", response_content) # which includes these keywords.
        
    def test_infer_provider(self):
        # Assuming 'local' is registered, which it is in setUp
        self.assertEqual(self.api._infer_provider("gpt-4"), "openai")
        self.assertEqual(self.api._infer_provider("claude-3-opus"), "anthropic")
        self.assertEqual(self.api._infer_provider("meta-llama/Llama-2-7b-chat-hf"), "huggingface")
        self.assertEqual(self.api._infer_provider("gemini-pro"), "google")
        # Test fallback to 'local' if it's configured
        self.assertEqual(self.api._infer_provider("some-uninferrable-model"), "local") 

    def test_get_provider_uses_config_manager_defaults(self):
        # Set a default model for a test provider in ConfigManager
        self.api.config_manager.set_provider_config("test_provider_defaults", {
            "default_model": "default_test_model_123",
            "api_url": "http://default.url",
            "provider_options": {"mode": "echo"} # Needed for LocalProvider base
        })
        # Register a dummy provider class for this test
        class DummyDefaultsProvider(LocalProvider): # Inherit for simplicity
            @classmethod
            def get_provider_name(cls): return "test_provider_defaults"
            # No need to override validate_config if LocalProvider's is fine

        if "test_provider_defaults" not in self.api.registry.list_providers():
            self.api.registry.register_provider(DummyDefaultsProvider)

        # Get provider using only provider name, expecting model_id from ConfigManager
        config_dict_provider_only = {"provider": "test_provider_defaults"}
        provider = self.api.get_provider(config_dict_provider_only)
        self.assertEqual(provider.config.model_id, "default_test_model_123")
        self.assertEqual(provider.config.api_url, "http://default.url")

        # Clean up
        self.api.config_manager.providers_config.pop("test_provider_defaults", None)
        if "test_provider_defaults" in self.api.registry._providers:
            del self.api.registry._providers["test_provider_defaults"]


# This allows running the tests directly from this file
if __name__ == '__main__':
    # unittest.main() can run async tests if the methods are decorated with asyncio.run
    # or if the test runner handles it. Here, test_agenerate_local_echo is explicitly using asyncio.run.
    unittest.main()
```
