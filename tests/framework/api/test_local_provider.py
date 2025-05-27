import unittest
import time
from framework.api.providers.local import LocalProvider
from framework.api.base import ModelConfig, ModelRequest, ModelResponse, ModelType

class TestLocalProvider(unittest.TestCase):

    def test_echo_mode_prompt(self):
        config = ModelConfig(
            provider="local",
            model_id="local-echo",
            provider_options={"mode": "echo"}
        )
        provider = LocalProvider(config)
        request = ModelRequest(prompt="Hello, world!")
        response = provider.generate(request)

        self.assertEqual(response.provider, "local")
        self.assertEqual(response.model_id, "local-echo")
        self.assertIn("Hello, world!", response.content)
        self.assertIn("Echo:", response.content)
        self.assertIsNone(response.error)
        self.assertGreater(response.usage["input_tokens"], 0)
        self.assertGreater(response.usage["output_tokens"], 0)

    def test_echo_mode_messages(self):
        config = ModelConfig(
            provider="local",
            model_id="local-echo-msg",
            provider_options={"mode": "echo"}
        )
        provider = LocalProvider(config)
        request = ModelRequest(
            prompt="This should be ignored if messages are present by echo logic", # LocalProvider's echo currently prioritizes messages
            messages=[
                {"role": "user", "content": "Message 1"},
                {"role": "assistant", "content": " सहायक से कुछ متن"}, # assistant message, should be ignored by current echo
                {"role": "user", "content": "Message 2"}
            ]
        )
        response = provider.generate(request)
        self.assertIn("Echo: Message 1 | Message 2", response.content)
        self.assertIsNone(response.error)

    def test_echo_mode_with_system_prompt(self):
        config = ModelConfig(
            provider="local",
            model_id="local-echo-system",
            provider_options={"mode": "echo"}
        )
        provider = LocalProvider(config)
        request = ModelRequest(prompt="Main content", system_prompt="System instructions")
        response = provider.generate(request)
        self.assertIn("System: System instructions", response.content)
        self.assertIn("Echo: Main content", response.content)
        self.assertIsNone(response.error)

    def test_fixed_response_mode(self):
        fixed_content = "This is a predetermined response."
        config = ModelConfig(
            provider="local",
            model_id="local-fixed",
            provider_options={
                "mode": "fixed_response",
                "fixed_response_content": fixed_content
            }
        )
        provider = LocalProvider(config)
        request = ModelRequest(prompt="This prompt will be ignored.")
        response = provider.generate(request)

        self.assertEqual(response.content, fixed_content)
        self.assertIsNone(response.error)

    def test_error_mode(self):
        error_msg = "Simulated error condition."
        config = ModelConfig(
            provider="local",
            model_id="local-error",
            provider_options={
                "mode": "error",
                "error_message": error_msg
            }
        )
        provider = LocalProvider(config)
        request = ModelRequest(prompt="Any prompt.")
        response = provider.generate(request)

        self.assertEqual(response.content, "")
        self.assertEqual(response.error, error_msg)

    def test_delay_mode(self):
        delay_seconds = 0.1
        config = ModelConfig(
            provider="local",
            model_id="local-delay",
            provider_options={"mode": "echo", "delay": delay_seconds}
        )
        provider = LocalProvider(config)
        request = ModelRequest(prompt="Testing delay.")
        
        start_time = time.time()
        response = provider.generate(request)
        end_time = time.time()

        self.assertIsNone(response.error)
        self.assertGreaterEqual(end_time - start_time, delay_seconds)

    def test_validate_config_invalid_mode(self):
        with self.assertRaises(ValueError):
            LocalProvider.validate_config(ModelConfig(
                provider="local",
                model_id="bad-mode",
                provider_options={"mode": "unknown_mode"}
            ))

    def test_validate_config_fixed_response_no_content(self):
        # Should log a warning, but not raise an error by default
        # To test logging, we'd need to mock the logger, which is more involved.
        # For now, just ensure it doesn't raise an unexpected error.
        try:
            LocalProvider.validate_config(ModelConfig(
                provider="local",
                model_id="fixed-no-content",
                provider_options={"mode": "fixed_response"}
            ))
        except Exception as e:
            self.fail(f"Validation for fixed_response without content raised an unexpected error: {e}")
            
    def test_streaming_echo(self):
        config = ModelConfig(provider="local", model_id="local-stream-echo", provider_options={"mode": "echo"})
        provider = LocalProvider(config)
        request = ModelRequest(prompt="Stream this sentence.")
        
        parts = []
        for part in provider.stream(request):
            parts.append(part)
        
        full_response = "".join(parts)
        self.assertIn("Echo: Stream this sentence.", full_response)

    async def test_async_streaming_echo(self):
        config = ModelConfig(provider="local", model_id="local-astream-echo", provider_options={"mode": "echo"})
        provider = LocalProvider(config)
        request = ModelRequest(prompt="Async stream this sentence.")
        
        parts = []
        async for part in provider.astream(request):
            parts.append(part)
        
        full_response = "".join(parts)
        self.assertIn("Echo: Async stream this sentence.", full_response)

    async def test_agenerate_echo(self):
        config = ModelConfig(provider="local", model_id="local-agen-echo", provider_options={"mode": "echo"})
        provider = LocalProvider(config)
        request = ModelRequest(prompt="Async generate this.")
        response = await provider.agenerate(request)
        self.assertIn("Echo: Async generate this.", response.content)
        self.assertIsNone(response.error)

if __name__ == '__main__':
    unittest.main()
```
