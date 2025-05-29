import os
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

class ConfigManager:
    """Centralized configuration management for API providers."""

    def __init__(self):
        # Default configurations can be extended or loaded from a file/env
        self.providers_config: Dict[str, Dict[str, Any]] = {
            "openai": {
                "env_key": "OPENAI_API_KEY",
                "default_model": "gpt-4", # Example, can be changed
                "api_url": "https://api.openai.com/v1"
            },
            "anthropic": {
                "env_key": "ANTHROPIC_API_KEY",
                "default_model": "claude-3-sonnet-20240229", # Example
                "api_url": "https://api.anthropic.com/v1/messages"
            },
            "huggingface": {
                # HuggingFace might not always need an API key if local or using specific libraries
                "env_key": "HF_TOKEN", # For authenticated access to private models or higher rate limits
                "default_model": "meta-llama/Llama-2-7b-chat-hf", # Example
                "api_url": None # Or specific inference endpoint
            },
            "google": {
                "env_key": "GOOGLE_API_KEY", # Or path to service account key
                "default_model": "gemini-pro", # Example
                "api_url": None # Varies by specific Google AI service
            },
            "local": { # For local or mock providers
                "env_key": None,
                "default_model": "local-mock-model",
                "api_url": None
            }
            # More providers can be added here
        }
        logger.info("ConfigManager initialized with default provider configurations.")

    def get_provider_config(self, provider_name: str) -> Optional[Dict[str, Any]]:
        """Get raw configuration for a specific provider."""
        return self.providers_config.get(provider_name)

    def get_api_key(self, provider_name: str) -> Optional[str]:
        """Get API key for a provider, typically from environment variables."""
        config = self.get_provider_config(provider_name)
        if config and config.get("env_key"):
            api_key = os.environ.get(config["env_key"])
            if not api_key:
                logger.warning(
                    f"API key environment variable {config['env_key']} for provider '{provider_name}' not set or not found in the current environment."
                )
            return api_key
        elif config: # Provider exists but no env_key specified
            logger.info(f"No API key environment variable specified for provider '{provider_name}'.")
            return None
        else:
            logger.warning(f"No configuration found for provider '{provider_name}'.")
            return None

    def get_default_model(self, provider_name: str) -> Optional[str]:
        """Get the default model ID for a provider."""
        config = self.get_provider_config(provider_name)
        if config:
            return config.get("default_model")
        return None
        
    def get_api_url(self, provider_name: str) -> Optional[str]:
        """Get the base API URL for a provider."""
        config = self.get_provider_config(provider_name)
        if config:
            return config.get("api_url")
        return None

    def set_provider_config(self, provider_name: str, config: Dict[str, Any]) -> None:
        """Set or update the configuration for a provider."""
        self.providers_config[provider_name] = config
        logger.info(f"Configuration updated for provider '{provider_name}'.")

# Example of how it might be used (optional, just for illustration)
# if __name__ == '__main__':
#     manager = ConfigManager()
#     print(f"OpenAI API Key (from env OPENAI_API_KEY): {manager.get_api_key('openai')}")
#     print(f"Anthropic default model: {manager.get_default_model('anthropic')}")
#     manager.set_provider_config("custom_provider", {"env_key": "CUSTOM_KEY", "default_model": "custom-model"})
#     print(f"Custom provider default model: {manager.get_default_model('custom_provider')}")
