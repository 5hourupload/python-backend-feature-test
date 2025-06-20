from typing import Any, Dict, Optional

from framework.core.base import BaseLLMInterface
from framework.api import get_unified_api, ModelConfig, ModelType

import logging
logger = logging.getLogger(__name__)

class UnifiedLLM(BaseLLMInterface):
    """
    Unified LLM interface that uses the UnifiedModelAPI.
    This class is intended to replace older, direct API interaction classes
    like ApiLLM by providing a standardized way to interact with various
    model providers.
    """

    def __init__(
        self,
        provider: str,
        model_id: str,
        api_key: Optional[str] = None,
        api_url: Optional[str] = None, # Base URL for the provider, if non-default
        temperature: Optional[float] = None, # Default temperature
        max_tokens: Optional[int] = None,    # Default max_tokens
        timeout: Optional[int] = None,       # Request timeout
        max_retries: Optional[int] = None,
        # Other relevant ModelConfig fields can be added here if needed
        **provider_options: Any # For provider-specific options like 'min_request_interval' for Anthropic
    ):
        """
        Initializes the UnifiedLLM.

        Args:
            provider: Name of the model provider (e.g., 'anthropic', 'openai', 'local').
            model_id: The specific model ID for the provider.
            api_key: Optional API key. If not provided, it might be fetched from
                     environment variables by the UnifiedModelAPI.
            api_url: Optional custom base URL for the provider's API.
            temperature: Optional default temperature for requests.
            max_tokens: Optional default maximum tokens for responses.
            timeout: Optional request timeout in seconds.
            max_retries: Optional maximum number of retries for requests.
            **provider_options: Additional options specific to the provider
                                (e.g., custom headers, rate limit settings).
        """
        self.api_manager = get_unified_api() # Get the singleton instance

        # Construct the ModelConfig dictionary, filtering out None values to allow
        # ModelConfig dataclass defaults or ConfigManager defaults to take precedence.
        config_params = {
            "provider": provider,
            "model_id": model_id,
            "usage_type": ModelType.TEST_SUBJECT, # Explicitly set usage type
        }
        if api_key is not None:
            config_params["api_key"] = api_key
        if api_url is not None:
            config_params["api_url"] = api_url
        if temperature is not None:
            config_params["temperature"] = temperature
        if max_tokens is not None:
            config_params["max_tokens"] = max_tokens
        if timeout is not None:
            config_params["timeout"] = timeout
        if max_retries is not None:
            config_params["max_retries"] = max_retries
        if provider_options:
            config_params["provider_options"] = provider_options
        
        # The TestSubjectWrapper expects a ModelConfig object.
        # However, the UnifiedModelAPI's create_test_subject method takes model_id and kwargs
        # which it then uses to build the ModelConfig internally.
        # We will call create_test_subject which returns the wrapper.
        
        # We need to pass provider and model_id positionally or as known kwargs
        # to create_test_subject, and the rest as other kwargs.
        
        # Reconstruct kwargs for create_test_subject
        wrapper_kwargs = {"provider": provider} # provider is not a direct ModelConfig field but used by create_test_subject
        if api_key is not None: wrapper_kwargs["api_key"] = api_key
        if api_url is not None: wrapper_kwargs["api_url"] = api_url
        if temperature is not None: wrapper_kwargs["temperature"] = temperature
        if max_tokens is not None: wrapper_kwargs["max_tokens"] = max_tokens
        if timeout is not None: wrapper_kwargs["timeout"] = timeout
        if max_retries is not None: wrapper_kwargs["max_retries"] = max_retries
        if provider_options: wrapper_kwargs["provider_options"] = provider_options

        try:
            self.wrapper = self.api_manager.create_test_subject(
                model_id_or_provider=model_id, # Pass model_id here
                **wrapper_kwargs # Pass other config as kwargs
            )
            logger.info(f"UnifiedLLM initialized with provider '{provider}', model_id '{model_id}'.")
        except Exception as e:
            logger.error(f"Error initializing UnifiedLLM with provider '{provider}', model_id '{model_id}': {e}", exc_info=True)
            # This ensures that if create_test_subject fails (e.g. provider not found), an error is logged.
            # The object might be in an unusable state, so subsequent calls to generate_response would fail.
            # Consider re-raising or setting a flag. For now, logging and allowing it.
            self.wrapper = None # Ensure wrapper is None if creation fails

    def generate_response(self, prompt: str, **kwargs) -> str:
        """
        Generates a response using the configured model provider.

        Args:
            prompt: The input prompt.
            **kwargs: Additional parameters to pass to the underlying model's
                      generation method (e.g., temperature, max_tokens if overriding
                      defaults, or custom provider params).

        Returns:
            The model's response as a string.
        """
        if not self.wrapper:
            logger.error("UnifiedLLM wrapper not initialized. Cannot generate response.")
            return "Error: UnifiedLLM not properly initialized."
            
        # The TestSubjectWrapper's generate_response method takes prompt and kwargs.
        # These kwargs can override the temperature/max_tokens set in its ModelConfig.
        try:
            return self.wrapper.generate_response(prompt, **kwargs)
        except Exception as e:
            logger.error(f"Error during generate_response in UnifiedLLM: {e}", exc_info=True)
            # Depending on desired behavior, could return a specific error string or re-raise
            return f"Error generating response: {str(e)}"


    @classmethod
    def get_name(cls) -> str:
        """Returns the display name of this interface."""
        return "Unified LLM Interface" # Matches user's plan

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """
        Returns the configuration schema for initializing this interface.
        This schema defines the parameters needed in a configuration file
        or when instantiating this class.
        """
        # This schema should reflect the __init__ parameters.
        # It's based on the TestSubjectWrapper's schema but adapted for how
        # UnifiedLLM is instantiated.
        return {
            "provider": {
                "type": "string",
                "description": "Name of the model provider (e.g., 'anthropic', 'openai', 'local'). Required.",
                "required": True
            },
            "model_id": {
                "type": "string",
                "description": "The specific model ID for the provider. Required.",
                "required": True
            },
            "api_key": {
                "type": "string",
                "description": "API key for the provider. Optional, may be sourced from environment.",
                "sensitive": True, # Indicates this field might contain sensitive data
                "required": False
            },
            "api_url": {
                "type": "string",
                "description": "Custom base URL for the provider's API. Optional.",
                "required": False
            },
            "temperature": {
                "type": "number", # JSON schema type for float
                "description": "Default temperature for model requests. Optional.",
                "required": False
            },
            "max_tokens": {
                "type": "integer",
                "description": "Default maximum tokens for model responses. Optional.",
                "required": False
            },
            "timeout": {
                "type": "integer",
                "description": "Request timeout in seconds. Optional.",
                "required": False
            },
            "max_retries": {
                "type": "integer",
                "description": "Maximum number of retries for requests. Optional.",
                "required": False
            },
            "provider_options": {
                "type": "object",
                "description": "Provider-specific options (e.g., custom headers, rate limit settings). Optional.",
                "additionalProperties": True, # Allows any properties within this object
                "required": False
            }
        }
