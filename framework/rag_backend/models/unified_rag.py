from typing import Any, Dict, List, Optional

from framework.rag_backend.utils.base_rag_model import BaseRAGModel
from framework.api import get_unified_api, ModelConfig, ModelType

import logging
logger = logging.getLogger(__name__)

class UnifiedRAG(BaseRAGModel):
    """
    Unified RAG model interface that uses the UnifiedModelAPI.
    This class is intended to provide a standardized way to interact with
    various model providers for RAG-based generation tasks.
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
        **provider_options: Any # For provider-specific options
    ):
        """
        Initializes the UnifiedRAG model.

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
            **provider_options: Additional options specific to the provider.
        """
        self.api_manager = get_unified_api() # Get the singleton instance

        # Reconstruct kwargs for create_rag, similar to UnifiedLLM
        wrapper_kwargs = {"provider": provider}
        if api_key is not None: wrapper_kwargs["api_key"] = api_key
        if api_url is not None: wrapper_kwargs["api_url"] = api_url
        if temperature is not None: wrapper_kwargs["temperature"] = temperature
        if max_tokens is not None: wrapper_kwargs["max_tokens"] = max_tokens
        if timeout is not None: wrapper_kwargs["timeout"] = timeout
        if max_retries is not None: wrapper_kwargs["max_retries"] = max_retries
        if provider_options: wrapper_kwargs["provider_options"] = provider_options
        
        # ModelType.RAG is set by create_rag internally.

        try:
            self.wrapper = self.api_manager.create_rag(
                model_id_or_provider=model_id, # Pass model_id here
                **wrapper_kwargs # Pass other config as kwargs
            )
            logger.info(f"UnifiedRAG initialized with provider '{provider}', model_id '{model_id}'.")
        except Exception as e:
            logger.error(f"Error initializing UnifiedRAG with provider '{provider}', model_id '{model_id}': {e}", exc_info=True)
            self.wrapper = None

    def generate_output(self, context_documents: List[str], query_text: str, **kwargs) -> str:
        """
        Generates a response using the configured RAG model provider.

        The RAGWrapper used internally has a generic prompt building mechanism.
        If highly specialized RAG prompting is needed (like in the old ClaudeRAG),
        that specialization should ideally be handled by the client code calling this method,
        or this UnifiedRAG class could be subclassed to override prompt construction
        if the wrapper's mechanism were extensible (which it currently is not designed to be).

        Args:
            context_documents: A list of strings representing the context.
            query_text: The query or input text.
            **kwargs: Additional parameters to pass to the underlying model's
                      generation method (e.g., temperature, max_tokens if overriding
                      defaults, or custom provider params).

        Returns:
            The model's response as a string.
        """
        if not self.wrapper:
            logger.error("UnifiedRAG wrapper not initialized. Cannot generate output.")
            return "Error: UnifiedRAG not properly initialized."
        
        # The RAGWrapper's generate_output method takes context_documents, query_text, and **kwargs
        try:
            # Pass through kwargs, which might include overrides for temperature, max_tokens, etc.
            # The RAGWrapper's generate_output itself will build the ModelRequest
            return self.wrapper.generate_output(context_documents, query_text, **kwargs)
        except Exception as e:
            logger.error(f"Error during generate_output in UnifiedRAG: {e}", exc_info=True)
            return f"Error generating RAG output: {str(e)}"

    @classmethod
    def get_name(cls) -> str:
        """Returns the display name of this RAG model interface."""
        return "Unified RAG Model" # Matches user's plan

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """
        Returns the configuration schema for initializing this RAG model.
        """
        # This schema mirrors UnifiedLLM's as the core configuration
        # (provider, model_id, api_key, etc.) is the same.
        # Specific RAG parameters (like retriever config) are not part of this
        # LLM interface layer but would be part of a larger RAG system configuration.
        return {
            "provider": {
                "type": "string",
                "description": "Name of the LLM provider for RAG (e.g., 'anthropic', 'openai'). Required.",
                "required": True
            },
            "model_id": {
                "type": "string",
                "description": "The specific LLM model ID for the provider. Required.",
                "required": True
            },
            "api_key": {
                "type": "string",
                "description": "API key for the provider. Optional.",
                "sensitive": True,
                "required": False
            },
            "api_url": {
                "type": "string",
                "description": "Custom base URL for the provider's API. Optional.",
                "required": False
            },
            "temperature": {
                "type": "number",
                "description": "Default temperature for LLM requests. Optional.",
                "required": False
            },
            "max_tokens": {
                "type": "integer",
                "description": "Default maximum tokens for LLM responses. Optional.",
                "required": False
            },
            "timeout": {
                "type": "integer",
                "description": "Request timeout in seconds for LLM. Optional.",
                "required": False
            },
            "max_retries": {
                "type": "integer",
                "description": "Maximum number of retries for LLM requests. Optional.",
                "required": False
            },
            "provider_options": {
                "type": "object",
                "description": "Provider-specific LLM options. Optional.",
                "additionalProperties": True,
                "required": False
            }
        }
