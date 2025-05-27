# framework/interfaces/llm/api.py
from typing import Any, Dict, Optional
import logging

from ...core.base import BaseLLMInterface
from .unified import UnifiedLLM # Import UnifiedLLM
from framework.api import ModelAPIError, ModelAPIConnectionError # Import specific error types

# Configure logging
logger = logging.getLogger(__name__)


class APIConnectionError(Exception):
    """Custom error for API connection issues, for backward compatibility."""
    pass


class APIResponseError(Exception):
    """Custom error for API response issues, for backward compatibility."""
    pass


class ApiLLM(BaseLLMInterface):
    """
    Interface for API-based LLMs.
    This class is now a wrapper around UnifiedLLM, configured to use the 'generic_rest' provider.
    It maintains its original configuration schema for backward compatibility.
    """

    def __init__(
            self,
            api_url: str, # Used as model_id for UnifiedLLM with generic_rest
            api_key: str,
            request_timeout: int = 30,
            max_retries: int = 3,
            retry_delay: float = 1.0,
            headers: Optional[Dict[str, str]] = None, # Will go into provider_options
            output_key: str = "response",             # Will go into provider_options
            prompt_key: str = "prompt",               # Will go into provider_options
    ):
        """
        Initialize API interface. Now uses UnifiedLLM internally.

        Args:
            api_url: API endpoint URL. This will also serve as the 'model_id' for UnifiedLLM.
            api_key: API authentication key.
            request_timeout: Timeout in seconds for API requests.
            max_retries: Maximum number of retry attempts for transient errors.
            retry_delay: Base delay between retries in seconds (exponential backoff).
            headers: Additional HTTP headers (beyond auth/content-type).
            output_key: JSON key for the response in API result.
            prompt_key: JSON key for sending the prompt.
        """
        
        # provider_options will carry parameters specific to GenericRestProvider
        provider_options = {
            "prompt_key": prompt_key,
            "output_key": output_key,
        }
        if headers:
            provider_options["headers"] = headers
        
        # Any other parameters that the specific generic API needs (e.g. a model name in payload)
        # would have been passed via kwargs in the original ApiLLM and now need to be considered
        # if they should be part of provider_options. For now, only explicit params are mapped.

        try:
            self.unified_llm = UnifiedLLM(
                provider="generic_rest",
                model_id=api_url, # Using api_url as model_id for GenericRestProvider
                api_key=api_key,
                api_url=api_url, # Pass api_url for GenericRestProvider to use
                timeout=request_timeout,
                max_retries=max_retries,
                retry_delay=retry_delay, # This maps to retry_delay in ModelConfig
                provider_options=provider_options
            )
            logger.info(f"ApiLLM initialized, now using UnifiedLLM with GenericRestProvider for URL: {api_url}")
        except ModelAPIConnectionError as e:
            logger.error(f"Connection error during UnifiedLLM initialization for ApiLLM (URL: {api_url}): {e}", exc_info=True)
            raise APIConnectionError(f"Failed to initialize UnifiedLLM backend (connection issue): {e}") from e
        except ModelAPIError as e: # Catch other ModelAPIError subtypes
            logger.error(f"API error during UnifiedLLM initialization for ApiLLM (URL: {api_url}): {e}", exc_info=True)
            raise APIResponseError(f"Failed to initialize UnifiedLLM backend (API issue): {e}") from e
        except Exception as e: # Catch any other unexpected error during UnifiedLLM init
            logger.error(f"Unexpected error during UnifiedLLM initialization for ApiLLM (URL: {api_url}): {e}", exc_info=True)
            raise APIResponseError(f"Unexpected error initializing UnifiedLLM backend: {e}") from e
            # self.unified_llm will not be set if an exception occurs here, which is intended.


    # _create_session, _validate_api_url, _apply_rate_limit methods are removed.

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        # This schema is kept for backward compatibility.
        # The parameters will be mapped to UnifiedLLM's constructor.
        """
        Return configuration requirements for the API interface.

        Returns:
            Dictionary with configuration fields
        """
        return {
            "api_url": {
                "type": "string",
                "description": "API endpoint URL",
                "required": True,
                "format": "url" # Keep format for schema validation if used elsewhere
            },
            "api_key": {
                "type": "string",
                "description": "API authentication key",
                "required": True,
                "sensitive": True
            },
            "request_timeout": {
                "type": "number",
                "description": "Request timeout in seconds",
                "default": 30,
                "min": 1,
                "max": 300, # These constraints can remain in schema
                "required": False
            },
            "output_key": {
                "type": "string",
                "description": "JSON key containing the response in API result",
                "default": "response",
                "required": False
            },
            "prompt_key": {
                "type": "string",
                "description": "JSON key for sending the prompt to the API",
                "default": "prompt",
                "required": False
            }
            # max_retries and retry_delay are not in the original schema but are handled by UnifiedLLM
        }

    def generate_response(self, prompt: str, **kwargs) -> str:
        """
        Generate response using the underlying UnifiedLLM instance.

        Args:
            prompt: The input prompt to send.
            **kwargs: Additional parameters to pass to the API.
                      These will be passed to UnifiedLLM's generate_response,
                      which then includes them in ModelRequest.kwargs,
                      allowing GenericRestProvider to use them in its payload.

        Returns:
            Generated response text.

        Raises:
            ModelAPIError: If the underlying UnifiedLLM call fails.
        """
        if not hasattr(self, 'unified_llm') or not self.unified_llm: # Check if unified_llm was successfully initialized
            # This case should ideally not be reached if __init__ raises an error upon failure.
            # However, as a safeguard:
            logger.error("ApiLLM: UnifiedLLM was not initialized. Cannot generate response.")
            raise APIResponseError("ApiLLM not properly initialized (UnifiedLLM backend missing).")


        try:
            # kwargs are passed through. UnifiedLLM will put them in ModelRequest.kwargs.
            # GenericRestProvider can then use these kwargs to build its specific payload.
            return self.unified_llm.generate_response(prompt, **kwargs)
        except ModelAPIConnectionError as e:
            logger.error(f"ApiLLM: Connection error via UnifiedLLM for URL {self.unified_llm.wrapper.config.api_url if self.unified_llm.wrapper else 'unknown'}: {e}", exc_info=True)
            raise APIConnectionError(f"Connection error via UnifiedLLM: {e}") from e
        except ModelAPIError as e: # Catches other ModelAPIError subtypes (e.g., ModelAPIRateLimitError)
            logger.error(f"ApiLLM: API error via UnifiedLLM for URL {self.unified_llm.wrapper.config.api_url if self.unified_llm.wrapper else 'unknown'}: {e}", exc_info=True)
            raise APIResponseError(f"API error via UnifiedLLM: {e}") from e
        except Exception as e: # Catch any other unexpected errors during the call
            logger.error(f"ApiLLM: Unexpected error during generate_response: {e}", exc_info=True)
            # Map to APIResponseError for consistency with expected custom exceptions
            raise APIResponseError(f"ApiLLM unexpected error: {str(e)}") from e


    @classmethod
    def get_name(cls) -> str:
        """
        Return the display name of the interface.

        Returns:
            Interface display name
        """
        return "API Model" # Kept for backward compatibility
