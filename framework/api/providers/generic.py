import os
import time
import json
import logging
import asyncio
from typing import Dict, Any, Generator, AsyncGenerator, Optional, List

import requests # GenericRestProvider will use requests directly
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..base import (
    BaseModelProvider,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ModelAPIError,
    ModelAPIConnectionError,
    ModelAPIRateLimitError # May not be applicable if API doesn't return 429
)

logger = logging.getLogger(__name__)

class GenericRestProvider(BaseModelProvider):
    """
    Provider for connecting to a generic REST API LLM endpoint.
    The API is expected to take a JSON payload with a specified prompt key
    and return a JSON payload with a specified output key.
    """

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.session = None

    def _setup(self) -> None:
        """Initialize the HTTP session for the generic REST provider."""
        if not self.config.api_url:
            raise ModelAPIError("GenericRestProvider: 'api_url' must be specified in ModelConfig.")

        # Extract relevant provider_options or define defaults
        # These would typically be set when ApiLLM is adapted to use this.
        self.prompt_key = self.config.provider_options.get("prompt_key", "prompt")
        self.output_key = self.config.provider_options.get("output_key", "response")
        # Default headers, can be overridden/extended by provider_options["headers"]
        self.headers = {
            "Content-Type": "application/json",
        }
        if self.config.api_key: # Use api_key from ModelConfig if provided
             self.headers["Authorization"] = f"Bearer {self.config.api_key}"

        custom_headers = self.config.provider_options.get("headers")
        if isinstance(custom_headers, dict):
            self.headers.update(custom_headers)
        
        # Retry logic from ApiLLM, now part of this provider
        max_retries = self.config.max_retries
        retry_delay = self.config.retry_delay # backoff_factor

        self.session = requests.Session()
        self.session.headers.update(self.headers)

        retries_config = Retry(
            total=max_retries,
            backoff_factor=retry_delay,
            status_forcelist=[429, 500, 502, 503, 504], # Common transient error codes
            allowed_methods=["POST"], # Assuming POST for LLM calls
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retries_config)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        logger.info(f"GenericRestProvider setup for API URL: {self.config.api_url}")

    @classmethod
    def get_provider_name(cls) -> str:
        return "generic_rest"

    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        """Validate configuration for GenericRestProvider."""
        if not config.api_url: # api_url is primary identifier for this provider
            raise ValueError("GenericRestProvider: 'api_url' is required in ModelConfig.")
        # prompt_key and output_key are specific to this provider's operation,
        # so they should be in provider_options.
        # No specific check here, but _setup will use defaults if not found.

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate response from the generic REST API."""
        if not self.session:
            raise ModelAPIError("GenericRestProvider session not initialized.")

        start_time = time.time()
        
        # Construct payload using prompt_key
        # TODO: How to handle request.messages vs request.prompt?
        # For now, assume simple prompt. If messages are present, this provider might need more logic.
        if request.messages:
            logger.warning("GenericRestProvider currently uses request.prompt. request.messages are not directly mapped.")
        
        payload = {
            self.prompt_key: request.prompt
        }
        # Add other ModelRequest parameters if the generic API supports them (e.g. temperature, max_tokens)
        # These would need to be mapped to keys the generic API expects, potentially via provider_options.
        if request.temperature is not None: # Example, actual key name might vary
            payload[self.config.provider_options.get("temperature_key", "temperature")] = request.temperature
        if request.max_tokens is not None: # Example
            payload[self.config.provider_options.get("max_tokens_key", "max_tokens")] = request.max_tokens
        
        # Allow overriding payload with request.kwargs
        payload.update(request.kwargs)

        error_content: Optional[str] = None
        response_content: str = ""
        response_metadata: Dict[str, Any] = {"api_url": self.config.api_url}
        # Dummy usage for now, actual token count is unknown for generic API
        usage_data: Optional[Dict[str, int]] = {"input_tokens": 0, "output_tokens": 0} 

        try:
            api_response = self.session.post(
                self.config.api_url, # API URL from ModelConfig
                json=payload,
                timeout=self.config.timeout
            )
            
            response_metadata["status_code"] = api_response.status_code
            
            if api_response.status_code == 429:
                # This specific error code is often for rate limits.
                # The Retry logic in session should handle some of these.
                # If it still gets through, treat as a ModelAPIRateLimitError.
                raise ModelAPIRateLimitError(f"Generic API rate limit hit for {self.config.api_url}")

            api_response.raise_for_status() # Raises HTTPError for other bad responses (4xx or 5xx)
            
            data = api_response.json()
            
            if self.output_key not in data:
                error_content = f"Output key '{self.output_key}' not found in response from {self.config.api_url}. Response keys: {list(data.keys())}"
                logger.error(error_content)
            else:
                response_content = str(data[self.output_key])
                # Try to estimate token usage (very rough)
                usage_data["input_tokens"] = len(request.prompt.split())
                usage_data["output_tokens"] = len(response_content.split())


        except requests.exceptions.Timeout:
            error_content = f"Request to {self.config.api_url} timed out after {self.config.timeout}s"
            raise ModelAPIConnectionError(error_content) from None
        except requests.exceptions.ConnectionError as e:
            error_content = f"Connection error to {self.config.api_url}: {str(e)}"
            raise ModelAPIConnectionError(error_content) from e
        except requests.exceptions.HTTPError as e: # Catch 4xx/5xx errors not handled by specific checks
            error_content = f"HTTP error {e.response.status_code} from {self.config.api_url}: {e.response.text[:200]}"
            # Store raw response if available
            response_metadata["error_response_text"] = e.response.text
            # No re-raise, let it be wrapped in ModelResponse
        except json.JSONDecodeError as e:
            error_content = f"Invalid JSON response from {self.config.api_url}: {api_response.text[:200]}. Error: {str(e)}"
            response_metadata["error_response_text"] = api_response.text
        except ModelAPIRateLimitError as e: # Re-raise specific error
            raise e
        except Exception as e:
            error_content = f"Unexpected error interacting with {self.config.api_url}: {str(e)}"
            logger.exception(f"GenericRestProvider error for {self.config.api_url}:")
        
        latency = time.time() - start_time
        
        return ModelResponse(
            content=response_content,
            model_id=self.config.model_id, # model_id might just be the api_url or part of it
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata=response_metadata,
            error=error_content,
            latency=latency
        )

    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        logger.info("GenericRestProvider.agenerate is using asyncio.to_thread to run synchronous generate.")
        try:
            return await asyncio.to_thread(self.generate, request)
        except Exception as e:
            logger.error(f"GenericRestProvider.agenerate error: {e}", exc_info=True)
            return ModelResponse(
                content="",
                model_id=self.config.model_id,
                provider=self.get_provider_name(),
                error=f"Async execution error: {str(e)}"
            )

    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        logger.warning("GenericRestProvider.stream is not implemented.")
        # Streaming would require the generic API to support SSE or chunked responses,
        # and this provider to handle that specific streaming protocol.
        response = self.generate(request)
        if response.error:
            yield f"ERROR: {response.error}"
        elif response.content:
            yield response.content # Yield whole content as one chunk
        else:
            yield ""

    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        logger.warning("GenericRestProvider.astream is using asyncio.to_thread with self.stream, as self.stream is synchronous.")
        # self.stream() calls self.generate() which is synchronous.
        # We run the synchronous generator in a thread and collect its output.
        try:
            # The list() call will exhaust the generator returned by self.stream(request)
            stream_items = await asyncio.to_thread(list, self.stream(request))
            for item in stream_items:
                yield item
        except Exception as e:
            logger.error(f"GenericRestProvider.astream error during threaded execution: {e}", exc_info=True)
            yield f"ERROR: Async streaming error: {str(e)}"
```
