import os
import time
import json
import logging
import asyncio
from typing import Dict, Any, Generator, AsyncGenerator, Optional, List

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..base import (
    BaseModelProvider,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ModelAPIError,
    ModelAPIConnectionError,
    ModelAPIRateLimitError,
    APIErrorDetail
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
        self.prompt_key = self.config.provider_options.get("prompt_key", "prompt")
        self.output_key = self.config.provider_options.get("output_key", "response")

        # Default headers, can be overridden/extended by provider_options["headers"]
        self.headers = {
            "Content-Type": "application/json",
        }
        if self.config.api_key:
            self.headers["Authorization"] = f"Bearer {self.config.api_key}"

        custom_headers = self.config.provider_options.get("headers")
        if isinstance(custom_headers, dict):
            self.headers.update(custom_headers)

        # Retry logic
        max_retries = self.config.max_retries
        retry_delay = self.config.retry_delay

        self.session = requests.Session()
        self.session.headers.update(self.headers)

        retries_config = Retry(
            total=max_retries,
            backoff_factor=retry_delay,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["POST"],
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
        if not config.api_url:
            raise ValueError("GenericRestProvider: 'api_url' is required in ModelConfig.")

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate response from the generic REST API."""
        if not self.session:
            raise ModelAPIError("GenericRestProvider session not initialized.")

        start_time = time.time()

        # Construct payload using prompt_key
        if request.messages:
            logger.warning(
                "GenericRestProvider currently uses request.prompt. request.messages are not directly mapped.")

        payload = {
            self.prompt_key: request.prompt
        }

        # Add other ModelRequest parameters if the generic API supports them
        if request.temperature is not None:
            payload[self.config.provider_options.get("temperature_key", "temperature")] = request.temperature
        if request.max_tokens is not None:
            payload[self.config.provider_options.get("max_tokens_key", "max_tokens")] = request.max_tokens

        # Allow overriding payload with request.kwargs
        payload.update(request.kwargs)

        error_detail: Optional[APIErrorDetail] = None
        response_content: str = ""
        response_metadata: Dict[str, Any] = {"api_url": self.config.api_url}
        usage_data: Optional[Dict[str, int]] = {"input_tokens": 0, "output_tokens": 0}

        try:
            api_response = self.session.post(
                self.config.api_url,
                json=payload,
                timeout=self.config.timeout
            )

            response_metadata["status_code"] = api_response.status_code

            if api_response.status_code == 429:
                raise ModelAPIRateLimitError(f"Generic API rate limit hit for {self.config.api_url}")

            api_response.raise_for_status()

            data = api_response.json()

            if self.output_key not in data:
                error_detail = APIErrorDetail(
                    message=f"Output key '{self.output_key}' not found in response from {self.config.api_url}. Response keys: {list(data.keys())}",
                    type="response_parsing_error",
                    details={"response_keys": list(data.keys()), "expected_key": self.output_key}
                )
                logger.error(error_detail.message)
            else:
                response_content = str(data[self.output_key])
                # Try to estimate token usage (very rough)
                usage_data["input_tokens"] = len(request.prompt.split())
                usage_data["output_tokens"] = len(response_content.split())

        except requests.exceptions.Timeout:
            error_detail = APIErrorDetail(
                message=f"Request to {self.config.api_url} timed out after {self.config.timeout}s",
                type="timeout_error",
                code="TIMEOUT",
                details={"url": self.config.api_url, "timeout_seconds": self.config.timeout}
            )
            # Re-raise to be caught by UnifiedModelAPI or specific handling if preferred
            raise ModelAPIConnectionError(error_detail.message) from None
        except requests.exceptions.ConnectionError as e:
            error_detail = APIErrorDetail(
                message=f"Connection error to {self.config.api_url}: {str(e)}",
                type="connection_error",
                details={"url": self.config.api_url}
            )
            raise ModelAPIConnectionError(error_detail.message) from e
        except requests.exceptions.HTTPError as e:
            error_detail = APIErrorDetail(
                message=e.response.text[:200], # Short message from response
                code=str(e.response.status_code),
                type="http_error",
                details={"url": self.config.api_url, "full_response_text": e.response.text} # Storing more details
            )
            response_metadata["error_response_text"] = e.response.text # Keep for backward compatibility if needed
        except json.JSONDecodeError as e:
            error_detail = APIErrorDetail(
                message=f"Invalid JSON response from {self.config.api_url}. Error: {str(e)}",
                type="json_decode_error",
                details={
                    "url": self.config.api_url,
                    "response_text": e.doc[:200] if hasattr(e, 'doc') else (e.response.text[:200] if hasattr(e, 'response') else 'N/A')
                }
            )
            if hasattr(e, 'response'): # Deprecated, use e.doc instead of e.response.text for JSONDecodeError
                 response_metadata["error_response_text"] = e.response.text
            elif hasattr(e, 'doc'):
                 response_metadata["error_response_text"] = e.doc
        except ModelAPIRateLimitError as e: # This will be caught by UnifiedModelAPI if it wraps it
            error_detail = APIErrorDetail(message=str(e), type="rate_limit_error", code="429")
            # Re-raise to allow UnifiedModelAPI to handle it or if this provider should return a ModelResponse directly:
            # raise e
        except Exception as e:
            error_detail = APIErrorDetail(
                message=f"Unexpected error interacting with {self.config.api_url}: {str(e)}",
                type="unexpected_error",
                details={"url": self.config.api_url}
            )
            logger.exception(f"GenericRestProvider error for {self.config.api_url}:")

        latency = time.time() - start_time

        return ModelResponse(
            content=response_content,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata=response_metadata,
            error=error_detail, # Use the APIErrorDetail instance
            latency=latency
        )

    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        logger.info("GenericRestProvider.agenerate is using asyncio.to_thread to run synchronous generate.")
        try:
            return await asyncio.to_thread(self.generate, request)
        except Exception as e:
            logger.error(f"GenericRestProvider.agenerate error: {e}", exc_info=True)
            # Attempt to create APIErrorDetail from the exception if it's a custom one,
            # otherwise, a generic one.
            err_detail = getattr(e, 'args_error_detail', None)
            if not isinstance(err_detail, APIErrorDetail):
                err_detail = APIErrorDetail(
                    message=f"Async execution error: {str(e)}",
                    type="async_error"
                )
            return ModelResponse(
                content="",
                model_id=self.config.model_id,
                provider=self.get_provider_name(),
                error=err_detail
            )

    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        logger.warning("GenericRestProvider.stream is not implemented.")
        response = self.generate(request)
        if response.error:
            yield f"ERROR: {response.error.message}" # Access .message
        elif response.content:
            yield response.content
        else:
            yield ""

    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        logger.warning(
            "GenericRestProvider.astream is using asyncio.to_thread with self.stream, as self.stream is synchronous.")
        try:
            stream_items = await asyncio.to_thread(list, self.stream(request))
            for item in stream_items:
                yield item
        except Exception as e:
            logger.error(f"GenericRestProvider.astream error during threaded execution: {e}", exc_info=True)
            yield f"ERROR: Async streaming error: {str(e)}"