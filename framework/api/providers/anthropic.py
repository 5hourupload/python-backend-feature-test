import os
import time
import json
import logging
from typing import Dict, Any, Generator, AsyncGenerator, List, Optional

# Assuming base classes are in ..base relative to this provider file
from ..base import (
    BaseModelProvider,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ModelAPIError,
    ModelAPIConnectionError,
    ModelAPIRateLimitError
)

# Attempt to import requests and httpx, but allow them to be missing for now
# as they might not be installed in the execution environment yet.
# The _setup method should properly check for their availability if used.
try:
    import requests
except ImportError:
    requests = None # Placeholder

try:
    import httpx
except ImportError:
    httpx = None # Placeholder


logger = logging.getLogger(__name__)

class AnthropicProvider(BaseModelProvider):
    """Provider for Anthropic's Claude models."""

    DEFAULT_API_URL = "https://api.anthropic.com/v1/messages"
    # Based on Anthropic's documentation as of early 2024
    # https://docs.anthropic.com/claude/reference/models-overview
    # It's good practice to keep this updated or make it configurable.
    KNOWN_MODELS = [
        "claude-3-opus-20240229",
        "claude-3-sonnet-20240229",
        "claude-3-haiku-20240307",
        "claude-2.1",
        "claude-2.0",
        "claude-instant-1.2"
    ]


    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.session = None
        self.async_client = None

    def _setup(self) -> None:
        """Initialize Anthropic client and validate config."""
        if not requests:
            logger.error("The 'requests' library is required for AnthropicProvider but is not installed.")
            # Depending on strictness, could raise ModelAPIError here
        
        self.api_key = self.config.api_key # Should have been populated by UnifiedModelAPI
        if not self.api_key:
            raise ModelAPIError("Anthropic API key not provided or found in environment (ANTHROPIC_API_KEY).")

        self.api_url = self.config.api_url or self.DEFAULT_API_URL

        # Set up synchronous session
        self.session = requests.Session() if requests else None
        if self.session:
            self.session.headers.update({
                "anthropic-version": "2023-06-01", # As per user's plan, check current recommended version
                "content-type": "application/json",
                "x-api-key": self.api_key
            })
        
        # For async client (httpx)
        # self.async_client = httpx.AsyncClient(...) # Setup if/when agenerate is fully implemented

        # Rate limiting (simple example from user plan)
        self.last_request_time = 0
        # This is a very basic rate limit, Anthropic might have more complex rules
        self.min_request_interval = self.config.provider_options.get("min_request_interval", 0.5) # seconds

        logger.info(f"AnthropicProvider setup complete for model {self.config.model_id} using API URL {self.api_url}")

    @classmethod
    def get_provider_name(cls) -> str:
        return "anthropic"

    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        """Validate Anthropic-specific configuration."""
        if not config.model_id:
            raise ValueError("model_id is required for AnthropicProvider.")
        
        # Optional: Check if model_id is one of the known ones, log warning if not.
        # This helps catch typos or unsupported model requests early.
        if not any(config.model_id.startswith(m) for m in cls.KNOWN_MODELS):
            logger.warning(
                f"AnthropicProvider: model_id '{config.model_id}' is not in the known models list. "
                f"It might be a new model or a typo. Known models: {cls.KNOWN_MODELS}"
            )
        
        # API key is validated during _setup, as it might come from ModelConfig or environment
        # No specific provider_options are mandated here, but one could add checks if needed.

    def _apply_rate_limit(self) -> None:
        """Apply a simple rate limit based on min_request_interval."""
        current_time = time.time()
        elapsed = current_time - self.last_request_time
        
        if elapsed < self.min_request_interval:
            sleep_time = self.min_request_interval - elapsed
            logger.debug(f"AnthropicProvider: Rate limiting applied. Sleeping for {sleep_time:.2f}s.")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()

    def _prepare_payload(self, request: ModelRequest) -> Dict[str, Any]:
        """Prepare the JSON payload for the Anthropic API."""
        # Anthropic's message API uses a 'messages' list.
        # If only prompt is given, convert it to the messages format.
        if request.messages:
            messages = request.messages
        else:
            messages = [{"role": "user", "content": request.prompt}]

        payload = {
            "model": self.config.model_id,
            "messages": messages,
            "max_tokens": request.max_tokens if request.max_tokens is not None else self.config.max_tokens,
            "temperature": request.temperature if request.temperature is not None else self.config.temperature,
            # Add other common parameters if they are in ModelConfig/ModelRequest
            # "top_p": ...,
            # "top_k": ...,
            # "stop_sequences": ...
        }
        if request.system_prompt:
            payload["system"] = request.system_prompt
        
        # Merge any additional kwargs from the request
        if request.kwargs:
            payload.update(request.kwargs)
            
        return payload

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate response from Claude using synchronous requests."""
        if not self.session:
            raise ModelAPIError("AnthropicProvider 'requests' session not initialized. Is 'requests' library installed?")

        self._apply_rate_limit()
        start_time = time.time()
        
        payload = self._prepare_payload(request)
        
        error_content: Optional[str] = None
        response_content: str = ""
        usage_data: Optional[Dict[str, int]] = None
        response_metadata: Dict[str, Any] = {}

        try:
            api_response = self.session.post(
                self.api_url,
                json=payload,
                timeout=self.config.timeout
            )
            
            if api_response.status_code == 429: # Too Many Requests
                raise ModelAPIRateLimitError("Anthropic API rate limit exceeded.")
            
            api_response.raise_for_status() # Raises HTTPError for bad responses (4xx or 5xx)
            
            data = api_response.json()
            
            if data.get("type") == "error": # Anthropic specific error type
                err = data.get("error", {})
                error_content = f"Anthropic API Error: {err.get('type')} - {err.get('message')}"
                logger.error(error_content)
            elif data.get("content") and isinstance(data["content"], list) and len(data["content"]) > 0:
                # Assuming the first content block of type 'text' is the primary response
                response_content = data["content"][0].get("text", "")
            else: # Unexpected response structure
                error_content = "Anthropic API: Unexpected response structure."
                logger.error(f"{error_content} Data: {data}")

            usage_data = data.get("usage") # e.g., {"input_tokens": ..., "output_tokens": ...}
            response_metadata = {
                "stop_reason": data.get("stop_reason"),
                "anthropic_model_id": data.get("model"), # Actual model used by Anthropic
                "id": data.get("id"), # Request ID
            }

        except requests.exceptions.Timeout:
            error_content = f"Request to Anthropic API timed out after {self.config.timeout}s"
            raise ModelAPIConnectionError(error_content)
        except requests.exceptions.ConnectionError as e:
            error_content = f"Connection error to Anthropic API: {str(e)}"
            raise ModelAPIConnectionError(error_content)
        except requests.exceptions.RequestException as e: # Catch other requests-related errors
            error_content = f"Anthropic API request failed: {str(e)}"
            if e.response is not None:
                logger.error(f"Anthropic API Error Response: Status {e.response.status_code}, Body: {e.response.text}")
                # Attempt to parse error details if possible
                try:
                    err_data = e.response.json()
                    if err_data.get("type") == "error" and err_data.get("error"):
                         error_content = f"Anthropic API Error: {err_data['error'].get('type')} - {err_data['error'].get('message')}"
                except ValueError: # Not JSON
                    pass # Keep the original error_content
            raise ModelAPIError(error_content) from e # Re-raise as a generic ModelAPIError or a more specific one if applicable
        except Exception as e: # Catch-all for other unexpected errors
            error_content = f"Unexpected error in AnthropicProvider: {str(e)}"
            logger.exception("AnthropicProvider unexpected error during generate:") # Log with stack trace
            # Fall through to return ModelResponse with error
            # (or re-raise as ModelAPIError(error_content) from e)

        latency = time.time() - start_time
        
        return ModelResponse(
            content=response_content,
            model_id=self.config.model_id, # The requested model_id
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata=response_metadata,
            error=error_content,
            latency=latency
        )

    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        """Asynchronous generation using httpx (placeholder)."""
        if not httpx:
            logger.error("The 'httpx' library is required for AnthropicProvider.agenerate but is not installed.")
            return ModelResponse(content="", model_id=request.kwargs.get("model_id", self.config.model_id), provider=self.get_provider_name(), error="httpx library not available")

        logger.warning("AnthropicProvider.agenerate is a placeholder and not fully implemented.")
        # Basic structure:
        # self._apply_rate_limit() # Consider if async rate limiting needs different handling
        # start_time = time.time()
        # payload = self._prepare_payload(request)
        # try:
        #     if not self.async_client:
        #          self.async_client = httpx.AsyncClient(headers={...}, timeout=self.config.timeout)
        #     api_response = await self.async_client.post(self.api_url, json=payload)
        #     api_response.raise_for_status()
        #     data = api_response.json()
        #     # ... process data similar to generate ...
        #     return ModelResponse(...)
        # except httpx.TimeoutException:
        #     raise ModelAPIConnectionError(...)
        # except httpx.RequestError as e:
        #     raise ModelAPIConnectionError(...)
        # except Exception as e:
        #     # ...
        #     return ModelResponse(..., error=str(e))
        return ModelResponse(
            content="Async generation not implemented.",
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            error="NotImplemented"
        )

    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        """Synchronous streaming generation (placeholder)."""
        logger.warning("AnthropicProvider.stream is a placeholder and not fully implemented.")
        # Anthropic's message streaming API is different. It requires "stream": True in payload
        # and then iterating over server-sent events (SSE).
        # Example:
        # payload = self._prepare_payload(request)
        # payload["stream"] = True
        # response = self.session.post(self.api_url, json=payload, stream=True)
        # response.raise_for_status()
        # for line in response.iter_lines():
        #     if line:
        #         decoded_line = line.decode('utf-8')
        #         if decoded_line.startswith("data: "):
        #             event_data = json.loads(decoded_line[len("data: "):])
        #             if event_data['type'] == 'content_block_delta' and event_data['delta']['type'] == 'text_delta':
        #                 yield event_data['delta']['text']
        #             elif event_data['type'] == 'message_stop':
        #                 break
        yield "Streaming not implemented."


    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Asynchronous streaming generation (placeholder)."""
        logger.warning("AnthropicProvider.astream is a placeholder and not fully implemented.")
        # Similar to stream but using an async HTTP client like httpx for SSE.
        yield "Async streaming not implemented."
        # if False: # Keep the linter happy about async generator
        #    yield # This is to make it an async generator
