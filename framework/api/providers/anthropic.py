import os
import time
import json
import logging
import asyncio
from typing import Dict, Any, Generator, AsyncGenerator, List, Optional

# Import base classes
from ..base import (
    BaseModelProvider,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ModelAPIError,
    ModelAPIConnectionError,
    ModelAPIRateLimitError
)

# Import requests
import requests

logger = logging.getLogger(__name__)


class AnthropicProvider(BaseModelProvider):
    """Provider for Anthropic's Claude models."""

    DEFAULT_API_URL = "https://api.anthropic.com/v1/messages"
    # Updated with more recent models
    KNOWN_MODELS = [
        "claude-3-opus-20240229",
        "claude-3-sonnet-20240229",
        "claude-3-haiku-20240307",
        "claude-3-5-sonnet-20240620",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        "claude-2.1",
        "claude-2.0",
        "claude-instant-1.2"
    ]

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.session = None
        self.async_client = None
        self.api_key = None
        self.api_url = None
        self.last_request_time = 0
        self.min_request_interval = 0.5

    def _setup(self) -> None:
        """Initialize Anthropic client and validate config."""
        logger.info(f"Setting up AnthropicProvider for model: {self.config.model_id}")

        # Get API key from config or environment
        self.api_key = self.config.api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY")
        if not self.api_key:
            raise ModelAPIError(
                "Anthropic API key not found. Please set ANTHROPIC_API_KEY environment variable "
                "or provide api_key in the configuration."
            )

        self.api_url = self.config.api_url or self.DEFAULT_API_URL

        # Create session - this is critical
        try:
            logger.info("Creating requests session...")
            self.session = requests.Session()
            self.session.headers.update({
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "x-api-key": self.api_key
            })
            logger.info(f"✅ AnthropicProvider session created successfully: {type(self.session)}")
        except Exception as e:
            logger.error(f"❌ Failed to create requests session: {e}")
            raise ModelAPIError(f"Failed to initialize HTTP session: {str(e)}") from e

        # Rate limiting setup
        self.last_request_time = 0
        self.min_request_interval = self.config.provider_options.get("min_request_interval", 0.5)

        # Verify session is working
        if self.session is None:
            logger.error("❌ Session is None after creation!")
            raise ModelAPIError("Session creation failed - session is None")

        logger.info(f"✅ AnthropicProvider setup complete for model {self.config.model_id}")

    @classmethod
    def get_provider_name(cls) -> str:
        return "anthropic"

    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        """Validate Anthropic-specific configuration."""
        if not config.model_id:
            raise ValueError("model_id is required for AnthropicProvider.")

        # More flexible model validation - just warn if not in known list
        if not any(config.model_id.startswith(m.split('-')[0] + '-' + m.split('-')[1]) for m in cls.KNOWN_MODELS):
            logger.warning(
                f"AnthropicProvider: model_id '{config.model_id}' may not be supported. "
                f"Known model families: claude-3, claude-2"
            )

    def _apply_rate_limit(self) -> None:
        """Apply rate limiting based on min_request_interval."""
        current_time = time.time()
        elapsed = current_time - self.last_request_time

        if elapsed < self.min_request_interval:
            sleep_time = self.min_request_interval - elapsed
            logger.debug(f"Rate limiting: sleeping for {sleep_time:.2f}s")
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def _prepare_payload(self, request: ModelRequest) -> Dict[str, Any]:
        """Prepare the JSON payload for the Anthropic API."""
        # Convert messages format
        if request.messages:
            messages = request.messages
        else:
            messages = [{"role": "user", "content": request.prompt}]

        payload = {
            "model": self.config.model_id,
            "messages": messages,
            "max_tokens": request.max_tokens if request.max_tokens is not None else self.config.max_tokens,
            "temperature": request.temperature if request.temperature is not None else self.config.temperature,
        }

        if request.system_prompt:
            payload["system"] = request.system_prompt

        # Merge any additional kwargs from the request
        if request.kwargs:
            payload.update(request.kwargs)

        return payload

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate response from Claude using synchronous requests."""
        logger.debug(f"🚀 Starting generate method for model: {self.config.model_id}")

        # Check if setup was called
        if self.session is None:
            logger.warning("⚠️ Session is None, calling _setup()")
            try:
                self._setup()
            except Exception as e:
                logger.error(f"❌ Setup failed in generate: {e}")
                raise ModelAPIError(f"Failed to setup provider: {str(e)}")

        if self.session is None:
            logger.error("❌ Session is still None after setup attempt!")
            raise ModelAPIError("AnthropicProvider session not initialized. Setup failed.")

        logger.debug(f"✅ Session is available: {type(self.session)}")

        self._apply_rate_limit()
        start_time = time.time()

        payload = self._prepare_payload(request)
        logger.debug(f"📝 Prepared payload with {len(payload)} fields")

        error_content: Optional[str] = None
        response_content: str = ""
        usage_data: Optional[Dict[str, int]] = None
        response_metadata: Dict[str, Any] = {}

        try:
            logger.debug(f"🌐 Making request to: {self.api_url}")

            api_response = self.session.post(
                self.api_url,
                json=payload,
                timeout=self.config.timeout
            )

            logger.debug(f"📨 Received response with status: {api_response.status_code}")

            if api_response.status_code == 429:
                raise ModelAPIRateLimitError("Anthropic API rate limit exceeded.")

            api_response.raise_for_status()

            data = api_response.json()

            if data.get("type") == "error":
                err = data.get("error", {})
                error_content = f"Anthropic API Error: {err.get('type')} - {err.get('message')}"
                logger.error(f"❌ API Error: {error_content}")
            elif data.get("content") and isinstance(data["content"], list) and len(data["content"]) > 0:
                # Extract text from the first content block
                response_content = data["content"][0].get("text", "")
                logger.debug(f"✅ Successfully extracted response: {len(response_content)} characters")
            else:
                error_content = "Anthropic API: Unexpected response structure."
                logger.error(f"❌ {error_content} Data: {data}")

            usage_data = data.get("usage")
            response_metadata = {
                "stop_reason": data.get("stop_reason"),
                "anthropic_model_id": data.get("model"),
                "id": data.get("id"),
            }

        except requests.exceptions.Timeout:
            error_content = f"Request to Anthropic API timed out after {self.config.timeout}s"
            logger.error(f"❌ Timeout: {error_content}")
            raise ModelAPIConnectionError(error_content)
        except requests.exceptions.ConnectionError as e:
            error_content = f"Connection error to Anthropic API: {str(e)}"
            logger.error(f"❌ Connection Error: {error_content}")
            raise ModelAPIConnectionError(error_content)
        except requests.exceptions.RequestException as e:
            error_content = f"Anthropic API request failed: {str(e)}"
            logger.error(f"❌ Request Error: {error_content}")
            if hasattr(e, 'response') and e.response is not None:
                logger.error(f"Error response status: {e.response.status_code}")
                logger.error(f"Error response body: {e.response.text}")
                try:
                    err_data = e.response.json()
                    if err_data.get("type") == "error" and err_data.get("error"):
                        error_content = f"Anthropic API Error: {err_data['error'].get('type')} - {err_data['error'].get('message')}"
                except ValueError:
                    pass
            raise ModelAPIError(error_content) from e
        except Exception as e:
            error_content = f"Unexpected error in AnthropicProvider: {str(e)}"
            logger.exception(f"❌ Unexpected error: {error_content}")

        latency = time.time() - start_time
        logger.debug(f"⏱️ Request completed in {latency:.2f} seconds")

        return ModelResponse(
            content=response_content,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata=response_metadata,
            error=error_content,
            latency=latency
        )

    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        """Async version using asyncio.to_thread."""
        logger.debug("🔄 Starting async generate...")
        try:
            return await asyncio.to_thread(self.generate, request)
        except Exception as e:
            logger.error(f"❌ Async generate error: {e}", exc_info=True)
            return ModelResponse(
                content="",
                model_id=self.config.model_id,
                provider=self.get_provider_name(),
                error=f"Async execution error: {str(e)}"
            )

    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        """Synchronous streaming generation (placeholder)."""
        logger.warning("⚠️ AnthropicProvider.stream is not implemented.")
        yield "Streaming not implemented."

    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Asynchronous streaming generation (placeholder)."""
        logger.warning("⚠️ AnthropicProvider.astream is not implemented.")
        yield "Async streaming not implemented."