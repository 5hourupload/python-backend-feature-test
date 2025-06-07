# framework/api/providers/anthropic.py
import os
import time
import logging
import asyncio
from typing import Dict, Any, Generator, AsyncGenerator, List, Optional

import requests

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


class AnthropicProvider(BaseModelProvider):
    """Provider for Anthropic's Claude models with improved session management."""

    DEFAULT_API_URL = "https://api.anthropic.com/v1/messages"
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
        self.session = None
        self.api_key = None
        self.api_url = None
        self.last_request_time = 0
        self.min_request_interval = 0.5
        self._config_hash = None  # Track config changes
        super().__init__(config)

    def _setup(self) -> None:
        """Initialize Anthropic client with improved error handling."""
        # Check if we need to reinitialize due to config changes
        current_hash = hash(f"{self.config.provider}{self.config.model_id}{self.config.api_key}")
        if self._config_hash == current_hash and self.session:
            logger.debug("Using existing session - config unchanged")
            return

        logger.info(f"Setting up AnthropicProvider for model: {self.config.model_id}")

        # Get and validate API key
        self.api_key = self._get_and_validate_api_key()
        self.api_url = self.config.api_url or self.DEFAULT_API_URL

        # Create new session
        self._create_session()

        # Update config tracking
        self._config_hash = current_hash

        logger.info(f"✅ AnthropicProvider setup complete for {self.config.model_id}")

    def _get_and_validate_api_key(self) -> str:
        """Get API key from multiple sources and validate format."""
        # Priority order: config -> ANTHROPIC_API_KEY -> CLAUDE_API_KEY
        api_key = (
                self.config.api_key or
                os.environ.get("ANTHROPIC_API_KEY") or
                os.environ.get("CLAUDE_API_KEY")
        )

        if not api_key:
            raise ModelAPIError(
                "Anthropic API key not found. Set ANTHROPIC_API_KEY environment variable "
                "or provide api_key in configuration."
            )

        api_key = api_key.strip()

        # Validate format
        if not (api_key.startswith('sk-ant-') and len(api_key) > 20):
            raise ModelAPIError(
                "Invalid Anthropic API key format. Key should start with 'sk-ant-'"
            )

        logger.debug(f"✅ API key validated: {api_key[:10]}...{api_key[-4:]}")
        return api_key

    def _create_session(self) -> None:
        """Create a new requests session with proper headers."""
        if self.session:
            self.session.close()

        self.session = requests.Session()
        self.session.headers.update({
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "x-api-key": self.api_key
        })

        # Configure retries
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        retry_strategy = Retry(
            total=self.config.max_retries,
            backoff_factor=self.config.retry_delay,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    @classmethod
    def get_provider_name(cls) -> str:
        return "anthropic"

    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        """Validate Anthropic-specific configuration."""
        if not config.model_id:
            raise ValueError("model_id is required for AnthropicProvider.")

    def _apply_rate_limit(self) -> None:
        """Apply rate limiting."""
        current_time = time.time()
        elapsed = current_time - self.last_request_time

        if elapsed < self.min_request_interval:
            sleep_time = self.min_request_interval - elapsed
            logger.debug(f"Rate limiting: sleeping {sleep_time:.2f}s")
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def _prepare_payload(self, request: ModelRequest) -> Dict[str, Any]:
        """Prepare the JSON payload for the Anthropic API."""
        messages = request.messages or [{"role": "user", "content": request.prompt}]

        payload = {
            "model": self.config.model_id,
            "messages": messages,
            "max_tokens": request.max_tokens or self.config.max_tokens,
            "temperature": request.temperature if request.temperature is not None else self.config.temperature,
        }

        if request.system_prompt:
            payload["system"] = request.system_prompt

        # Add any additional kwargs
        payload.update(request.kwargs)

        return payload

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate response from Claude."""
        if not self.session:
            self._setup()

        self._apply_rate_limit()
        start_time = time.time()

        payload = self._prepare_payload(request)
        error_detail: Optional[APIErrorDetail] = None
        response_content: str = ""
        usage_data: Optional[Dict[str, int]] = None

        try:
            logger.debug(f"Making request to {self.api_url}")

            api_response = self.session.post(
                self.api_url,
                json=payload,
                timeout=self.config.timeout
            )

            # Handle specific error codes
            if api_response.status_code == 401:
                error_detail = APIErrorDetail(
                    message="Authentication failed. Check API key.",
                    type="authentication_error",
                    code="401"
                )
                raise ModelAPIError(error_detail.message)
            elif api_response.status_code == 429:
                raise ModelAPIRateLimitError("Anthropic API rate limit exceeded")

            api_response.raise_for_status()
            data = api_response.json()

            # Parse response
            if data.get("type") == "error":
                err_data = data.get("error", {})
                error_detail = APIErrorDetail(
                    message=err_data.get("message", "Unknown API error"),
                    type=err_data.get("type", "api_error"),
                    code=str(api_response.status_code)
                )
            elif data.get("content") and isinstance(data["content"], list):
                response_content = data["content"][0].get("text", "")
                usage_data = data.get("usage")
            else:
                error_detail = APIErrorDetail(
                    message="Unexpected response structure from Anthropic API",
                    type="response_parsing_error"
                )

        except requests.exceptions.Timeout:
            error_detail = APIErrorDetail(
                message=f"Request timeout after {self.config.timeout}s",
                type="timeout_error",
                code="TIMEOUT"
            )
            raise ModelAPIConnectionError(error_detail.message)
        except requests.exceptions.RequestException as e:
            error_detail = APIErrorDetail(
                message=f"Request failed: {str(e)}",
                type="request_error"
            )
            raise ModelAPIError(error_detail.message) from e
        except Exception as e:
            error_detail = APIErrorDetail(
                message=f"Unexpected error: {str(e)}",
                type="unexpected_error"
            )
            logger.exception("Unexpected error in Anthropic provider")

        latency = time.time() - start_time

        return ModelResponse(
            content=response_content,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata={"latency_seconds": latency},
            error=error_detail,
            latency=latency
        )

    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        """Async version using asyncio.to_thread."""
        try:
            return await asyncio.to_thread(self.generate, request)
        except Exception as e:
            logger.error(f"Async generate error: {e}")
            return ModelResponse(
                content="",
                model_id=self.config.model_id,
                provider=self.get_provider_name(),
                error=APIErrorDetail(
                    message=f"Async execution error: {str(e)}",
                    type="async_error"
                )
            )

    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        """Streaming generation (placeholder)."""
        logger.warning("Streaming not implemented for Anthropic provider")
        response = self.generate(request)
        if response.error:
            yield f"ERROR: {response.error.message}"
        else:
            yield response.content

    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Async streaming generation (placeholder)."""
        logger.warning("Async streaming not implemented for Anthropic provider")
        response = await self.agenerate(request)
        if response.error:
            yield f"ERROR: {response.error.message}"
        else:
            yield response.content

    def __del__(self):
        """Cleanup session on deletion."""
        if self.session:
            try:
                self.session.close()
            except Exception:
                pass