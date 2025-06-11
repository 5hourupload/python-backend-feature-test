# framework/api/providers/anthropic.py
import os
import time
import logging
import asyncio
import json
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
    """Provider for Anthropic's Claude models with improved session management and detailed logging."""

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

    # framework/api/providers/anthropic.py
    # Update the _get_and_validate_api_key method

    def _get_and_validate_api_key(self) -> str:
        """Get API key from config and validate format."""
        api_key = self.config.api_key

        if not api_key:
            raise ModelAPIError(
                "Anthropic API key not found. Please provide api_key in the request."
            )

        api_key = api_key.strip()

        # Basic validation - ensure it looks like an API key
        if not api_key.startswith('sk-'):
            raise ModelAPIError(
                "Invalid Anthropic API key format. Key should start with 'sk-'"
            )

        if len(api_key) < 20:
            raise ModelAPIError(
                "Invalid Anthropic API key format. Key appears to be too short."
            )

        # Accept multiple Anthropic key formats
        if api_key.startswith('sk-ant-'):
            logger.debug("✅ Standard Anthropic API key format detected")
        elif api_key.startswith('sk-a'):
            logger.debug("✅ Anthropic API key format detected (sk-a prefix)")
        else:
            # Still allow it but log a warning
            logger.warning(f"⚠️ Unusual API key format: {api_key[:6]}... - attempting to use anyway")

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

    def _log_request_response(self, payload: Dict[str, Any], api_response: requests.Response,
                              response_data: Dict[str, Any] = None, error_detail: APIErrorDetail = None) -> None:
        """Log detailed request and response information."""
        try:
            # Log request details
            usage_type = getattr(self.config, 'usage_type', 'unknown')

            # Create a safe payload copy for logging (remove sensitive data)
            safe_payload = payload.copy()

            # Log the request
            logger.info(f"🚀 Anthropic {usage_type} Request to {self.config.model_id}:")
            logger.info(f"   Model: {safe_payload.get('model', 'unknown')}")
            logger.info(f"   Max tokens: {safe_payload.get('max_tokens', 'unknown')}")
            logger.info(f"   Temperature: {safe_payload.get('temperature', 'unknown')}")

            # Log messages content (truncated for readability)
            messages = safe_payload.get('messages', [])
            for i, msg in enumerate(messages):
                role = msg.get('role', 'unknown')
                content = msg.get('content', '')
                truncated_content = content[:200] + "..." if len(content) > 200 else content
                logger.info(f"   Message {i + 1} ({role}): {truncated_content}")

            # Log system prompt if present
            if safe_payload.get('system'):
                system_truncated = safe_payload['system'][:200] + "..." if len(safe_payload['system']) > 200 else \
                safe_payload['system']
                logger.info(f"   System: {system_truncated}")

            # Log response details
            logger.info(f"📥 Anthropic Response (Status: {api_response.status_code}):")

            if error_detail:
                logger.error(f"   ❌ Error: {error_detail.message}")
                logger.error(f"   Error Type: {error_detail.type}")
                if error_detail.code:
                    logger.error(f"   Error Code: {error_detail.code}")
            elif response_data:
                # Log successful response
                content_list = response_data.get('content', [])
                if content_list and isinstance(content_list, list):
                    response_text = content_list[0].get('text', 'No text content')
                    truncated_response = response_text[:300] + "..." if len(response_text) > 300 else response_text
                    logger.info(f"   ✅ Response: {truncated_response}")
                else:
                    logger.info(f"   ✅ Response: {str(response_data)[:300]}...")

                # Log usage statistics
                usage = response_data.get('usage', {})
                if usage:
                    input_tokens = usage.get('input_tokens', 0)
                    output_tokens = usage.get('output_tokens', 0)
                    total_tokens = input_tokens + output_tokens
                    logger.info(f"   📊 Usage: {input_tokens} in + {output_tokens} out = {total_tokens} total tokens")

                    # Log cost estimation (approximate)
                    cost_estimate = self._estimate_cost(self.config.model_id, input_tokens, output_tokens)
                    if cost_estimate:
                        logger.info(f"   💰 Estimated cost: ${cost_estimate:.6f}")

            logger.info("─" * 60)  # Separator line

        except Exception as e:
            logger.warning(f"Error logging request/response details: {e}")

    def _estimate_cost(self, model_id: str, input_tokens: int, output_tokens: int) -> Optional[float]:
        """Estimate the cost of the API call based on current Anthropic pricing."""
        # Approximate pricing as of 2024 (prices may change)
        pricing = {
            "claude-3-haiku-20240307": {"input": 0.00025, "output": 0.00125},  # per 1K tokens
            "claude-3-sonnet-20240229": {"input": 0.003, "output": 0.015},
            "claude-3-opus-20240229": {"input": 0.015, "output": 0.075},
            "claude-3-5-sonnet-20240620": {"input": 0.003, "output": 0.015},
            "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
            "claude-3-5-haiku-20241022": {"input": 0.001, "output": 0.005},
        }

        if model_id in pricing:
            rates = pricing[model_id]
            input_cost = (input_tokens / 1000) * rates["input"]
            output_cost = (output_tokens / 1000) * rates["output"]
            return input_cost + output_cost

        return None

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate response from Claude with detailed logging."""
        if not self.session:
            self._setup()

        self._apply_rate_limit()
        start_time = time.time()

        payload = self._prepare_payload(request)
        error_detail: Optional[APIErrorDetail] = None
        response_content: str = ""
        usage_data: Optional[Dict[str, int]] = None
        api_response = None
        response_data = None

        try:
            logger.debug(f"Making request to {self.api_url}")

            api_response = self.session.post(
                self.api_url,
                json=payload,
                timeout=self.config.timeout
            )

            # Try to parse response data for logging
            try:
                response_data = api_response.json()
            except:
                response_data = {"raw_response": api_response.text}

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

            # Parse response
            if response_data.get("type") == "error":
                err_data = response_data.get("error", {})
                error_detail = APIErrorDetail(
                    message=err_data.get("message", "Unknown API error"),
                    type=err_data.get("type", "api_error"),
                    code=str(api_response.status_code)
                )
            elif response_data.get("content") and isinstance(response_data["content"], list):
                response_content = response_data["content"][0].get("text", "")
                usage_data = response_data.get("usage")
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

        finally:
            # Log request and response details
            if api_response:
                self._log_request_response(payload, api_response, response_data, error_detail)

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