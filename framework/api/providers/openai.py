# framework/api/providers/openai.py
import os
import time
import logging
import asyncio
import json
from typing import Dict, Any, Generator, AsyncGenerator, List, Optional

# Attempt to import OpenAI library
try:
    from openai import OpenAI, AsyncOpenAI
    import openai
except ImportError:
    OpenAI = None
    AsyncOpenAI = None
    openai = None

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


class OpenAIProvider(BaseModelProvider):
    """Provider for OpenAI's GPT models with proper error handling and session management."""

    DEFAULT_API_URL = "https://api.openai.com/v1"
    KNOWN_MODELS = [
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4-turbo",
        "gpt-4-turbo-preview",
        "gpt-4",
        "gpt-3.5-turbo",
        "gpt-3.5-turbo-instruct",
        "o1-preview",
        "o1-mini"
    ]

    def __init__(self, config: ModelConfig):
        self.client = None
        self.async_client = None
        self.api_key = None
        self.api_url = None
        self.last_request_time = 0
        self.min_request_interval = 0.1  # OpenAI has higher rate limits
        self._config_hash = None  # Track config changes
        super().__init__(config)

    def _setup(self) -> None:
        """Initialize OpenAI client with improved error handling."""
        if not OpenAI:
            raise ModelAPIError("OpenAIProvider: 'openai' library is required. Please install it.")

        # Check if we need to reinitialize due to config changes
        current_hash = hash(f"{self.config.provider}{self.config.model_id}{self.config.api_key}")
        if self._config_hash == current_hash and self.client:
            logger.debug("Using existing OpenAI client - config unchanged")
            return

        logger.info(f"Setting up OpenAIProvider for model: {self.config.model_id}")

        # Get and validate API key
        self.api_key = self._get_and_validate_api_key()
        self.api_url = self.config.api_url or self.DEFAULT_API_URL

        # Create clients
        self._create_clients()

        # Update config tracking
        self._config_hash = current_hash

        logger.info(f"✅ OpenAIProvider setup complete for {self.config.model_id}")

    def _get_and_validate_api_key(self) -> str:
        """Get API key from config and validate format."""
        api_key = self.config.api_key

        if not api_key:
            raise ModelAPIError(
                "OpenAI API key not found. Please provide api_key in the request."
            )

        api_key = api_key.strip()

        # Basic validation - ensure it looks like an API key
        if not api_key.startswith('sk-'):
            raise ModelAPIError(
                "Invalid OpenAI API key format. Key should start with 'sk-'"
            )

        if len(api_key) < 20:
            raise ModelAPIError(
                "Invalid OpenAI API key format. Key appears to be too short."
            )

        # Validate standard OpenAI key format
        if api_key.startswith('sk-proj-') or api_key.startswith('sk-'):
            logger.debug("✅ Standard OpenAI API key format detected")
        else:
            logger.warning(f"⚠️ Unusual API key format: {api_key[:6]}... - attempting to use anyway")

        logger.debug(f"✅ API key validated: {api_key[:10]}...{api_key[-4:]}")
        return api_key

    def _create_clients(self) -> None:
        """Create OpenAI sync and async clients."""
        try:
            common_kwargs = {
                "api_key": self.api_key,
                "base_url": self.api_url,
                "timeout": self.config.timeout,
                "max_retries": self.config.max_retries
            }

            self.client = OpenAI(**common_kwargs)
            self.async_client = AsyncOpenAI(**common_kwargs)

            logger.debug(f"✅ OpenAI clients created for {self.api_url}")

        except Exception as e:
            logger.error(f"Failed to create OpenAI clients: {e}")
            raise ModelAPIError(f"Failed to initialize OpenAI clients: {str(e)}") from e

    @classmethod
    def get_provider_name(cls) -> str:
        return "openai"

    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        """Validate OpenAI-specific configuration."""
        if not config.model_id:
            raise ValueError("model_id is required for OpenAIProvider.")

        # Warn about unknown models
        if config.model_id not in cls.KNOWN_MODELS:
            logger.warning(f"Unknown OpenAI model: {config.model_id}. Proceeding anyway.")

    def _apply_rate_limit(self) -> None:
        """Apply rate limiting."""
        current_time = time.time()
        elapsed = current_time - self.last_request_time

        if elapsed < self.min_request_interval:
            sleep_time = self.min_request_interval - elapsed
            logger.debug(f"Rate limiting: sleeping {sleep_time:.2f}s")
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def _prepare_messages(self, request: ModelRequest) -> List[Dict[str, str]]:
        """Prepare messages for OpenAI Chat Completions API."""
        messages = []

        # Add system message if provided
        if request.system_prompt:
            messages.append({
                "role": "system",
                "content": request.system_prompt
            })

        # Handle existing messages or create new user message
        if request.messages:
            messages.extend(request.messages)
        else:
            messages.append({
                "role": "user",
                "content": request.prompt
            })

        return messages

    def _prepare_payload(self, request: ModelRequest) -> Dict[str, Any]:
        """Prepare the payload for OpenAI API."""
        # Get effective temperature and max_tokens
        temperature = request.temperature if request.temperature is not None else self.config.temperature
        max_tokens = request.max_tokens if request.max_tokens is not None else self.config.max_tokens

        payload = {
            "model": self.config.model_id,
            "messages": self._prepare_messages(request),
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        # Add any provider-specific options
        payload.update(self.config.provider_options)

        logger.debug(f"OpenAI payload prepared: model={self.config.model_id}, messages={len(payload['messages'])}")
        return payload

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate response using OpenAI API."""
        if not self.client:
            raise ModelAPIError("OpenAI client not initialized. Call _setup() first.")

        self._apply_rate_limit()

        payload = self._prepare_payload(request)
        start_time = time.time()

        response_content = ""
        usage_data = {}
        error_detail = None

        try:
            logger.debug(f"Making OpenAI API request to {self.config.model_id}")

            response = self.client.chat.completions.create(**payload)

            # Extract content
            if response.choices and response.choices[0].message:
                response_content = response.choices[0].message.content or ""
            else:
                error_detail = APIErrorDetail(
                    message="No content in OpenAI response",
                    type="response_parsing_error"
                )

            # Extract usage information
            if response.usage:
                usage_data = {
                    "input_tokens": response.usage.prompt_tokens,
                    "output_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }

            logger.debug(f"✅ OpenAI API request successful, tokens: {usage_data}")

        except openai.AuthenticationError as e:
            error_detail = APIErrorDetail(
                message="OpenAI authentication failed. Check API key.",
                type="authentication_error",
                code="401"
            )
            raise ModelAPIError(error_detail.message) from e
        except openai.RateLimitError as e:
            error_detail = APIErrorDetail(
                message="OpenAI API rate limit exceeded",
                type="rate_limit_error",
                code="429"
            )
            raise ModelAPIRateLimitError(error_detail.message) from e
        except openai.APIConnectionError as e:
            error_detail = APIErrorDetail(
                message=f"OpenAI API connection failed: {str(e)}",
                type="connection_error"
            )
            raise ModelAPIConnectionError(error_detail.message) from e
        except openai.APIStatusError as e:
            error_detail = APIErrorDetail(
                message=f"OpenAI API error: {e.message}",
                type="api_error",
                code=str(e.status_code)
            )
            raise ModelAPIError(error_detail.message) from e
        except Exception as e:
            error_detail = APIErrorDetail(
                message=f"Unexpected OpenAI error: {str(e)}",
                type="unexpected_error"
            )
            logger.exception("Unexpected error in OpenAI provider")
            raise ModelAPIError(error_detail.message) from e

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
        """Async version using OpenAI async client."""
        if not self.async_client:
            raise ModelAPIError("OpenAI async client not initialized. Call _setup() first.")

        payload = self._prepare_payload(request)
        start_time = time.time()

        response_content = ""
        usage_data = {}
        error_detail = None

        try:
            logger.debug(f"Making async OpenAI API request to {self.config.model_id}")

            response = await self.async_client.chat.completions.create(**payload)

            # Extract content
            if response.choices and response.choices[0].message:
                response_content = response.choices[0].message.content or ""
            else:
                error_detail = APIErrorDetail(
                    message="No content in OpenAI response",
                    type="response_parsing_error"
                )

            # Extract usage information
            if response.usage:
                usage_data = {
                    "input_tokens": response.usage.prompt_tokens,
                    "output_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }

            logger.debug(f"✅ Async OpenAI API request successful, tokens: {usage_data}")

        except openai.AuthenticationError as e:
            error_detail = APIErrorDetail(
                message="OpenAI authentication failed. Check API key.",
                type="authentication_error",
                code="401"
            )
        except openai.RateLimitError as e:
            error_detail = APIErrorDetail(
                message="OpenAI API rate limit exceeded",
                type="rate_limit_error",
                code="429"
            )
        except openai.APIConnectionError as e:
            error_detail = APIErrorDetail(
                message=f"OpenAI API connection failed: {str(e)}",
                type="connection_error"
            )
        except openai.APIStatusError as e:
            error_detail = APIErrorDetail(
                message=f"OpenAI API error: {e.message}",
                type="api_error",
                code=str(e.status_code)
            )
        except Exception as e:
            error_detail = APIErrorDetail(
                message=f"Unexpected async OpenAI error: {str(e)}",
                type="unexpected_error"
            )
            logger.exception("Unexpected error in async OpenAI provider")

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

    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        """Streaming generation for OpenAI."""
        if not self.client:
            raise ModelAPIError("OpenAI client not initialized. Call _setup() first.")

        payload = self._prepare_payload(request)
        payload["stream"] = True

        try:
            logger.debug(f"Starting OpenAI streaming for {self.config.model_id}")

            stream = self.client.chat.completions.create(**payload)

            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"OpenAI streaming error: {e}")
            yield f"ERROR: {str(e)}"

    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Async streaming generation for OpenAI."""
        if not self.async_client:
            raise ModelAPIError("OpenAI async client not initialized. Call _setup() first.")

        payload = self._prepare_payload(request)
        payload["stream"] = True

        try:
            logger.debug(f"Starting async OpenAI streaming for {self.config.model_id}")

            stream = await self.async_client.chat.completions.create(**payload)

            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"Async OpenAI streaming error: {e}")
            yield f"ERROR: {str(e)}"

    def __del__(self):
        """Cleanup clients on deletion."""
        if self.client:
            try:
                self.client.close()
            except Exception:
                pass
        if self.async_client:
            try:
                asyncio.create_task(self.async_client.close())
            except Exception:
                pass