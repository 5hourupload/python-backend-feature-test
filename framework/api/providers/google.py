# framework/api/providers/google.py
import os
import time
import logging
import asyncio
from typing import Dict, Any, Generator, AsyncGenerator, Optional, List

# Attempt to import new Google GenAI library
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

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


class GoogleProvider(BaseModelProvider):
    """
    Provider for Google's Generative AI models (e.g., Gemini) using the new unified SDK.
    Updated to use google-genai instead of deprecated google-generativeai.
    """

    KNOWN_MODELS = [
        "gemini-2.0-flash-001",
        "gemini-2.0-flash-thinking-001",
        "gemini-1.5-pro",
        "gemini-1.5-flash",
        "gemini-pro",
        "gemini-pro-vision"
    ]

    def __init__(self, config: ModelConfig):
        self.client = None
        self.api_key = None
        self.last_request_time = 0
        self.min_request_interval = 0.2  # Google has rate limits
        self._config_hash = None  # Track config changes
        super().__init__(config)

    def _setup(self) -> None:
        """Initialize the Google GenAI client and configure API key."""
        if not genai or not types:
            raise ModelAPIError(
                "GoogleProvider: 'google-genai' library is required. "
                "Please install it with: pip install google-genai"
            )

        # Check if we need to reinitialize due to config changes
        current_hash = hash(f"{self.config.provider}{self.config.model_id}{self.config.api_key}")
        if self._config_hash == current_hash and self.client:
            logger.debug("Using existing Google client - config unchanged")
            return

        logger.info(f"Setting up GoogleProvider for model: {self.config.model_id}")

        # Get and validate API key
        self.api_key = self._get_and_validate_api_key()

        # Create client
        self._create_client()

        # Update config tracking
        self._config_hash = current_hash

        logger.info(f"✅ GoogleProvider setup complete for {self.config.model_id}")

    def _get_and_validate_api_key(self) -> str:
        """Get API key from config and validate format."""
        api_key = self.config.api_key or os.environ.get("GOOGLE_API_KEY")

        if not api_key:
            raise ModelAPIError(
                "Google API key not found. Please provide api_key in the request or set GOOGLE_API_KEY environment variable."
            )

        api_key = api_key.strip()

        # Basic validation for Google API key format
        if len(api_key) < 20:
            raise ModelAPIError(
                "Invalid Google API key format. Key appears to be too short."
            )

        logger.debug(f"✅ Google API key validated: {api_key[:10]}...{api_key[-4:]}")
        return api_key

    def _create_client(self) -> None:
        """Create Google GenAI client."""
        try:
            # Check if this is for Vertex AI (enterprise) or Gemini API (developer)
            use_vertex_ai = self.config.provider_options.get("use_vertex_ai", False)

            if use_vertex_ai:
                # For Vertex AI
                project_id = self.config.provider_options.get("project_id")
                location = self.config.provider_options.get("location", "us-central1")

                if not project_id:
                    raise ModelAPIError("project_id is required for Vertex AI usage")

                self.client = genai.Client(
                    vertexai=True,
                    project=project_id,
                    location=location
                )
                logger.debug(f"✅ Google Vertex AI client created for project {project_id}")
            else:
                # For Gemini Developer API
                self.client = genai.Client(api_key=self.api_key)
                logger.debug("✅ Google Gemini API client created")

        except Exception as e:
            logger.error(f"Failed to create Google client: {e}")
            raise ModelAPIError(f"Failed to initialize Google client: {str(e)}") from e

    @classmethod
    def get_provider_name(cls) -> str:
        return "googleai"

    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        """Validate Google-specific configuration."""
        if not config.model_id:
            raise ValueError("GoogleProvider: 'model_id' (e.g., 'gemini-2.0-flash-001') is required in ModelConfig.")

        # Warn about unknown models
        if config.model_id not in cls.KNOWN_MODELS:
            logger.warning(f"Unknown Google model: {config.model_id}. Proceeding anyway.")

        # Validate Vertex AI specific options
        if config.provider_options.get("use_vertex_ai") and not config.provider_options.get("project_id"):
            raise ValueError("project_id is required when use_vertex_ai is True")

    def _apply_rate_limit(self) -> None:
        """Apply rate limiting."""
        current_time = time.time()
        elapsed = current_time - self.last_request_time

        if elapsed < self.min_request_interval:
            sleep_time = self.min_request_interval - elapsed
            logger.debug(f"Rate limiting: sleeping {sleep_time:.2f}s")
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def _prepare_content(self, request: ModelRequest) -> str:
        """Prepare content for Google API."""
        content_parts = []

        # Add system instruction as part of content if provided
        if request.system_prompt:
            content_parts.append(f"System Instructions: {request.system_prompt}\n\n")

        # Add the main prompt
        content_parts.append(request.prompt)

        return "".join(content_parts)

    def _prepare_config(self, request: ModelRequest) -> types.GenerateContentConfig:
        """Prepare GenerateContentConfig for Google API."""
        # Get effective temperature and max_tokens
        temperature = request.temperature if request.temperature is not None else self.config.temperature
        max_tokens = request.max_tokens if request.max_tokens is not None else self.config.max_tokens

        config_kwargs = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }

        # Add system instruction if provided
        if request.system_prompt:
            config_kwargs["system_instruction"] = request.system_prompt

        # Add any provider-specific options
        for key, value in self.config.provider_options.items():
            if key not in ["use_vertex_ai", "project_id", "location"]:  # Skip client setup options
                config_kwargs[key] = value

        return types.GenerateContentConfig(**config_kwargs)

    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate response using Google GenAI API."""
        if not self.client:
            raise ModelAPIError("Google client not initialized. Call _setup() first.")

        self._apply_rate_limit()

        content = self._prepare_content(request)
        config = self._prepare_config(request)
        start_time = time.time()

        response_content = ""
        usage_data = {}
        error_detail = None

        try:
            logger.debug(f"Making Google API request to {self.config.model_id}")

            response = self.client.models.generate_content(
                model=self.config.model_id,
                contents=content,
                config=config
            )

            # Extract content using the .text property
            response_content = response.text or ""

            # Try to extract usage information if available
            if hasattr(response, 'usage') and response.usage:
                usage_data = {
                    "input_tokens": getattr(response.usage, 'prompt_tokens', 0),
                    "output_tokens": getattr(response.usage, 'completion_tokens', 0),
                    "total_tokens": getattr(response.usage, 'total_tokens', 0)
                }

            logger.debug(f"✅ Google API request successful, response length: {len(response_content)}")

        except Exception as e:
            error_message = str(e).lower()

            if "api_key" in error_message or "authentication" in error_message:
                error_detail = APIErrorDetail(
                    message="Google authentication failed. Check API key.",
                    type="authentication_error",
                    code="401"
                )
                raise ModelAPIError(error_detail.message) from e
            elif "quota" in error_message or "rate" in error_message:
                error_detail = APIErrorDetail(
                    message="Google API rate limit or quota exceeded",
                    type="rate_limit_error",
                    code="429"
                )
                raise ModelAPIRateLimitError(error_detail.message) from e
            elif "connection" in error_message or "network" in error_message:
                error_detail = APIErrorDetail(
                    message=f"Google API connection failed: {str(e)}",
                    type="connection_error"
                )
                raise ModelAPIConnectionError(error_detail.message) from e
            else:
                error_detail = APIErrorDetail(
                    message=f"Google API error: {str(e)}",
                    type="api_error"
                )
                logger.exception("Google API error")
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
        """Async version using asyncio.to_thread."""
        try:
            logger.debug(f"Running async Google API request for {self.config.model_id}")
            return await asyncio.to_thread(self.generate, request)
        except Exception as e:
            logger.error(f"Async Google generate error: {e}")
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
        """Streaming generation for Google."""
        if not self.client:
            raise ModelAPIError("Google client not initialized. Call _setup() first.")

        content = self._prepare_content(request)
        config = self._prepare_config(request)

        try:
            logger.debug(f"Starting Google streaming for {self.config.model_id}")

            # Use the streaming method
            stream = self.client.models.generate_content_stream(
                model=self.config.model_id,
                contents=content,
                config=config
            )

            for chunk in stream:
                if hasattr(chunk, 'text') and chunk.text:
                    yield chunk.text

        except Exception as e:
            logger.error(f"Google streaming error: {e}")
            yield f"ERROR: {str(e)}"

    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Async streaming generation for Google."""
        try:
            logger.debug(f"Starting async Google streaming for {self.config.model_id}")

            # Since Google's new SDK might not have native async streaming,
            # we'll run the sync streaming in a thread
            def _sync_stream():
                return list(self.stream(request))

            chunks = await asyncio.to_thread(_sync_stream)
            for chunk in chunks:
                yield chunk

        except Exception as e:
            logger.error(f"Async Google streaming error: {e}")
            yield f"ERROR: {str(e)}"

    def __del__(self):
        """Cleanup on deletion."""
        # Google client doesn't require explicit cleanup
        pass