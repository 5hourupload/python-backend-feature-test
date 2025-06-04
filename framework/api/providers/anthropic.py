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
    ModelAPIRateLimitError,
    APIErrorDetail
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
        self.session = None
        self.async_client = None
        self.api_key = None
        self.api_url = None
        self.last_request_time = 0
        self.min_request_interval = 0.5
        self._setup_complete = False
        super().__init__(config)

    def _setup(self) -> None:
        """Initialize Anthropic client and validate config."""
        if self._setup_complete:
            logger.debug(f"AnthropicProvider already set up for model: {self.config.model_id}")
            return

        logger.info(f"Setting up AnthropicProvider for model: {self.config.model_id}")

        # Enhanced API key retrieval with detailed logging
        self.api_key = self._get_api_key()
        if not self.api_key:
            logger.error("❌ No API key found from any source")
            raise ModelAPIError(
                "Anthropic API key not found. Please set ANTHROPIC_API_KEY or CLAUDE_API_KEY environment variable "
                "or provide api_key in the configuration."
            )

        # Validate API key format
        if not self._validate_api_key_format(self.api_key):
            logger.error(
                f"❌ API key format appears invalid. Length: {len(self.api_key)}, Starts with: {self.api_key[:10]}...")
            raise ModelAPIError(
                "Anthropic API key format appears invalid. It should start with 'sk-ant-' and be properly formatted."
            )

        logger.info(f"✅ API key validated. Length: {len(self.api_key)}, Prefix: {self.api_key[:10]}...")

        self.api_url = self.config.api_url or self.DEFAULT_API_URL

        # Create session - this is critical
        try:
            logger.debug("Creating requests session...")
            self.session = requests.Session()
            self.session.headers.update({
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "x-api-key": self.api_key
            })
            logger.debug(f"✅ AnthropicProvider session created successfully")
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

        self._setup_complete = True
        logger.debug(f"✅ AnthropicProvider setup complete for model {self.config.model_id}")

    def _get_api_key(self) -> Optional[str]:
        """Get API key from multiple sources with detailed logging."""
        api_key = None
        source = None

        # 1. Check config first
        if self.config.api_key:
            api_key = self.config.api_key.strip()
            source = "ModelConfig"
            logger.debug(f"API key found in ModelConfig (length: {len(api_key)})")

        # 2. Check ANTHROPIC_API_KEY environment variable
        if not api_key:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if api_key:
                api_key = api_key.strip()
                source = "ANTHROPIC_API_KEY env var"
                logger.debug(f"API key found in ANTHROPIC_API_KEY environment variable (length: {len(api_key)})")

        # 3. Check CLAUDE_API_KEY environment variable (fallback)
        if not api_key:
            api_key = os.environ.get("CLAUDE_API_KEY")
            if api_key:
                api_key = api_key.strip()
                source = "CLAUDE_API_KEY env var"
                logger.debug(f"API key found in CLAUDE_API_KEY environment variable (length: {len(api_key)})")

        if api_key:
            logger.info(f"✅ API key loaded from: {source}")
            # Mask the key for logging
            masked_key = api_key[:10] + "..." + api_key[-4:] if len(api_key) > 14 else "***"
            logger.debug(f"API key preview: {masked_key}")
        else:
            logger.error("❌ No API key found in any location:")
            logger.error("  - ModelConfig.api_key: Not provided")
            logger.error(f"  - ANTHROPIC_API_KEY env: {'Set' if os.environ.get('ANTHROPIC_API_KEY') else 'Not set'}")
            logger.error(f"  - CLAUDE_API_KEY env: {'Set' if os.environ.get('CLAUDE_API_KEY') else 'Not set'}")

        return api_key

    def _validate_api_key_format(self, api_key: str) -> bool:
        """Validate that the API key has the expected format."""
        if not api_key:
            return False

        # Anthropic API keys typically start with 'sk-ant-' and are longer than 20 characters
        if api_key.startswith('sk-ant-') and len(api_key) > 20:
            return True

        # Log the issue for debugging
        logger.warning(f"API key format validation failed:")
        logger.warning(f"  - Starts with 'sk-ant-': {api_key.startswith('sk-ant-')}")
        logger.warning(f"  - Length > 20: {len(api_key) > 20} (actual length: {len(api_key)})")

        return False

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

        # Ensure setup is complete
        if not self._setup_complete or self.session is None:
            logger.debug("⚠️ Setup not complete or session is None, calling _setup()")
            try:
                self._setup()
            except Exception as e:
                logger.error(f"❌ Setup failed in generate: {e}")
                raise ModelAPIError(f"Failed to setup provider: {str(e)}")

        logger.debug(f"✅ Session is available and setup complete")

        # Verify API key is still in session headers
        if "x-api-key" not in self.session.headers:
            logger.error("❌ x-api-key header missing from session!")
            raise ModelAPIError("API key not found in session headers")

        # Log API key status (masked)
        session_key = self.session.headers.get("x-api-key", "")
        masked_session_key = session_key[:10] + "..." + session_key[-4:] if len(session_key) > 14 else "***"
        logger.debug(f"Session API key: {masked_session_key}")

        self._apply_rate_limit()
        start_time = time.time()

        payload = self._prepare_payload(request)
        logger.debug(f"📝 Prepared payload with {len(payload)} fields")

        error_detail: Optional[APIErrorDetail] = None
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

            if api_response.status_code == 401:
                logger.error("❌ Authentication failed - checking API key...")
                logger.error(f"Request headers contained x-api-key: {'x-api-key' in self.session.headers}")
                try:
                    error_response = api_response.json()
                    logger.error(f"Anthropic error response: {error_response}")
                except:
                    logger.error(f"Could not parse error response: {api_response.text}")

                raise ModelAPIError(f"Authentication failed: {api_response.text}")

            if api_response.status_code == 429:
                raise ModelAPIRateLimitError("Anthropic API rate limit exceeded.")

            api_response.raise_for_status()

            data = api_response.json()

            if data.get("type") == "error":
                err_data = data.get("error", {})
                error_detail = APIErrorDetail(
                    message=err_data.get('message', 'Unknown Anthropic API error'),
                    type=err_data.get('type'),
                    code=str(api_response.status_code) if hasattr(api_response, 'status_code') else None
                )
                logger.error(f"❌ API Error: {error_detail.message}")
            elif data.get("content") and isinstance(data["content"], list) and len(data["content"]) > 0:
                # Extract text from the first content block
                response_content = data["content"][0].get("text", "")
                logger.debug(f"✅ Successfully extracted response: {len(response_content)} characters")
            else:
                error_detail = APIErrorDetail(
                    message="Anthropic API: Unexpected response structure.",
                    type="response_parsing_error",
                    details={"response_data": data}
                )
                logger.error(f"❌ {error_detail.message} Data: {data}")

            usage_data = data.get("usage")
            response_metadata = {
                "stop_reason": data.get("stop_reason"),
                "anthropic_model_id": data.get("model"),
                "id": data.get("id"),
            }

        except requests.exceptions.Timeout:
            error_detail = APIErrorDetail(
                message=f"Request to Anthropic API timed out after {self.config.timeout}s",
                type="timeout_error",
                code="TIMEOUT"
            )
            logger.error(f"❌ Timeout: {error_detail.message}")
            raise ModelAPIConnectionError(error_detail.message)
        except requests.exceptions.ConnectionError as e:
            error_detail = APIErrorDetail(
                message=f"Connection error to Anthropic API: {str(e)}",
                type="connection_error"
            )
            logger.error(f"❌ Connection Error: {error_detail.message}")
            raise ModelAPIConnectionError(error_detail.message)
        except requests.exceptions.RequestException as e:
            err_msg = f"Anthropic API request failed: {str(e)}"
            err_code = str(e.response.status_code) if hasattr(e, 'response') and e.response is not None else None
            err_type = "request_exception"
            details = {}
            if hasattr(e, 'response') and e.response is not None:
                logger.error(f"Error response status: {e.response.status_code}")
                logger.error(f"Error response body: {e.response.text}")
                details["response_body"] = e.response.text[:500]  # Limit size
                try:
                    err_data_resp = e.response.json()
                    if err_data_resp.get("type") == "error" and err_data_resp.get("error"):
                        err_msg = err_data_resp['error'].get('message', err_msg)
                        err_type = err_data_resp['error'].get('type', err_type)
                except ValueError:
                    pass  # Not a JSON response
            error_detail = APIErrorDetail(message=err_msg, code=err_code, type=err_type, details=details)
            logger.error(f"❌ Request Error: {error_detail.message}")
            raise ModelAPIError(error_detail.message) from e

        except Exception as e:
            error_detail = APIErrorDetail(
                message=f"Unexpected error in AnthropicProvider: {str(e)}",
                type="unexpected_error"
            )
            logger.exception(f"❌ Unexpected error: {error_detail.message}")

        latency = time.time() - start_time
        logger.debug(f"⏱️ Request completed in {latency:.2f} seconds")

        return ModelResponse(
            content=response_content,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata=response_metadata,
            error=error_detail,
            latency=latency
        )

    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        """Async version using asyncio.to_thread."""
        logger.debug("🔄 Starting async generate...")
        try:
            return await asyncio.to_thread(self.generate, request)
        except Exception as e:
            logger.error(f"❌ Async generate error: {e}", exc_info=True)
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
        """Synchronous streaming generation (placeholder)."""
        logger.warning("⚠️ AnthropicProvider.stream is not implemented.")
        yield "Streaming not implemented."

    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Asynchronous streaming generation (placeholder)."""
        logger.warning("⚠️ AnthropicProvider.astream is not implemented.")
        yield "Async streaming not implemented."