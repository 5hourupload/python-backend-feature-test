import os
import logging
import time
from typing import Dict, Any, Generator, AsyncGenerator, Optional, List

# Attempt to import Google Generative AI library
try:
    import google.generativeai as genai
except ImportError:
    genai = None

from ..base import (
    BaseModelProvider,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ModelAPIError,
    ModelAPIConnectionError,
    APIErrorDetail
)

logger = logging.getLogger(__name__)


class GoogleProvider(BaseModelProvider):
    """
    Provider for Google's Generative AI models (e.g., Gemini).
    """

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.model_client = None

    def _setup(self) -> None:
        """Initialize the Google Generative AI client and configure API key."""
        if not genai:
            raise ModelAPIError("GoogleProvider: 'google-generativeai' library is required. Please install it.")

        api_key = self.config.api_key or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            logger.info("GoogleProvider: API key not explicitly provided. Attempting to use default credentials.")
            try:
                genai.configure(api_key=None)
            except Exception as e:
                logger.error(f"GoogleProvider: API key not found and default credentials failed. Error: {e}")
                raise ModelAPIError(
                    "GoogleProvider: API key not provided and default credentials failed to initialize.") from e
        else:
            genai.configure(api_key=api_key)

        try:
            model_name_for_sdk = self.config.model_id
            self.model_client = genai.GenerativeModel(model_name=model_name_for_sdk)
            logger.info(f"GoogleProvider: GenerativeModel client initialized for model {self.config.model_id}")
        except Exception as e:
            logger.error(f"GoogleProvider: Failed to initialize GenerativeModel for {self.config.model_id}. Error: {e}",
                         exc_info=True)
            raise ModelAPIError(
                f"GoogleProvider: Failed to initialize GenerativeModel for {self.config.model_id}. Error: {str(e)}") from e

    @classmethod
    def get_provider_name(cls) -> str:
        return "google"

    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        if not config.model_id:
            raise ValueError("GoogleProvider: 'model_id' (e.g., 'gemini-pro') is required in ModelConfig.")

    def _prepare_generation_config(self, request: ModelRequest) -> Optional[genai.types.GenerationConfig]:
        gen_config_params = {}
        if request.max_tokens is not None or self.config.max_tokens is not None:
            gen_config_params[
                "max_output_tokens"] = request.max_tokens if request.max_tokens is not None else self.config.max_tokens

        effective_temp = request.temperature if request.temperature is not None else self.config.temperature
        if effective_temp is not None:
            gen_config_params["temperature"] = effective_temp

        if "top_p" in self.config.provider_options:
            gen_config_params["top_p"] = self.config.provider_options["top_p"]
        if "top_k" in self.config.provider_options:
            gen_config_params["top_k"] = self.config.provider_options["top_k"]

        if "top_p" in request.kwargs:
            gen_config_params["top_p"] = request.kwargs["top_p"]
        if "top_k" in request.kwargs:
            gen_config_params["top_k"] = request.kwargs["top_k"]

        if "stop_sequences" in request.kwargs and isinstance(request.kwargs["stop_sequences"], list):
            gen_config_params["stop_sequences"] = request.kwargs["stop_sequences"]

        return genai.types.GenerationConfig(**gen_config_params) if gen_config_params else None

    def _parse_gemini_response(self, gemini_response) -> str:
        """Helper to parse the response from Gemini model."""
        try:
            if gemini_response.parts:
                return "".join(part.text for part in gemini_response.parts if hasattr(part, 'text'))
            elif hasattr(gemini_response, 'text'):
                return gemini_response.text
            else:
                if hasattr(gemini_response, 'prompt_feedback') and \
                        gemini_response.prompt_feedback.block_reason:
                    reason = gemini_response.prompt_feedback.block_reason
                    msg = f"Content generation blocked by Gemini API. Reason: {reason}."
                    if hasattr(gemini_response.prompt_feedback, 'block_reason_message') and \
                            gemini_response.prompt_feedback.block_reason_message:
                        msg += f" Message: {gemini_response.prompt_feedback.block_reason_message}"
                    logger.warning(msg)
                    return msg
                return ""
        except Exception as e:
            logger.error(f"GoogleProvider: Error parsing Gemini response content: {e}", exc_info=True)
            return f"Error parsing Gemini response: {str(e)}"

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not self.model_client:
            raise ModelAPIError("GoogleProvider: Model client not initialized.")

        start_time = time.time()
        error_content: Optional[str] = None
        response_text: str = ""
        usage_data: Optional[Dict[str, int]] = None

        contents_to_send: List[Dict[str, Any]] = []
        if request.messages:
            for msg in request.messages:
                role = msg.get("role")
                if role == "assistant":
                    role = "model"
                if role not in ["user", "model"]:
                    logger.warning(f"GoogleProvider: Skipping message with unsupported role: {role}")
                    continue
                contents_to_send.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
            if not contents_to_send and request.prompt:
                contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]
        else:
            contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]

        if not contents_to_send or not contents_to_send[0]["parts"][0]["text"]:
            return ModelResponse(
                content="",
                model_id=self.config.model_id,
                provider=self.get_provider_name(),
                error=APIErrorDetail(message="Empty prompt provided to GoogleProvider.", type="user_error")
            )

        gen_config = self._prepare_generation_config(request)

        try:
            api_response = self.model_client.generate_content(
                contents=contents_to_send,
                generation_config=gen_config,
            )
            response_text = self._parse_gemini_response(api_response)

            if hasattr(api_response, 'usage_metadata') and api_response.usage_metadata:
                usage_data = {
                    "input_tokens": api_response.usage_metadata.prompt_token_count,
                    "output_tokens": api_response.usage_metadata.candidates_token_count
                }

        except Exception as e:
            logger.error(f"GoogleProvider: Error during Gemini API call: {e}", exc_info=True)
            error_message = str(e)
            error_type = "api_error"
            error_code = None # Google's exceptions might have codes, but not easily accessible for all

            if isinstance(e, genai.types.generation_types.BlockedPromptException):
                error_message = "Content generation blocked by Google API due to prompt safety."
                error_type = "blocked_prompt_error"
            elif isinstance(e, genai.types.generation_types.StopCandidateException):
                 error_message = "Content generation stopped by Google API due to safety settings on response."
                 error_type = "blocked_response_error"
            elif "API key not valid" in str(e):
                error_message = "Google API key not valid. Please check your key."
                error_type = "authentication_error"
            elif "permission" in str(e).lower() or "denied" in str(e).lower():
                error_message = f"Permission denied by Google API: {str(e)}"
                error_type = "permission_error"
            # Add more specific Google API error types if needed

            error_detail = APIErrorDetail(message=error_message, type=error_type, code=error_code)

        latency = time.time() - start_time
        return ModelResponse(
            content=response_text,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata={"latency_seconds": latency}, # Consider removing if latency field in ModelResponse is sufficient
            error=error_detail,
            latency=latency
        )

    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        if not self.model_client:
            raise ModelAPIError("GoogleProvider: Model client not initialized.")

        start_time = time.time()
        error_detail: Optional[APIErrorDetail] = None
        response_text: str = ""
        usage_data: Optional[Dict[str, int]] = None

        contents_to_send: List[Dict[str, Any]] = []
        if request.messages:
            for msg in request.messages:
                role = msg.get("role")
                if role == "assistant":
                    role = "model"
                if role not in ["user", "model"]:
                    continue
                contents_to_send.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
            if not contents_to_send and request.prompt:
                contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]
        else:
            contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]

        if not contents_to_send or not contents_to_send[0]["parts"][0]["text"]:
            return ModelResponse(
                content="",
                model_id=self.config.model_id,
                provider=self.get_provider_name(),
                error=APIErrorDetail(message="Empty prompt provided to GoogleProvider.", type="user_error")
            )

        gen_config = self._prepare_generation_config(request)

        try:
            api_response = await self.model_client.generate_content_async(
                contents=contents_to_send,
                generation_config=gen_config,
            )
            response_text = self._parse_gemini_response(api_response)
            if hasattr(api_response, 'usage_metadata') and api_response.usage_metadata:
                usage_data = {
                    "input_tokens": api_response.usage_metadata.prompt_token_count,
                    "output_tokens": api_response.usage_metadata.candidates_token_count
                }
        except Exception as e:
            logger.error(f"GoogleProvider: Error during async Gemini API call: {e}", exc_info=True)
            # Similar error handling as in synchronous generate
            error_message = str(e)
            error_type = "api_error"
            error_code = None
            if isinstance(e, genai.types.generation_types.BlockedPromptException):
                error_message = "Content generation blocked by Google API due to prompt safety."
                error_type = "blocked_prompt_error"
            elif isinstance(e, genai.types.generation_types.StopCandidateException):
                 error_message = "Content generation stopped by Google API due to safety settings on response."
                 error_type = "blocked_response_error"
            elif "API key not valid" in str(e):
                error_message = "Google API key not valid. Please check your key."
                error_type = "authentication_error"
            elif "permission" in str(e).lower() or "denied" in str(e).lower():
                error_message = f"Permission denied by Google API: {str(e)}"
                error_type = "permission_error"
            error_detail = APIErrorDetail(message=error_message, type=error_type, code=error_code)

        latency = time.time() - start_time
        return ModelResponse(
            content=response_text,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata={"latency_seconds": latency}, # Consider removing
            error=error_detail,
            latency=latency
        )

    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        if not self.model_client:
            # This case should ideally not yield an error string directly,
            # but ModelResponse is not suitable for a generator's immediate error.
            # For now, this remains, but a more robust solution might involve
            # how the UnifiedModelAPI handles stream setup failures.
            yield "ERROR: GoogleProvider: Model client not initialized."
            # raise ModelAPIError("GoogleProvider: Model client not initialized.") # Alternative
            return

        contents_to_send: List[Dict[str, Any]] = []
        if request.messages:
            for msg in request.messages:
                role = msg.get("role")
                if role == "assistant":
                    role = "model"
                if role not in ["user", "model"]:
                    continue
                contents_to_send.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
            if not contents_to_send and request.prompt:
                contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]
        else:
            contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]

        if not contents_to_send or not contents_to_send[0]["parts"][0]["text"]:
            # Similar to above, direct error yield.
            yield "ERROR: APIErrorDetail: Empty prompt provided to GoogleProvider."
            return

        gen_config = self._prepare_generation_config(request)

        try:
            stream_response = self.model_client.generate_content(
                contents=contents_to_send,
                generation_config=gen_config,
                stream=True
            )
            for chunk in stream_response:
                parsed_content = self._parse_gemini_response(chunk)
                # Check if parsed_content itself indicates an error (e.g., from _parse_gemini_response for blocked content)
                if "Content generation blocked" in parsed_content: # Heuristic
                    # Yielding an error detail as string here is tricky.
                    # The caller of stream expects string content or string errors.
                    yield f"ERROR: {parsed_content}" # Send the error message from parsing
                    return # Stop streaming
                yield parsed_content
        except Exception as e:
            logger.error(f"GoogleProvider: Error during streaming Gemini API call: {e}", exc_info=True)
            # Constructing APIErrorDetail here, but yielding its message.
            error_message = str(e)
            error_type = "api_error"
            # (Similar logic as in generate/agenerate for specific Google exceptions if applicable to stream)
            # For simplicity, using a generic error message for stream exceptions for now.
            yield f"ERROR: APIErrorDetail: {error_message}"


    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        if not self.model_client:
            # Similar to sync stream, direct error yield for now.
            yield "ERROR: GoogleProvider: Model client not initialized."
            # raise ModelAPIError("GoogleProvider: Model client not initialized.")
            return

        contents_to_send: List[Dict[str, Any]] = []
        if request.messages:
            for msg in request.messages:
                role = msg.get("role")
                if role == "assistant":
                    role = "model"
                if role not in ["user", "model"]:
                    continue
                contents_to_send.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
            if not contents_to_send and request.prompt:
                contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]
        else:
            contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]

        if not contents_to_send or not contents_to_send[0]["parts"][0]["text"]:
            yield "ERROR: APIErrorDetail: Empty prompt provided to GoogleProvider."
            return

        gen_config = self._prepare_generation_config(request)

        try:
            async_stream_response = await self.model_client.generate_content_async(
                contents=contents_to_send,
                generation_config=gen_config,
                stream=True
            )
            async for chunk in async_stream_response:
                parsed_content = self._parse_gemini_response(chunk)
                if "Content generation blocked" in parsed_content: # Heuristic
                    yield f"ERROR: {parsed_content}"
                    return # Stop streaming
                yield parsed_content
        except Exception as e:
            logger.error(f"GoogleProvider: Error during async streaming Gemini API call: {e}", exc_info=True)
            error_message = str(e)
            # (Similar logic for specific Google exceptions if applicable)
            yield f"ERROR: APIErrorDetail: {error_message}"