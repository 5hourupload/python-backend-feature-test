import os
import logging
import time
from typing import Dict, Any, Generator, AsyncGenerator, Optional, List

# Attempt to import Google Generative AI library
try:
    import google.generativeai as genai
except ImportError:
    genai = None # Placeholder if not installed

from ..base import (
    BaseModelProvider,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ModelAPIError,
    ModelAPIConnectionError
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
            # Some Google Cloud environments might use default credentials without explicit key
            logger.info("GoogleProvider: API key not explicitly provided in config or GOOGLE_API_KEY env var. "
                        "Attempting to use default credentials if available (e.g., on GCP).")
            # genai.configure will attempt to use default creds if api_key is None
            try:
                genai.configure(api_key=None) 
            except Exception as e:
                 # If default creds also fail (e.g. not on GCP, or no user login for ADC)
                 logger.error(f"GoogleProvider: API key not found and default credentials failed. Error: {e}")
                 raise ModelAPIError("GoogleProvider: API key not provided and default credentials failed to initialize.") from e
        else:
            genai.configure(api_key=api_key)
            
        try:
            # Model ID in ModelConfig should be like "gemini-pro", "gemini-1.5-flash-latest" etc.
            # For some specific tasks or versions, it might be "models/gemini-1.5-flash-latest"
            # The SDK typically handles "models/" prefix internally if needed.
            model_name_for_sdk = self.config.model_id
            if not model_name_for_sdk.startswith("models/"):
                 # Common practice is to use the model name directly, let SDK resolve
                 pass

            self.model_client = genai.GenerativeModel(model_name=model_name_for_sdk)
            logger.info(f"GoogleProvider: GenerativeModel client initialized for model {self.config.model_id}")
        except Exception as e:
            logger.error(f"GoogleProvider: Failed to initialize GenerativeModel for {self.config.model_id}. Error: {e}", exc_info=True)
            raise ModelAPIError(f"GoogleProvider: Failed to initialize GenerativeModel for {self.config.model_id}. Error: {str(e)}") from e

    @classmethod
    def get_provider_name(cls) -> str:
        return "google"

    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        if not config.model_id:
            raise ValueError("GoogleProvider: 'model_id' (e.g., 'gemini-pro') is required in ModelConfig.")
        # API key is checked in _setup (can come from env or default creds)

    def _prepare_generation_config(self, request: ModelRequest) -> Optional[genai.types.GenerationConfig]:
        gen_config_params = {}
        if request.max_tokens is not None or self.config.max_tokens is not None:
            gen_config_params["max_output_tokens"] = request.max_tokens if request.max_tokens is not None else self.config.max_tokens
        
        # Temperature: Gemini uses a scale of 0.0 to 1.0 (sometimes 2.0 for newest models, check docs)
        # ModelConfig.temperature default is 0.7
        effective_temp = request.temperature if request.temperature is not None else self.config.temperature
        if effective_temp is not None:
             gen_config_params["temperature"] = effective_temp

        # Top-P, Top-K (Example, check Gemini docs for exact parameter names if different)
        # Assuming provider_options might contain these if needed to be passed through.
        # Or request.kwargs if they are standard enough.
        if "top_p" in self.config.provider_options: gen_config_params["top_p"] = self.config.provider_options["top_p"]
        if "top_k" in self.config.provider_options: gen_config_params["top_k"] = self.config.provider_options["top_k"]
        
        # Override with request.kwargs if they exist (e.g. user passes top_p directly in generate call)
        if "top_p" in request.kwargs: gen_config_params["top_p"] = request.kwargs["top_p"]
        if "top_k" in request.kwargs: gen_config_params["top_k"] = request.kwargs["top_k"]
        
        # stop_sequences
        if "stop_sequences" in request.kwargs and isinstance(request.kwargs["stop_sequences"], list):
            gen_config_params["stop_sequences"] = request.kwargs["stop_sequences"]

        return genai.types.GenerationConfig(**gen_config_params) if gen_config_params else None

    def _parse_gemini_response(self, gemini_response) -> str:
        """Helper to parse the response from Gemini model."""
        try:
            # Handle cases where response might have parts or might be blocked
            if gemini_response.parts:
                return "".join(part.text for part in gemini_response.parts if hasattr(part, 'text'))
            # If no parts, check if the whole response has a text attribute directly (older API versions or simpler responses)
            elif hasattr(gemini_response, 'text'):
                return gemini_response.text
            else: # If response is blocked or empty
                if hasattr(gemini_response, 'prompt_feedback') and \
                   gemini_response.prompt_feedback.block_reason:
                    reason = gemini_response.prompt_feedback.block_reason
                    msg = f"Content generation blocked by Gemini API. Reason: {reason}."
                    if hasattr(gemini_response.prompt_feedback, 'block_reason_message') and \
                       gemini_response.prompt_feedback.block_reason_message:
                        msg += f" Message: {gemini_response.prompt_feedback.block_reason_message}"
                    logger.warning(msg)
                    return msg # Return the blocking reason as content for now
                return "" # Empty response
        except Exception as e:
            logger.error(f"GoogleProvider: Error parsing Gemini response content: {e}", exc_info=True)
            return f"Error parsing Gemini response: {str(e)}"


    def generate(self, request: ModelRequest) -> ModelResponse:
        if not self.model_client:
            raise ModelAPIError("GoogleProvider: Model client not initialized.")

        start_time = time.time()
        error_content: Optional[str] = None
        response_text: str = ""
        usage_data: Optional[Dict[str, int]] = None # Gemini API might provide token counts

        # Gemini prefers multi-turn chat history via `start_chat` or direct content if simple prompt.
        # For a simple prompt, pass it directly to generate_content.
        # If request.messages is provided, this should ideally be handled by starting a chat.
        # For now, this provider will focus on direct prompt via request.prompt.
        # A more advanced version would handle request.messages for chat models.
        
        prompt_to_send = request.prompt
        if request.system_prompt:
            # Gemini's new API (v1beta+) supports system instructions
            # For older models or if not using the chat interface, prepend to prompt.
            # self.model_client here is GenerativeModel, not ChatSession.
            # System prompt for GenerativeModel is set at model initialization or via specific API.
            # For now, we assume it's part of the prompt or handled by a Chat-specific provider.
            # logger.warning("GoogleProvider: System prompt provided but current implementation sends it as part of main prompt for non-chat interface.")
            # prompt_to_send = f"{request.system_prompt}\n\n{request.prompt}"
            # Update: As of google-generativeai 0.4+, system_instruction can be part of GenerativeModel
            # But it's set during model init. For now, let's assume user includes it in prompt if needed,
            # or we enhance provider to re-init model with system_instruction if it changes.
            # For simplicity, we'll pass it as part of the contents if a system role is present in messages.
             pass


        contents_to_send: List[Dict[str, Any]] = []
        if request.messages:
            # Convert ModelRequest messages to Gemini's content format
            # Gemini uses 'user' and 'model' roles.
            for msg in request.messages:
                role = msg.get("role")
                if role == "assistant": role = "model" # Map assistant to model
                if role not in ["user", "model"]:
                    logger.warning(f"GoogleProvider: Skipping message with unsupported role: {role}")
                    continue
                contents_to_send.append({"role": role, "parts": [{"text": msg.get("content","")}]})
            if not contents_to_send and request.prompt: # Fallback to prompt if messages were empty or all skipped
                 contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]
        else: # Default to using request.prompt
            contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]
        
        if not contents_to_send or not contents_to_send[0]["parts"][0]["text"]:
            return ModelResponse(content="", model_id=self.config.model_id, provider=self.get_provider_name(), error="Empty prompt provided to GoogleProvider.")

        gen_config = self._prepare_generation_config(request)

        try:
            # Safety settings can also be configured here if needed
            # safety_settings = [...]
            api_response = self.model_client.generate_content(
                contents=contents_to_send, # Pass the prepared contents
                generation_config=gen_config,
                # stream=False by default
            )
            response_text = self._parse_gemini_response(api_response)
            
            # Token count: For some models, this might be available.
            # Example: api_response.usage_metadata.prompt_token_count, api_response.usage_metadata.candidates_token_count
            if hasattr(api_response, 'usage_metadata') and api_response.usage_metadata:
                usage_data = {
                    "input_tokens": api_response.usage_metadata.prompt_token_count,
                    "output_tokens": api_response.usage_metadata.candidates_token_count # Sum if multiple candidates
                }


        except Exception as e:
            logger.error(f"GoogleProvider: Error during Gemini API call: {e}", exc_info=True)
            error_content = str(e)
            # Check for specific Google API errors if possible, e.g., GRPC errors
            if "API key not valid" in str(e):
                error_content = "Google API key not valid. Please check your key."
                # Potentially re-raise as a more specific error if needed
            elif "permission" in str(e).lower() or "denied" in str(e).lower():
                 error_content = f"Permission denied by Google API: {str(e)}"


        latency = time.time() - start_time
        return ModelResponse(
            content=response_text,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata={"latency_seconds": latency}, # Any other metadata from api_response can go here
            error=error_content,
            latency=latency
        )

    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        # google.generativeai supports async via generate_content_async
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
                if role == "assistant": role = "model"
                if role not in ["user", "model"]: continue
                contents_to_send.append({"role": role, "parts": [{"text": msg.get("content","")}]})
            if not contents_to_send and request.prompt:
                 contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]
        else:
            contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]

        if not contents_to_send or not contents_to_send[0]["parts"][0]["text"]:
            return ModelResponse(content="", model_id=self.config.model_id, provider=self.get_provider_name(), error="Empty prompt provided to GoogleProvider.")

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
            error_content = str(e)

        latency = time.time() - start_time
        return ModelResponse(
            content=response_text,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage_data,
            metadata={"latency_seconds": latency},
            error=error_content,
            latency=latency
        )

    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        if not self.model_client:
            raise ModelAPIError("GoogleProvider: Model client not initialized.")

        contents_to_send: List[Dict[str, Any]] = []
        # Similar content preparation as in generate/agenerate
        if request.messages:
            for msg in request.messages:
                role = msg.get("role")
                if role == "assistant": role = "model"
                if role not in ["user", "model"]: continue
                contents_to_send.append({"role": role, "parts": [{"text": msg.get("content","")}]})
            if not contents_to_send and request.prompt:
                 contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]
        else:
            contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]

        if not contents_to_send or not contents_to_send[0]["parts"][0]["text"]:
            yield "ERROR: Empty prompt provided to GoogleProvider."
            return

        gen_config = self._prepare_generation_config(request)
        
        try:
            stream_response = self.model_client.generate_content(
                contents=contents_to_send,
                generation_config=gen_config,
                stream=True
            )
            for chunk in stream_response:
                yield self._parse_gemini_response(chunk) # Parse each chunk
        except Exception as e:
            logger.error(f"GoogleProvider: Error during streaming Gemini API call: {e}", exc_info=True)
            yield f"ERROR: {str(e)}"


    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        if not self.model_client:
            raise ModelAPIError("GoogleProvider: Model client not initialized.")
        
        contents_to_send: List[Dict[str, Any]] = []
        # Similar content preparation
        if request.messages:
            for msg in request.messages:
                role = msg.get("role")
                if role == "assistant": role = "model"
                if role not in ["user", "model"]: continue
                contents_to_send.append({"role": role, "parts": [{"text": msg.get("content","")}]})
            if not contents_to_send and request.prompt:
                 contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]
        else:
            contents_to_send = [{"role": "user", "parts": [{"text": request.prompt}]}]

        if not contents_to_send or not contents_to_send[0]["parts"][0]["text"]:
            yield "ERROR: Empty prompt provided to GoogleProvider."
            return
            
        gen_config = self._prepare_generation_config(request)

        try:
            async_stream_response = await self.model_client.generate_content_async(
                contents=contents_to_send,
                generation_config=gen_config,
                stream=True # This should make it an AsyncIterable[glm.GenerateContentResponse]
            )
            async for chunk in async_stream_response:
                yield self._parse_gemini_response(chunk)
        except Exception as e:
            logger.error(f"GoogleProvider: Error during async streaming Gemini API call: {e}", exc_info=True)
            yield f"ERROR: {str(e)}"
```
