# framework/api/providers/google.py
import os
import time
import logging
import asyncio
from typing import Dict, Any, Generator, AsyncGenerator, Optional, List

# Import Google GenAI unified SDK - updated for new API structure
try:
    from google import genai
    from google.genai.types import GenerateContentConfig
except ImportError:
    genai = None
    GenerateContentConfig = None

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
    Provider for Google's Generative AI models using the unified GenAI SDK.
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self._client = None
        
    def _setup(self) -> None:
        """Provider-specific setup (authentication, client initialization, etc.)."""
        # Setup is handled in _get_client method
        pass
        
    def _get_client(self, api_key: str):
        """Get or create the Google GenAI client."""
        if self._client is None:
            try:
                # Create client with API key - updated for new API
                self._client = genai.Client(api_key=api_key)
                logger.info("Google GenAI client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Google GenAI client: {e}")
                raise ModelAPIConnectionError(f"Failed to initialize Google GenAI client: {e}")
        return self._client
    
    def _create_generation_config(self, config: ModelConfig) -> Optional[GenerateContentConfig]:
        """Create a GenerateContentConfig from ModelConfig."""
        try:
            generation_config = {}
            
            # Set temperature if provided
            if hasattr(config, 'temperature') and config.temperature is not None:
                generation_config['temperature'] = config.temperature
            
            # Set max_tokens if provided
            if hasattr(config, 'max_tokens') and config.max_tokens is not None:
                generation_config['max_output_tokens'] = config.max_tokens
            
            # Add provider-specific options
            if config.provider_options:
                if 'top_p' in config.provider_options:
                    generation_config['top_p'] = config.provider_options['top_p']
                if 'top_k' in config.provider_options:
                    generation_config['top_k'] = config.provider_options['top_k']
            
            # Return None if no config, otherwise create GenerateContentConfig
            if not generation_config:
                return None
                
            return GenerateContentConfig(**generation_config)
            
        except Exception as e:
            logger.error(f"Failed to create GenerateContentConfig: {e}")
            return None
    
    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate text using Google's Generative AI."""
        try:
            # Validate required fields
            if not self.config.api_key:
                raise ModelAPIError("API key is required for Google GenAI")
            
            if not self.config.model_id:
                raise ModelAPIError("Model ID is required for Google GenAI")
            
            # Get client instance
            client = self._get_client(self.config.api_key)
            
            # Google GenAI configuration - account for thoughts tokens
            generation_config = {
                "temperature": self.config.temperature,
                "top_p": getattr(self.config, 'top_p', 1.0),
                "top_k": getattr(self.config, 'top_k', None),
                "candidate_count": 1,
                # Increase max_tokens significantly for evaluator requests to account for thoughts tokens
                "max_output_tokens": max(self.config.max_tokens * 2, 4000) if self.config.usage_type.value == "evaluator" else self.config.max_tokens,
                "stop_sequences": getattr(self.config, 'stop_sequences', None),
            }
            
            # Generate response using the correct API structure
            start_time = time.time()
            response = client.models.generate_content(
                model=self.config.model_id,
                contents=request.prompt,
                config=generation_config
            )
            end_time = time.time()
            
            # Add debugging to understand response structure
            logger.info(f"🔍 Google API Response Debug:")
            logger.info(f"   Response type: {type(response)}")
            logger.info(f"   Has text attr: {hasattr(response, 'text')}")
            logger.info(f"   Has candidates attr: {hasattr(response, 'candidates')}")
            logger.info(f"   Has usage_metadata attr: {hasattr(response, 'usage_metadata')}")
            
            if hasattr(response, 'candidates'):
                logger.info(f"   Candidates length: {len(response.candidates) if response.candidates else 0}")
                if response.candidates:
                    candidate = response.candidates[0]
                    logger.info(f"   First candidate type: {type(candidate)}")
                    logger.info(f"   Candidate has content attr: {hasattr(candidate, 'content')}")
                    logger.info(f"   Candidate has parts attr: {hasattr(candidate, 'parts')}")
            
            # Extract content with better error handling
            content = None
            finish_reason = None
            
            # Try multiple extraction methods
            if hasattr(response, 'text') and response.text:
                content = response.text.strip()
                logger.info(f"✅ Extracted content via response.text: {len(content)} chars")
            elif hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                finish_reason = getattr(candidate, 'finish_reason', None)
                
                logger.info(f"🔍 Candidate finish_reason: {finish_reason}")
                
                # Handle specific finish reasons
                if finish_reason and hasattr(finish_reason, 'name'):
                    if finish_reason.name == 'MAX_TOKENS':
                        raise ModelAPIError(
                            f"Google GenAI hit token limit. Consider increasing max_tokens for evaluator requests. "
                            f"Current usage: {getattr(response.usage_metadata, 'total_token_count', 'unknown')} tokens"
                        )
                    elif finish_reason.name in ['SAFETY', 'BLOCKED']:
                        raise ModelAPIError(
                            f"Google GenAI response blocked due to safety filters: {finish_reason.name}"
                        )
                
                # Try to extract from candidate content
                if hasattr(candidate, 'content') and candidate.content:
                    if hasattr(candidate.content, 'parts') and candidate.content.parts:
                        for part in candidate.content.parts:
                            if hasattr(part, 'text') and part.text:
                                content = part.text.strip()
                                logger.info(f"✅ Extracted content via candidate.content.parts[].text: {len(content)} chars")
                                break
                    elif hasattr(candidate.content, 'text') and candidate.content.text:
                        content = candidate.content.text.strip()
                        logger.info(f"✅ Extracted content via candidate.content.text: {len(content)} chars")

            if not content:
                # Log detailed response structure for debugging
                logger.error(f"❌ No text content found in Google response:")
                logger.error(f"   Response: {response}")
                logger.error(f"   Candidates: {response.candidates if hasattr(response, 'candidates') else 'None'}")
                raise ModelAPIError(
                    "No text content found in Google GenAI response. Check model availability and API configuration."
                )
            
            # Create usage metadata
            usage = None
            if hasattr(response, 'usage_metadata'):
                usage_meta = response.usage_metadata
                logger.info(f"🔍 Google Usage Metadata Debug:")
                logger.info(f"   Usage metadata type: {type(usage_meta)}")
                logger.info(f"   Has prompt_token_count: {hasattr(usage_meta, 'prompt_token_count')}")
                logger.info(f"   Has candidates_token_count: {hasattr(usage_meta, 'candidates_token_count')}")
                logger.info(f"   Has total_token_count: {hasattr(usage_meta, 'total_token_count')}")
                
                prompt_tokens = getattr(usage_meta, 'prompt_token_count', 0)
                completion_tokens = getattr(usage_meta, 'candidates_token_count', 0)
                total_tokens = getattr(usage_meta, 'total_token_count', 0)
                
                # Handle None values explicitly
                prompt_tokens = prompt_tokens if prompt_tokens is not None else 0
                completion_tokens = completion_tokens if completion_tokens is not None else 0
                total_tokens = total_tokens if total_tokens is not None else 0
                
                logger.info(f"   Parsed tokens - Prompt: {prompt_tokens}, Completion: {completion_tokens}, Total: {total_tokens}")
                
                usage = {
                    'prompt_tokens': prompt_tokens,
                    'completion_tokens': completion_tokens,
                    'total_tokens': total_tokens
                }
            else:
                logger.warning("❌ No usage_metadata found in Google response")
            
            return ModelResponse(
                content=content,
                provider="google",
                model_id=self.config.model_id,
                usage=usage,
                latency=end_time - start_time
            )
            
        except Exception as e:
            logger.error(f"Error generating content with Google GenAI: {e}")
            
            # Handle specific error types
            if "quota" in str(e).lower() or "rate" in str(e).lower():
                raise ModelAPIRateLimitError(f"Rate limit exceeded: {e}")
            elif "authentication" in str(e).lower() or "api key" in str(e).lower():
                raise ModelAPIError(f"Authentication error: {e}")
            elif "not found" in str(e).lower():
                raise ModelAPIError(f"Model not found: {e}")
            else:
                raise ModelAPIError(f"Google GenAI error: {e}")
    
    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        """Async version of generate."""
        # For now, use synchronous version in a thread pool
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.generate, request)
    
    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        """Generate streaming text using Google's Generative AI."""
        try:
            # Validate required fields
            if not self.config.api_key:
                raise ModelAPIError("API key is required for Google GenAI")
            
            if not self.config.model_id:
                raise ModelAPIError("Model ID is required for Google GenAI")
            
            # Get client instance
            client = self._get_client(self.config.api_key)
            
            # Create generation config
            generation_config = self._create_generation_config(self.config)
            
            # Generate streaming response with correct API structure
            response_stream = client.models.generate_content_stream(
                model=self.config.model_id,
                contents=request.prompt,
                config=generation_config
            )
            
            for chunk in response_stream:
                # Extract text from chunk
                if hasattr(chunk, 'text'):
                    yield chunk.text
                else:
                    yield ""
            
        except Exception as e:
            logger.error(f"Error in streaming generation with Google GenAI: {e}")
            
            # Handle specific error types
            if "quota" in str(e).lower() or "rate" in str(e).lower():
                raise ModelAPIRateLimitError(f"Rate limit exceeded: {e}")
            elif "authentication" in str(e).lower() or "api key" in str(e).lower():
                raise ModelAPIError(f"Authentication error: {e}")
            elif "not found" in str(e).lower():
                raise ModelAPIError(f"Model not found: {e}")
            else:
                raise ModelAPIError(f"Google GenAI error: {e}")
    
    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Async version of stream."""
        # For now, use synchronous version in a thread pool
        loop = asyncio.get_event_loop()
        
        def sync_generator():
            return self.stream(request)
        
        # Convert sync generator to async
        sync_gen = await loop.run_in_executor(None, sync_generator)
        
        for chunk in sync_gen:
            yield chunk
    
    def get_provider_info(self) -> Dict[str, Any]:
        """Get information about the Google GenAI provider."""
        return {
            "name": "Google GenAI",
            "version": "1.21.1",
            "description": "Google's unified Generative AI SDK",
            "supported_models": [
                "gemini-2.0-flash",
                "gemini-2.0-flash-exp",
                "gemini-2.0-pro",
                "gemini-2.0-pro-exp",
                "gemini-1.5-flash",
                "gemini-1.5-pro",
                "gemini-pro",
                "gemini-pro-vision"
            ],
            "capabilities": ["text_generation", "streaming", "async"],
            "configuration_options": {
                "temperature": {"type": "float", "default": 0.7, "min": 0.0, "max": 1.0},
                "max_tokens": {"type": "int", "default": 1000, "min": 1},
                "top_p": {"type": "float", "default": 0.9, "min": 0.0, "max": 1.0},
                "top_k": {"type": "int", "default": 40, "min": 1}
            }
        }
    
    @classmethod
    def get_provider_name(cls) -> str:
        """Return the provider identifier."""
        return "google"
    
    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        """Validate provider-specific configuration."""
        if not config.api_key:
            raise ValueError("API key is required for Google GenAI")
        if not config.model_id:
            raise ValueError("Model ID is required for Google GenAI")