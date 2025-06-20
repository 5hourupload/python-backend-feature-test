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
            
            # Create generation config
            generation_config = self._create_generation_config(self.config)
            
            # Generate response using the correct API structure
            start_time = time.time()
            response = client.models.generate_content(
                model=self.config.model_id,
                contents=request.prompt,
                config=generation_config
            )
            end_time = time.time()
            
            # Extract text content
            if hasattr(response, 'text'):
                generated_text = response.text
            else:
                raise ModelAPIError("No text content found in response")
            
            # Create usage metadata
            usage = None
            if hasattr(response, 'usage_metadata'):
                usage = {
                    'prompt_tokens': getattr(response.usage_metadata, 'prompt_token_count', 0),
                    'completion_tokens': getattr(response.usage_metadata, 'candidates_token_count', 0),
                    'total_tokens': getattr(response.usage_metadata, 'total_token_count', 0)
                }
            
            return ModelResponse(
                content=generated_text,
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