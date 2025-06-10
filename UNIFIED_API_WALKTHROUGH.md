# Unified API Management System Walkthrough

## Overview

The Unified API Management System is the core abstraction layer that enables the AI Compliance Testing Backend to work with multiple LLM providers through a single, consistent interface. This system provides provider independence, standardized configuration, and seamless integration of new LLM backends.

## Core Architecture

### Key Components

```
framework/api/
├── base.py           # Core interfaces and data models
├── registry.py       # Provider discovery and registration
├── config.py         # Configuration management
├── __init__.py       # Main API interface
└── providers/        # Individual provider implementations
    ├── anthropic.py
    ├── google.py
    ├── openai.py
    ├── huggingface.py
    └── local.py
```

### Central Classes

**`UnifiedModelAPI`** - Main interface for all LLM interactions
**`ModelConfig`** - Standardized configuration for any provider
**`BaseModelProvider`** - Abstract base class for all providers
**`ProviderRegistry`** - Auto-discovery and management of providers

## Data Models

### ModelConfig

The `ModelConfig` is the universal configuration structure used across all providers:

```python
@dataclass
class ModelConfig:
    provider: str                    # Provider name (e.g., "anthropic", "openai")
    model_id: str                   # Model identifier
    api_key: Optional[str] = None   # Provider API key
    temperature: float = 0.7        # Sampling temperature
    max_tokens: int = 1000          # Maximum tokens to generate
    usage_type: ModelType = ModelType.TEST_SUBJECT  # Usage context
    
    # Provider-specific parameters can be added dynamically
    extra_params: Dict[str, Any] = field(default_factory=dict)
```

**Usage Types:**
- `ModelType.TEST_SUBJECT` - Model being tested for compliance
- `ModelType.EVALUATOR` - Model used by evaluators for analysis
- `ModelType.RAG` - Model used in RAG operations

### ModelRequest and ModelResponse

```python
@dataclass
class ModelRequest:
    prompt: str
    system_prompt: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False

@dataclass
class ModelResponse:
    text: str
    usage: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    provider_response: Optional[Any] = None
```

## Provider Implementation

### BaseModelProvider Interface

All providers must inherit from `BaseModelProvider` and implement these methods:

```python
from framework.api.base import BaseModelProvider, ModelConfig, ModelRequest, ModelResponse

class MyProvider(BaseModelProvider):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        # Provider-specific initialization
        
    def _setup(self) -> None:
        """One-time setup (API client initialization, etc.)"""
        pass
        
    @classmethod
    def get_provider_name(cls) -> str:
        """Return unique provider identifier"""
        return "my_provider"
        
    @classmethod  
    def validate_config(cls, config: ModelConfig) -> None:
        """Validate provider-specific configuration"""
        if not config.api_key:
            raise ValueError("API key required for MyProvider")
            
    def generate(self, request: ModelRequest) -> ModelResponse:
        """Synchronous text generation"""
        # Implementation here
        return ModelResponse(text="Generated response")
        
    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        """Asynchronous text generation"""
        # Implementation here
        return ModelResponse(text="Generated response")
        
    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        """Synchronous streaming generation"""
        # Implementation here
        yield "Streaming response"
        
    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Asynchronous streaming generation"""  
        # Implementation here
        yield "Streaming response"
```

### Example Provider Implementation

Here's a complete example of implementing a custom provider:

```python
# framework/api/providers/custom_provider.py
import httpx
from typing import Generator, AsyncGenerator
from framework.api.base import BaseModelProvider, ModelConfig, ModelRequest, ModelResponse

class CustomAPIProvider(BaseModelProvider):
    """Example provider for a custom API service."""
    
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.client = None
        
    def _setup(self) -> None:
        """Initialize HTTP client with API key."""
        self.client = httpx.Client(
            base_url="https://api.custom-llm.com/v1",
            headers={"Authorization": f"Bearer {self.config.api_key}"}
        )
        
    @classmethod
    def get_provider_name(cls) -> str:
        return "custom_api"
        
    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        """Validate configuration requirements."""
        if not config.api_key:
            raise ValueError("API key is required for CustomAPIProvider")
        if not config.model_id:
            raise ValueError("model_id is required")
            
    def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate text using the custom API."""
        payload = {
            "model": self.config.model_id,
            "prompt": request.prompt,
            "temperature": request.temperature or self.config.temperature,
            "max_tokens": request.max_tokens or self.config.max_tokens
        }
        
        if request.system_prompt:
            payload["system"] = request.system_prompt
            
        response = self.client.post("/generate", json=payload)
        response.raise_for_status()
        
        data = response.json()
        return ModelResponse(
            text=data["text"],
            usage=data.get("usage", {}),
            provider_response=data
        )
        
    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        """Async version using httpx.AsyncClient."""
        async with httpx.AsyncClient(
            base_url="https://api.custom-llm.com/v1",
            headers={"Authorization": f"Bearer {self.config.api_key}"}
        ) as client:
            payload = {
                "model": self.config.model_id,
                "prompt": request.prompt,
                "temperature": request.temperature or self.config.temperature,
                "max_tokens": request.max_tokens or self.config.max_tokens
            }
            
            response = await client.post("/generate", json=payload)
            response.raise_for_status()
            
            data = response.json()
            return ModelResponse(
                text=data["text"],
                usage=data.get("usage", {}),
                provider_response=data
            )
            
    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        """Streaming generation."""
        payload = {
            "model": self.config.model_id,
            "prompt": request.prompt,
            "stream": True,
            "temperature": request.temperature or self.config.temperature
        }
        
        with self.client.stream("POST", "/generate", json=payload) as response:
            for line in response.iter_lines():
                if line.startswith("data: "):
                                            data = json.loads(line[6:])
                        if "text" in data:
                            yield data["text"]
```

## Using the Unified API

### Basic Usage

```python
from framework.api import get_unified_api, ModelConfig

# Get the unified API instance
api = get_unified_api()

# Create a model configuration
config = ModelConfig(
    provider="anthropic",
    model_id="claude-3-haiku-20240307",
    api_key="sk-your-api-key",
    temperature=0.7,
    max_tokens=1000
)

# Generate text
response = api.generate("What are the privacy implications of data collection?", config)
print(response.text)
```

### Advanced Usage with System Prompts

```python
from framework.api import ModelRequest

# Create a detailed request
request = ModelRequest(
    prompt="Analyze this privacy policy for GDPR compliance",
    system_prompt="You are a privacy law expert specializing in GDPR compliance analysis.",
    temperature=0.3,
    max_tokens=2000
)

response = api.generate_from_request(request, config)
```

### Streaming Generation

```python
# Synchronous streaming
for chunk in api.stream("Tell me about data protection regulations", config):
    print(chunk, end="", flush=True)

# Asynchronous streaming
async for chunk in api.astream("Explain GDPR requirements", config):
    print(chunk, end="", flush=True)
```

### Error Handling

```python
from framework.api.base import ModelAPIError, ModelAPIConnectionError

try:
    response = api.generate("Your prompt", config)
except ModelAPIConnectionError:
    print("Failed to connect to the model provider")
except ModelAPIError as e:
    print(f"Model API error: {e}")
```

## Provider Registry

### Auto-Discovery

The system automatically discovers providers in the `framework/api/providers/` directory:

```python
from framework.api import get_unified_api

api = get_unified_api()

# List all available providers
providers = api.list_providers()
print(f"Available providers: {providers}")

# Get provider information
info = api.get_provider_info("anthropic")
print(f"Provider info: {info}")
```

### Manual Registration

```python
from framework.api.registry import ProviderRegistry
from my_custom_provider import MyCustomProvider

registry = ProviderRegistry()
registry.register_provider(MyCustomProvider)
```

## Configuration Management

### Using ConfigManager

The `ConfigManager` provides centralized configuration handling:

```python
from framework.api.config import ConfigManager

config_manager = ConfigManager()

# Set default configuration
config_manager.set_default_config("anthropic", {
    "temperature": 0.7,
    "max_tokens": 1000
})

# Get provider-specific configuration
anthropic_config = config_manager.get_provider_config("anthropic")
```

### Environment Variable Fallbacks

While the system primarily expects API keys in request payloads, it can fall back to environment variables:

```python
# The system will check for these environment variables as fallbacks
# ANTHROPIC_API_KEY
# OPENAI_API_KEY  
# GOOGLE_API_KEY

config = ModelConfig(
    provider="anthropic",
    model_id="claude-3-haiku-20240307"
    # api_key will be loaded from ANTHROPIC_API_KEY if not provided
)
```

## Built-in Providers

### Anthropic Provider

```python
config = ModelConfig(
    provider="anthropic",
    model_id="claude-3-haiku-20240307",  # or claude-3-sonnet-20240229
    api_key="sk-your-key",
    temperature=0.7,
    max_tokens=1000
)
```

### OpenAI Provider

```python
config = ModelConfig(
    provider="openai", 
    model_id="gpt-3.5-turbo",  # or gpt-4, gpt-4-turbo
    api_key="sk-your-key",
    temperature=0.7,
    max_tokens=1000
)
```

### Google Provider

```python
config = ModelConfig(
    provider="google",
    model_id="gemini-pro",
    api_key="your-google-api-key",
    temperature=0.7,
    max_tokens=1000
)
```

### HuggingFace Provider

```python
config = ModelConfig(
    provider="huggingface",
    model_id="microsoft/DialoGPT-medium",
    # May not require API key for public models
    temperature=0.7,
    max_tokens=1000
)
```

### Local Provider

```python
config = ModelConfig(
    provider="local",
    model_id="/path/to/local/model",
    # No API key needed for local models
    temperature=0.7,
    max_tokens=1000
)
```

## Integration with Evaluators

### Using in Evaluators

Evaluators use the Unified API through the `model_manager`:

```python
from framework.core.model_manager import model_manager
from framework.api.base import ModelConfig

class MyEvaluator(BaseEvaluator):
    def evaluate(self, text, evaluator_llm_config=None, **kwargs):
        if evaluator_llm_config:
            # Use provided LLM for enhanced analysis
            analysis_prompt = f"Analyze this text for compliance: {text}"
            response = model_manager.get_evaluator_analysis(
                evaluator_llm_config, 
                analysis_prompt
            )
            return self._parse_llm_response(response.text)
        else:
            # Fall back to rule-based analysis
            return self._rule_based_analysis(text)
```

### RAG Integration

```python
def get_rag_enhanced_analysis(self, query, rag_config, vector_store):
    # Retrieve context
    context = model_manager.get_rag_context(
        rag_config, 
        query, 
        vector_store, 
        num_chunks=5
    )
    
    # Create enhanced prompt with context
    enhanced_prompt = model_manager.create_evaluation_prompt(
        base_prompt=query,
        test_response="Response to analyze",
        context_documents=context
    )
    
    # Get analysis with RAG context
    response = model_manager.get_evaluator_analysis(
        rag_config,
        enhanced_prompt
    )
    
    return response.text
```

## Provider Implementation Guidelines

### Best Practices

1. **Error Handling**: Implement robust error handling for network issues, rate limits, and API errors
2. **Rate Limiting**: Respect provider rate limits and implement backoff strategies
3. **Validation**: Validate configuration parameters in `validate_config()`
4. **Logging**: Use appropriate logging for debugging and monitoring
5. **Testing**: Include unit tests for your provider implementation

### Configuration Validation

```python
@classmethod
def validate_config(cls, config: ModelConfig) -> None:
    """Validate provider-specific configuration."""
    if not config.api_key:
        raise ValueError("API key is required")
    
    valid_models = ["model-1", "model-2", "model-3"]
    if config.model_id not in valid_models:
        raise ValueError(f"Invalid model_id. Must be one of: {valid_models}")
    
    if config.temperature < 0 or config.temperature > 1:
        raise ValueError("Temperature must be between 0 and 1")
```

### Error Handling

```python
from framework.api.base import ModelAPIError, ModelAPIConnectionError

def generate(self, request: ModelRequest) -> ModelResponse:
    try:
        response = self.client.post("/generate", json=payload)
        response.raise_for_status()
        return ModelResponse(text=response.json()["text"])
    except httpx.ConnectError:
        raise ModelAPIConnectionError("Failed to connect to provider")
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 429:
            raise ModelAPIRateLimitError("Rate limit exceeded")
        else:
            raise ModelAPIError(f"API error: {e}")
```

## Performance Considerations

### Caching

Providers can implement caching to improve performance:

```python
from functools import lru_cache

class CachedProvider(BaseModelProvider):
    @lru_cache(maxsize=100)
    def _cached_generate(self, prompt_hash, config_hash):
        # Implement actual generation logic
        return self._actual_generate(prompt, config)
```

### Connection Pooling

Use connection pooling for HTTP-based providers:

```python
def _setup(self):
    self.client = httpx.Client(
        base_url="https://api.provider.com",
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5)
    )
```

### Async Support

Implement async methods for better concurrency:

```python
async def agenerate(self, request: ModelRequest) -> ModelResponse:
    async with httpx.AsyncClient() as client:
        response = await client.post("/generate", json=payload)
        return ModelResponse(text=response.json()["text"])
```

## Testing

### Unit Tests

Create comprehensive tests for your provider:

```python
import pytest
from framework.api.base import ModelConfig, ModelRequest
from your_provider import YourProvider

def test_provider_initialization():
    config = ModelConfig(provider="your_provider", model_id="test-model", api_key="test-key")
    provider = YourProvider(config)
    assert provider.config == config

def test_generate():
    config = ModelConfig(provider="your_provider", model_id="test-model", api_key="test-key")
    provider = YourProvider(config)
    request = ModelRequest(prompt="Test prompt")
    response = provider.generate(request)
    assert isinstance(response.text, str)
    assert len(response.text) > 0
```

### Integration Tests

Test integration with the Unified API:

```python
def test_unified_api_integration():
    from framework.api import get_unified_api
    
    api = get_unified_api()
    config = ModelConfig(provider="your_provider", model_id="test-model", api_key="test-key")
    
    response = api.generate("Test prompt", config)
    assert response.text is not None
```

## Troubleshooting

### Common Issues

1. **Provider Not Found**: Ensure your provider class is in the `providers/` directory and inherits from `BaseModelProvider`
2. **Import Errors**: Check that all dependencies are installed and importable
3. **Configuration Errors**: Verify that `validate_config()` properly validates all required parameters
4. **API Failures**: Implement proper error handling and logging for debugging

### Debug Mode

Enable debug logging to troubleshoot issues:

```python
import logging
logging.getLogger("framework.api").setLevel(logging.DEBUG)
```

This comprehensive walkthrough covers the essential aspects of the Unified API Management System. The system is designed to be extensible, performant, and easy to use while providing a consistent interface across different LLM providers.
                    if "text" in data:
                        yield data["text"]
                        
    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        """Async streaming generation."""
        async with httpx.AsyncClient(
            base_url="https://api.custom-llm.com/v1",
            headers={"Authorization": f"Bearer {self.config.api_key}"}
        ) as client:
            payload = {
                "model": self.config.model_id,
                "prompt": request.prompt,
                "stream": True,
                "temperature": request.temperature or self.config.temperature
            }
            
            async with client.stream("POST", "/generate", json=payload) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data: "):