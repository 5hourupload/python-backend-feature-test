import logging
from typing import Dict, Type, Optional, Union, List, Any
import inspect # Added for get_provider_info

# Core components from siblings
from .base import (
    BaseModelProvider,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ModelType,
    ModelAPIError,
    ModelAPIConnectionError,
    ModelAPIRateLimitError,
    APIErrorDetail
)
from .registry import ProviderRegistry
from .config import ConfigManager

# To be defined: BaseLLMInterface and BaseRAGModel
# These will likely come from other parts of the framework.
# For now, we'll use placeholder base classes if they are not readily importable.
# This is a common issue when developing parts of a larger system.

try:
    from framework.core.base import BaseLLMInterface # Attempt to import
except ImportError:
    logger = logging.getLogger(__name__)
    logger.warning("BaseLLMInterface not found at framework.core.base. Using a placeholder.")
    class BaseLLMInterface: # Placeholder
        def generate_response(self, prompt: str, **kwargs) -> str:
            raise NotImplementedError
        @classmethod
        def get_name(cls) -> str:
            return "BaseLLMInterface_Placeholder"
        @classmethod
        def get_configuration_schema(cls) -> Dict[str, Any]:
            return {}


try:
    from framework.rag_backend.utils.base_rag_model import BaseRAGModel # Attempt to import
except ImportError:
    logger = logging.getLogger(__name__)
    logger.warning("BaseRAGModel not found at framework.rag_backend.utils.base_rag_model. Using a placeholder.")
    class BaseRAGModel: # Placeholder
        def generate_output(self, context_documents: List[str], query_text: str) -> str:
            raise NotImplementedError
        @classmethod
        def get_name(cls) -> str:
            return "BaseRAGModel_Placeholder"
        @classmethod
        def get_configuration_schema(cls) -> Dict[str, Any]:
            return {}


logger = logging.getLogger(__name__)

class UnifiedModelAPI:
    """Central interface for all model interactions."""

    def __init__(self):
        self.registry = ProviderRegistry()
        self.config_manager = ConfigManager()
        self._provider_cache: Dict[str, BaseModelProvider] = {}
        
        # Auto-discover and register providers
        self._discover_providers()

    def _discover_providers(self) -> None:
        """Auto-discover and register available providers."""
        try:
            from . import providers # providers is the subdirectory
            self.registry.auto_discover(providers)
        except ImportError as e:
            logger.error(f"Failed to import providers package for auto-discovery: {e}")


    def get_provider(self, config: Union[ModelConfig, Dict[str, Any]]) -> BaseModelProvider:
        """Get or create a provider instance."""
        if isinstance(config, dict):
            # If it's a dict, try to fill in missing details from ConfigManager
            provider_name_in_dict = config.get("provider")
            if not provider_name_in_dict:
                raise ValueError("Provider name must be specified in config dict.")

            # Get defaults from ConfigManager for this provider
            cm_config = self.config_manager.get_provider_config(provider_name_in_dict) or {}
            
            # Prioritize values from input dict, then ConfigManager, then ModelConfig defaults
            final_config_params = {
                "api_key": config.get("api_key") or self.config_manager.get_api_key(provider_name_in_dict),
                "api_url": config.get("api_url") or self.config_manager.get_api_url(provider_name_in_dict),
                "model_id": config.get("model_id") or self.config_manager.get_default_model(provider_name_in_dict),
                **cm_config, # Other defaults from config manager
                **config # Overwrite with anything explicitly passed in the dict
            }
            config_obj = ModelConfig(**final_config_params)
        elif isinstance(config, ModelConfig):
            config_obj = config
            # Ensure API key and URL are populated if not already set in ModelConfig
            if not config_obj.api_key:
                config_obj.api_key = self.config_manager.get_api_key(config_obj.provider)
            if not config_obj.api_url:
                config_obj.api_url = self.config_manager.get_api_url(config_obj.provider)
        else:
            raise TypeError("config must be a ModelConfig instance or a dictionary.")

        if not config_obj.model_id:
            default_model = self.config_manager.get_default_model(config_obj.provider)
            if default_model:
                config_obj.model_id = default_model
            else:
                raise ValueError(f"model_id not specified and no default found for provider {config_obj.provider}")

        cache_key = f"{config_obj.provider}:{config_obj.model_id}:{config_obj.usage_type.value}"
        
        if cache_key in self._provider_cache:
            provider = self._provider_cache[cache_key]
            provider.config = config_obj # Update config in case parameters changed
            return provider
        
        provider_class = self.registry.get_provider(config_obj.provider)
        provider_class.validate_config(config_obj) # Validate before instantiation
        provider = provider_class(config_obj)
        
        self._provider_cache[cache_key] = provider
        return provider

    def generate(
        self,
        prompt: str,
        config: Union[ModelConfig, Dict[str, Any]],
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        context: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> ModelResponse:
        """Generate a response using the specified model configuration."""
        provider = self.get_provider(config)
        
        request = ModelRequest(
            prompt=prompt,
            system_prompt=system_prompt,
            messages=messages,
            context=context,
            temperature=temperature,
            max_tokens=max_tokens,
            kwargs=kwargs
        )
        
        try:
            response = provider.generate(request)
            provider._log_usage(request, response)
            return response
        except Exception as e:
            logger.error(f"Error generating response via provider {provider.config.provider}: {e}")
            # Return a ModelResponse with error information
            model_id_val = "unknown"
            provider_val = "unknown"
            if provider and hasattr(provider, 'config'):
                model_id_val = provider.config.model_id
                provider_val = provider.config.provider
            elif isinstance(config, ModelConfig):
                model_id_val = config.model_id
                provider_val = config.provider
            elif isinstance(config, dict):
                model_id_val = config.get("model_id", "unknown")
                provider_val = config.get("provider", "unknown")

            return ModelResponse(
                content="",
                model_id=model_id_val,
                provider=provider_val,
                error=APIErrorDetail(message=str(e), type="unified_api_error", details={"exception_type": e.__class__.__name__})
            )


    async def agenerate(
        self,
        prompt: str,
        config: Union[ModelConfig, Dict[str, Any]],
        system_prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        context: Optional[List[str]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> ModelResponse:
        """Async version of generate."""
        provider = self.get_provider(config)
        request = ModelRequest(
            prompt=prompt,
            system_prompt=system_prompt,
            messages=messages,
            context=context,
            temperature=temperature,
            max_tokens=max_tokens,
            kwargs=kwargs
        )
        try:
            response = await provider.agenerate(request)
            provider._log_usage(request, response)
            return response
        except Exception as e:
            logger.error(f"Error generating async response via provider {provider.config.provider}: {e}")
            model_id_val = "unknown"
            provider_val = "unknown"
            if provider and hasattr(provider, 'config'):
                model_id_val = provider.config.model_id
                provider_val = provider.config.provider
            elif isinstance(config, ModelConfig):
                model_id_val = config.model_id
                provider_val = config.provider
            elif isinstance(config, dict):
                model_id_val = config.get("model_id", "unknown")
                provider_val = config.get("provider", "unknown")

            return ModelResponse(
                content="",
                model_id=model_id_val,
                provider=provider_val,
                error=APIErrorDetail(message=str(e), type="unified_api_error", details={"exception_type": e.__class__.__name__})
            )

    def _infer_provider(self, model_id: str) -> str:
        """Infer provider from model ID. This is a basic heuristic."""
        lower_model_id = model_id.lower() # Calculate once

        # Specific keywords first
        if "claude" in lower_model_id:
            return "anthropic"
        if "gemini" in lower_model_id:
            return "google"
        
        # OpenAI rule: Commented out as no OpenAIProvider is currently implemented.
        # Re-evaluate if/when an OpenAIProvider is added.
        # if "gpt" in lower_model_id: # or model_id.startswith("gpt-")
        #     # This assumes an "openai" provider is registered.
        #     return "openai"

        # Check for URL structure, potentially for GenericRestProvider
        # This should come after specific keywords like claude/gemini but before general "/"
        if model_id.startswith("http://") or model_id.startswith("https://"):
            # If model_id is a URL, it's likely for the GenericRestProvider,
            # assuming no other more specific keyword matched.
            return "generic_rest"

        # HuggingFace format (often user/model or just model if it's well-known)
        # This comes after checking for full URLs to avoid misclassifying a generic endpoint.
        if "/" in model_id: 
            return "huggingface"

        # Fallback
        # Ensure logger is accessible (e.g., defined at class or module level: logger = logging.getLogger(__name__))
        logger.warning(
            f"Could not robustly infer provider for model_id: '{model_id}'. "
            f"Defaulting to 'local'. Explicitly specify the 'provider' for clarity."
        )
        return "local"

    def create_test_subject(self, model_id_or_provider: Union[str, ModelConfig], **config_kwargs) -> 'TestSubjectWrapper':
        """Create a test subject model wrapper."""
        if isinstance(model_id_or_provider, ModelConfig):
            config = model_id_or_provider
            if config.usage_type != ModelType.TEST_SUBJECT:
                # Optionally, log a warning or enforce strict type matching
                logger.warning(f"Overriding usage_type of provided ModelConfig from {config.usage_type} to {ModelType.TEST_SUBJECT}")
                config.usage_type = ModelType.TEST_SUBJECT
        else:
            provider_name = config_kwargs.pop("provider", None) or self._infer_provider(model_id_or_provider)
            model_id = model_id_or_provider if provider_name != model_id_or_provider else \
                       (config_kwargs.pop("model_id", None) or self.config_manager.get_default_model(provider_name))

            if not model_id:
                 raise ValueError(f"Could not determine model_id for test subject with provider {provider_name}")

            config = ModelConfig(
                provider=provider_name,
                model_id=model_id,
                usage_type=ModelType.TEST_SUBJECT,
                **config_kwargs
            )
        return TestSubjectWrapper(self, config)

    def create_evaluator(self, model_id_or_provider: Union[str, ModelConfig], **config_kwargs) -> 'EvaluatorWrapper':
        """Create an evaluator model wrapper."""
        if isinstance(model_id_or_provider, ModelConfig):
            config = model_id_or_provider
            if config.usage_type != ModelType.EVALUATOR:
                logger.warning(f"Overriding usage_type of provided ModelConfig from {config.usage_type} to {ModelType.EVALUATOR}")
                config.usage_type = ModelType.EVALUATOR
        else:
            provider_name = config_kwargs.pop("provider", None) or self._infer_provider(model_id_or_provider)
            model_id = model_id_or_provider if provider_name != model_id_or_provider else \
                       (config_kwargs.pop("model_id", None) or self.config_manager.get_default_model(provider_name))

            if not model_id:
                 raise ValueError(f"Could not determine model_id for evaluator with provider {provider_name}")

            config = ModelConfig(
                provider=provider_name,
                model_id=model_id,
                usage_type=ModelType.EVALUATOR,
                **config_kwargs
            )
        return EvaluatorWrapper(self, config)

    def create_rag(self, model_id_or_provider: Union[str, ModelConfig], **config_kwargs) -> 'RAGWrapper':
        """Create a RAG model wrapper."""
        if isinstance(model_id_or_provider, ModelConfig):
            config = model_id_or_provider
            if config.usage_type != ModelType.RAG:
                logger.warning(f"Overriding usage_type of provided ModelConfig from {config.usage_type} to {ModelType.RAG}")
                config.usage_type = ModelType.RAG
        else:
            provider_name = config_kwargs.pop("provider", None) or self._infer_provider(model_id_or_provider)
            model_id = model_id_or_provider if provider_name != model_id_or_provider else \
                       (config_kwargs.pop("model_id", None) or self.config_manager.get_default_model(provider_name))

            if not model_id:
                 raise ValueError(f"Could not determine model_id for RAG with provider {provider_name}")

            config = ModelConfig(
                provider=provider_name,
                model_id=model_id,
                usage_type=ModelType.RAG,
                **config_kwargs
            )
        return RAGWrapper(self, config)

    def list_providers(self) -> List[str]:
        """List available (registered) providers."""
        return self.registry.list_providers()

    def get_provider_info(self, provider_name: str) -> Dict[str, Any]:
        """Get information about a specific provider class."""
        provider_class = self.registry.get_provider(provider_name)
        return {
            "name": provider_class.get_provider_name(),
            "class": provider_class.__name__,
            "module": provider_class.__module__,
            "doc": inspect.getdoc(provider_class)
        }

# Wrapper classes
class TestSubjectWrapper(BaseLLMInterface):
    """Wrapper for test subject models, compatible with BaseLLMInterface."""
    def __init__(self, api: UnifiedModelAPI, config: ModelConfig):
        self.api = api
        self.config = config # This config is a ModelConfig instance

    def generate_response(self, prompt: str, **kwargs) -> str:
        """Generate response compatible with BaseLLMInterface."""
        # Merge any runtime kwargs with the base config for the request
        # For example, if BaseLLMInterface passes temperature, it should be used.
        request_kwargs = {
            "temperature": kwargs.pop("temperature", self.config.temperature),
            "max_tokens": kwargs.pop("max_tokens", self.config.max_tokens),
            **kwargs # any other params
        }
        
        response = self.api.generate(
            prompt=prompt,
            config=self.config, # Pass the full ModelConfig object
            **request_kwargs
        )
        if response.error:
            # Accessing the message attribute of APIErrorDetail
            error_message = response.error.message if response.error else "Unknown error"
            logger.error(f"TestSubjectWrapper: Error from API: {error_message}")
            # How BaseLLMInterface expects errors to be handled? Raise or return error string?
            # For now, returning a string indicating error.
            return f"Error: {error_message}"
        return response.content

    @classmethod
    def get_name(cls) -> str:
        # This name should be what the framework registry expects for this type of interface
        return "UnifiedTestSubjectLLM" 

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        # This schema should describe the parameters needed to initialize this wrapper
        # These are primarily provider, model_id, and any relevant ModelConfig fields.
        return {
            "provider": {"type": "string", "description": "Model provider (e.g., openai, anthropic)"},
            "model_id": {"type": "string", "description": "Specific model ID for the provider"},
            "api_key": {"type": "string", "description": "API key (optional, can be set via env)", "sensitive": True},
            "api_url": {"type": "string", "description": "Custom API URL (optional)"},
            "temperature": {"type": "float", "description": "Default temperature for requests"},
            "max_tokens": {"type": "integer", "description": "Default max tokens for requests"},
            # Add other ModelConfig fields as needed
        }


class EvaluatorWrapper: # Not inheriting from a base in user plan, but might need one
    """Wrapper for evaluator models."""
    def __init__(self, api: UnifiedModelAPI, config: ModelConfig):
        self.api = api
        self.config = config

    def evaluate(self, text: str, criteria: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Evaluate text based on criteria using an LLM."""
        prompt = self._build_evaluation_prompt(text, criteria)
        
        response = self.api.generate(
            prompt=prompt,
            config=self.config,
            **kwargs
        )
        if response.error:
            error_message = response.error.message if response.error else "Unknown error"
            logger.error(f"EvaluatorWrapper: Error from API: {error_message}")
            return {"error": error_message, "raw_response": ""} # Return error message string
            
        return self._parse_evaluation_response(response.content)

    def _build_evaluation_prompt(self, text: str, criteria: Dict[str, Any]) -> str:
        # This is a placeholder. Real implementation will depend on evaluation needs.
        criteria_str = ", ".join(f"{k}: {v}" for k, v in criteria.items())
        return f"Please evaluate the following text based on these criteria: {criteria_str}. Text to evaluate: \"{text}\""

    def _parse_evaluation_response(self, response_content: str) -> Dict[str, Any]:
        # This is a placeholder. Real parsing logic is needed.
        # It might involve JSON parsing if the prompt asks for structured output.
        return {"raw_response": response_content, "parsed_assessment": "Needs implementation"}


class RAGWrapper(BaseRAGModel):
    """Wrapper for RAG models, compatible with BaseRAGModel."""
    def __init__(self, api: UnifiedModelAPI, config: ModelConfig):
        self.api = api
        self.config = config

    def generate_output(self, context_documents: List[str], query_text: str, **kwargs) -> str:
        """Generate RAG output compatible with BaseRAGModel."""
        prompt = self._build_rag_prompt(context_documents, query_text)
        
        request_kwargs = {
            "temperature": kwargs.pop("temperature", self.config.temperature),
            "max_tokens": kwargs.pop("max_tokens", self.config.max_tokens),
            "context": context_documents, # For logging/tracing
            **kwargs 
        }

        response = self.api.generate(
            prompt=prompt,
            config=self.config,
            **request_kwargs
        )
        if response.error:
            error_message = response.error.message if response.error else "Unknown error"
            logger.error(f"RAGWrapper: Error from API: {error_message}")
            return f"Error: {error_message}" # Return error message string
        return response.content

    def _build_rag_prompt(self, context_documents: List[str], query_text: str) -> str:
        context_str = "\n\n".join(doc for doc in context_documents if doc) if context_documents else "No context provided."
        return f"Context:\n{context_str}\n\nQuery: {query_text}\n\nAnswer:"

    @classmethod
    def get_name(cls) -> str:
        return "UnifiedRAGModel"

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        # Similar to TestSubjectWrapper, RAG models also need provider, model_id etc.
        return TestSubjectWrapper.get_configuration_schema() # Re-use for now


# Singleton instance of the API manager
_api_instance: Optional[UnifiedModelAPI] = None

def get_unified_api() -> UnifiedModelAPI:
    """Get the singleton instance of the UnifiedModelAPI."""
    global _api_instance
    if _api_instance is None:
        _api_instance = UnifiedModelAPI()
    return _api_instance
