# framework/api/__init__.py
import logging
from typing import Dict, Type, Optional, Union, List, Any
import inspect  # Added for get_provider_info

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
            from . import providers  # providers is the subdirectory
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

            # Resolve the provider name using flexible resolution
            resolved_provider_name = self.registry.resolve_provider_name(provider_name_in_dict)
            
            # Get defaults from ConfigManager for this provider
            cm_config = self.config_manager.get_provider_config(resolved_provider_name) or {}

            # Prioritize values from input dict, then ConfigManager, then ModelConfig defaults
            final_config_params = {
                "api_key": config.get("api_key") or self.config_manager.get_api_key(resolved_provider_name),
                "api_url": config.get("api_url") or self.config_manager.get_api_url(resolved_provider_name),
                "model_id": config.get("model_id") or self.config_manager.get_default_model(resolved_provider_name),
                **cm_config,  # Other defaults from config manager
                **config  # Overwrite with anything explicitly passed in the dict
            }
            # Use the resolved provider name instead of the original
            final_config_params["provider"] = resolved_provider_name
            config_obj = ModelConfig(**final_config_params)
        elif isinstance(config, ModelConfig):
            config_obj = config
            # Resolve the provider name using flexible resolution
            resolved_provider_name = self.registry.resolve_provider_name(config_obj.provider)
            config_obj.provider = resolved_provider_name
            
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
            provider.config = config_obj  # Update config in case parameters changed
            return provider

        provider_class = self.registry.get_provider(config_obj.provider)
        provider_class.validate_config(config_obj)  # Validate before instantiation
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
                error=APIErrorDetail(message=str(e), type="unified_api_error",
                                     details={"exception_type": e.__class__.__name__})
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
                error=APIErrorDetail(message=str(e), type="unified_api_error",
                                     details={"exception_type": e.__class__.__name__})
            )

    def _infer_provider(self, model_id: str) -> str:
        """Infer provider from model ID. This is a basic heuristic."""
        lower_model_id = model_id.lower()  # Calculate once

        # Specific keywords first
        if "claude" in lower_model_id:
            return "anthropic"
        if "gemini" in lower_model_id:
            return "google"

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

    def list_providers(self) -> List[str]:
        """List available (registered) providers."""
        return self.registry.list_providers()

    def get_provider_info(self, provider_name: str) -> Dict[str, Any]:
        """Get information about a specific provider class."""
        try:
            resolved_name = self.registry.resolve_provider_name(provider_name)
            provider_class = self.registry.get_provider(resolved_name)
            return {
                "name": provider_class.get_provider_name(),
                "class": provider_class.__name__,
                "module": provider_class.__module__,
                "doc": inspect.getdoc(provider_class),
                "resolved_from": provider_name if provider_name != resolved_name else None
            }
        except ValueError as e:
            raise ValueError(f"Provider '{provider_name}' not found: {e}")

    def get_providers_with_aliases(self) -> Dict[str, List[str]]:
        """Get all providers with their known aliases."""
        return self.registry.list_providers_with_aliases()


# Singleton instance of the API manager
_api_instance: Optional[UnifiedModelAPI] = None


def get_unified_api() -> UnifiedModelAPI:
    """Get the singleton instance of the UnifiedModelAPI."""
    global _api_instance
    if _api_instance is None:
        _api_instance = UnifiedModelAPI()
    return _api_instance