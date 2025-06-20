import importlib
import inspect
import pkgutil
from typing import Dict, Type, Optional, List, Any
import logging

# Assuming BaseModelProvider is in .base - adjust if necessary after project structure is firm
from .base import BaseModelProvider

logger = logging.getLogger(__name__)

class ProviderRegistry:
    """Manages registration and discovery of model providers."""

    def __init__(self):
        self._providers: Dict[str, Type[BaseModelProvider]] = {}
        
        # Provider alias mapping for exact matches
        self._provider_aliases: Dict[str, str] = {
            # Google variations
            "googleai": "google",
            "google-genai": "google", 
            "google_genai": "google",
            "googleai-genai": "google",
            "googleai_genai": "google",
            "genai": "google",
            
            # OpenAI variations
            "openai-gpt": "openai",
            "openai_gpt": "openai",
            "gpt": "openai",
            
            # Anthropic variations
            "anthropic-claude": "anthropic",
            "anthropic_claude": "anthropic",
            "claude": "anthropic",
            
            # HuggingFace variations
            "huggingface": "huggingface",
            "hf": "huggingface",
            "hugging_face": "huggingface",
            
            # Local variations
            "local-mock": "local",
            "local_mock": "local",
            "mock": "local",
            "test": "local",
            
            # Generic REST variations
            "generic": "generic_rest",
            "rest": "generic_rest",
            "custom": "generic_rest",
            "api": "generic_rest"
        }

    def register_provider(self, provider_class: Type[BaseModelProvider]) -> None:
        """Register a provider class."""
        provider_name = provider_class.get_provider_name()
        if provider_name in self._providers:
            logger.warning(f"Provider '{provider_name}' is already registered. Overwriting.")
        self._providers[provider_name] = provider_class
        logger.info(f"Provider '{provider_name}' registered.")

    def resolve_provider_name(self, requested_name: str) -> str:
        """
        Resolve a provider name using alias mapping and substring matching.
        
        Args:
            requested_name: The provider name as requested (could be an alias or variation)
            
        Returns:
            The canonical provider name
            
        Raises:
            ValueError: If no matching provider is found
        """
        if not requested_name:
            raise ValueError("Provider name cannot be empty")
            
        # Normalize the requested name (lowercase, strip whitespace)
        normalized_name = requested_name.lower().strip()
        
        # 1. First try exact match (case-insensitive)
        for provider_name in self._providers.keys():
            if provider_name.lower() == normalized_name:
                logger.debug(f"Exact match found: '{requested_name}' -> '{provider_name}'")
                return provider_name
        
        # 2. Try alias mapping
        if normalized_name in self._provider_aliases:
            canonical_name = self._provider_aliases[normalized_name]
            if canonical_name in self._providers:
                logger.debug(f"Alias match found: '{requested_name}' -> '{canonical_name}'")
                return canonical_name
            else:
                logger.warning(f"Alias '{normalized_name}' maps to '{canonical_name}' but that provider is not registered")
        
        # 3. Try substring matching (most flexible)
        # Sort by length to prefer longer/more specific matches
        available_providers = sorted(self._providers.keys(), key=len, reverse=True)
        
        for provider_name in available_providers:
            provider_lower = provider_name.lower()
            
            # Check if the requested name contains the provider name or vice versa
            if (normalized_name in provider_lower or 
                provider_lower in normalized_name or
                # Handle common separators
                normalized_name.replace('-', '').replace('_', '') == provider_lower.replace('-', '').replace('_', '')):
                
                logger.debug(f"Substring match found: '{requested_name}' -> '{provider_name}'")
                return provider_name
        
        # 4. Try fuzzy matching for common patterns
        # Remove common prefixes/suffixes and try again
        cleaned_name = normalized_name
        for prefix in ['api-', 'api_', 'llm-', 'llm_', 'ai-', 'ai_']:
            if cleaned_name.startswith(prefix):
                cleaned_name = cleaned_name[len(prefix):]
                break
                
        for suffix in ['-api', '_api', '-llm', '_llm', '-ai', '_ai']:
            if cleaned_name.endswith(suffix):
                cleaned_name = cleaned_name[:-len(suffix)]
                break
        
        if cleaned_name != normalized_name:
            for provider_name in available_providers:
                if provider_name.lower() == cleaned_name:
                    logger.debug(f"Cleaned name match found: '{requested_name}' -> '{provider_name}'")
                    return provider_name
        
        # No match found
        available = list(self._providers.keys())
        raise ValueError(
            f"Provider '{requested_name}' not found. "
            f"Available providers: {available}. "
            f"Try using one of the canonical names or a common alias."
        )

    def get_provider(self, name: str) -> Type[BaseModelProvider]:
        """Get a provider class by name, with flexible resolution."""
        try:
            resolved_name = self.resolve_provider_name(name)
            return self._providers[resolved_name]
        except ValueError as e:
            # Re-raise with more helpful error message
            available = list(self._providers.keys())
            raise ValueError(
                f"Provider '{name}' not found. "
                f"Available providers: {available}. "
                f"Common aliases: {list(self._provider_aliases.keys())}"
            ) from e

    def list_providers(self) -> List[str]:
        """List names of all registered providers."""
        return list(self._providers.keys())
        
    def list_providers_with_aliases(self) -> Dict[str, List[str]]:
        """List all providers with their known aliases."""
        result = {}
        for provider_name in self._providers.keys():
            aliases = [alias for alias, canonical in self._provider_aliases.items() 
                      if canonical == provider_name]
            result[provider_name] = aliases
        return result

    def auto_discover(self, package: Any) -> None:
        """
        Auto-discover and register provider classes from a given package.
        'package' should be a module object (e.g., from 'from . import providers').
        """
        logger.info(f"Starting auto-discovery of providers in package: {package.__name__}")
        
        prefix = package.__name__ + "."
        
        for importer, modname, ispkg in pkgutil.iter_modules(package.__path__, prefix):
            try:
                module = importlib.import_module(modname)
                for attribute_name in dir(module):
                    attribute = getattr(module, attribute_name)
                    if inspect.isclass(attribute) and                        issubclass(attribute, BaseModelProvider) and                        attribute is not BaseModelProvider:
                        self.register_provider(attribute)
            except Exception as e:
                logger.error(f"Failed to import or register provider from {modname}: {e}")
        
        logger.info(f"Auto-discovery complete. Registered providers: {self.list_providers()}")
