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

    def register_provider(self, provider_class: Type[BaseModelProvider]) -> None:
        """Register a provider class."""
        provider_name = provider_class.get_provider_name()
        if provider_name in self._providers:
            logger.warning(f"Provider '{provider_name}' is already registered. Overwriting.")
        self._providers[provider_name] = provider_class
        logger.info(f"Provider '{provider_name}' registered.")

    def get_provider(self, name: str) -> Type[BaseModelProvider]:
        """Get a provider class by name."""
        provider_class = self._providers.get(name)
        if not provider_class:
            raise ValueError(f"Provider '{name}' not found. Available: {list(self._providers.keys())}")
        return provider_class

    def list_providers(self) -> List[str]:
        """List names of all registered providers."""
        return list(self._providers.keys())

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
