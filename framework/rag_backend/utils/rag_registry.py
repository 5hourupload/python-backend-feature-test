# framework/rag_backend/utils/rag_registry.py
from typing import Dict, Type, Any
import logging
from .base_rag_model import BaseRAGModel
from framework.rag_backend.models.unified_rag import UnifiedRAG # New import

logger = logging.getLogger(__name__)


class RAGModelRegistry:
    """Registry for RAG models."""

    _models: Dict[str, Type[BaseRAGModel]] = {}

    @classmethod
    def register(cls, model_class: Type[BaseRAGModel]) -> None:
        """
        Register a RAG model class.

        Args:
            model_class: The RAG model class to register
        """
        name = model_class.get_name()
        cls._models[name] = model_class
        logger.info(f"Registered RAG model: {name}")

    @classmethod
    def get_model(cls, name: str, **kwargs) -> BaseRAGModel:
        """
        Get a RAG model instance by name.

        Args:
            name: The name of the model to get
            **kwargs: Configuration parameters for the model

        Returns:
            An instance of the requested model

        Raises:
            ValueError: If the model is not registered
        """
        if name not in cls._models:
            raise ValueError(f"Unknown RAG model: {name}. Available models: {list(cls._models.keys())}")

        try:
            return cls._models[name](**kwargs)
        except Exception as e:
            logger.error(f"Error instantiating RAG model {name}: {e}")
            raise

    @classmethod
    def list_models(cls) -> list[str]:
        """
        Get list of registered RAG models.

        Returns:
            List of model names
        """
        return list(cls._models.keys())

# Explicitly register UnifiedRAG when this module is imported
RAGModelRegistry.register(UnifiedRAG)
logger.info(f"UnifiedRAG model registered automatically with RAGModelRegistry.")