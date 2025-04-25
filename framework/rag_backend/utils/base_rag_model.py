# framework/rag_backend/utils/base_rag_model.py
from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseRAGModel(ABC):
    """Base class for RAG models."""

    @abstractmethod
    def generate_output(self, context_documents: List[str], query_text: str) -> str:
        """
        Generate output based on context documents and query.

        Args:
            context_documents: List of text chunks providing context
            query_text: The user's query or text to analyze

        Returns:
            Generated text response
        """
        pass

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Return display name of the model."""
        pass

    @classmethod
    @abstractmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """Return configuration schema for this model."""
        pass
