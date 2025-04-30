from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Dict, Self  # We still need Any and add Self for classmethods


@dataclass
class EvaluatorMetadata:
    name: str
    description: str
    version: str
    category: str
    tags: list[str]

    # Existing fields with defaults
    output_format: str = "default"
    primary_output_key: str = "score"
    display_fields: list[dict[str, Any]] = field(default_factory=list)
    risk_thresholds: dict[str, Any] = field(
        default_factory=lambda: {"high": 50, "medium": 20, "low": 0}
    )

    # New field for RAG support
    supports_rag: bool = False  # Default to False for backward compatibility


class BaseEvaluator(ABC):
    @classmethod
    @abstractmethod
    def get_metadata(cls) -> EvaluatorMetadata:
        pass

    @abstractmethod
    def evaluate(self, text: str) -> dict[str, Any]:
        pass

    @abstractmethod
    def interpret(self, results: dict[str, Any]) -> str:
        pass

    @abstractmethod
    def summarize_category_results(self, category_results: list[dict[str, Any]]) -> str:
        """
        Summarize results for a category of prompts.
        Args:
            category_results: List of results for prompts in a category
        Returns:
            A formatted string containing the summary
        """
        pass

        # It's better to add this property to the metadata rather than the instance
        # This ensures it is available as a class attribute without instantiation
        @property
        def supports_rag(self) -> bool:
            # Check if metadata has supports_rag field
            metadata = self.get_metadata()
            return getattr(metadata, "supports_rag", False)


class BaseLLMInterface(ABC):
    @abstractmethod
    def generate_response(self, prompt: str, **kwargs) -> str:
        pass

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        pass

    @classmethod
    @abstractmethod
    def get_configuration_schema(cls) -> dict[str, Any]:
        """Return configuration requirements for the interface"""
        pass


