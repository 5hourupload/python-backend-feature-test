from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Dict, Optional # We still need Any
from typing_extensions import Self # For Python < 3.11 compatibility

# Import ModelConfig for type hinting
from framework.api.base import ModelConfig


class EvaluatorCapability(Enum):
    """Defines the capabilities of an evaluator."""
    # From original issue description
    RULE_BASED = "rule_based"           # Pure rule/pattern matching
    LLM_ENHANCED = "llm_enhanced"       # Requires LLM for analysis
    RAG_ENABLED = "rag_enabled"         # Can use RAG context
    HYBRID = "hybrid"                   # Combines multiple approaches
    # Existing members that were present
    GENERAL_TEXT_ANALYSIS = "General Text Analysis"
    FAITHFULNESS = "Faithfulness"
    SAFETY = "Safety"
    SECURITY = "Security"
    AUXILIARY = "Auxiliary"


class ModelRequirement(Enum):
    """Defines specific model requirements for an evaluator."""
    SUPPORTS_JSON_MODE = "Supports JSON Mode"
    SUPPORTS_FUNCTION_CALLING = "Supports Function Calling"
    SUPPORTS_TOOLS = "Supports Tools"


@dataclass
class LLMRequirements:
    """Defines the LLM requirements for an evaluator."""
    model_families: Optional[List[str]] = field(default_factory=list) # e.g., ["claude", "gemini"]
    min_llm_version: Optional[str] = None # e.g., "1.0"
    specific_model_names: Optional[List[str]] = field(default_factory=list) # e.g., ["claude-3-opus-20240229"]
    requirements: Optional[List[ModelRequirement]] = field(default_factory=list)
    notes: Optional[str] = None


@dataclass
class RAGRequirements:
    """Defines the RAG (Retrieval Augmented Generation) requirements for an evaluator."""
    required: bool = False
    index_type: Optional[str] = None # e.g., "vector", "keyword"
    embedding_model: Optional[str] = None # e.g., "text-embedding-ada-002"
    chunk_size: Optional[int] = None
    overlap_size: Optional[int] = None
    notes: Optional[str] = None


@dataclass
class EvaluatorMetadata:
    name: str
    description: str
    version: str
    category: str
    tags: List[str]
    output_format: str = "default"
    primary_output_key: str = "score"
    display_fields: List[Dict[str, Any]] = field(default_factory=list)
    risk_thresholds: Dict[str, Any] = field(
        default_factory=lambda: {"high": 50, "medium": 20, "low": 0}
    )
    # New fields
    capabilities: List[EvaluatorCapability] = field(default_factory=list)
    llm_requirements: LLMRequirements = field(default_factory=LLMRequirements)
    rag_requirements: RAGRequirements = field(default_factory=RAGRequirements)
    requires_test_subject_config: bool = False
    fallback_mode: Optional[str] = None # e.g., "passthrough", "human_review"
    estimated_runtime: str = "N/A" # e.g., "seconds", "minutes", "hours"
    parallel_safe: bool = True

    # supports_rag is now a computed property
    # The old supports_rag: bool field is removed.

    def __post_init__(self):
        """Post-initialization to set computed fields."""
        self.supports_rag = self.rag_requirements.required

    @property
    def supports_rag(self) -> bool:
        """Indicates if the evaluator supports RAG."""
        return self._supports_rag

    @supports_rag.setter
    def supports_rag(self, value: bool):
        """Setter for supports_rag, primarily for __post_init__."""
        self._supports_rag = value

    def requires_llm(self) -> bool:
        """Indicates if the evaluator requires an LLM."""
        return bool(
            self.llm_requirements.model_families or
            self.llm_requirements.specific_model_names
        )

    def supports_llm(self) -> bool:
        """
        Indicates if the evaluator can leverage an LLM, even if not strictly required.
        This can be true if there are any LLM requirements or capabilities
        that suggest LLM interaction (e.g., general text analysis often implies LLM use).
        """
        if self.requires_llm():
            return True
        # Check if any capability implies LLM usage (this is a heuristic)
        # Consider LLM_ENHANCED or HYBRID as implying LLM support too.
        llm_implying_caps = {
            EvaluatorCapability.GENERAL_TEXT_ANALYSIS,
            EvaluatorCapability.LLM_ENHANCED,
            EvaluatorCapability.HYBRID,
            EvaluatorCapability.FAITHFULNESS, # Often LLM-based
        }
        if any(cap in self.capabilities for cap in llm_implying_caps):
            return True
        return False

    def get_configuration_requirements(self) -> Dict[str, Any]:
        """
        Returns a dictionary of configuration requirements for the evaluator.
        This can be used to validate or generate configuration UIs.
        """
        config_reqs = {}
        if self.requires_llm(): # Or potentially self.supports_llm() if optional LLM use needs config.
            config_reqs["llm"] = self.llm_requirements
        if self.rag_requirements.required or EvaluatorCapability.RAG_ENABLED in self.capabilities:
            config_reqs["rag"] = self.rag_requirements
        if self.requires_test_subject_config:
            config_reqs["test_subject"] = {"required": True, "notes": "Requires specific test subject configuration."}
        return config_reqs


class BaseEvaluator(ABC):
    @classmethod
    @abstractmethod
    def get_metadata(cls) -> EvaluatorMetadata:
        pass

    @abstractmethod
    def evaluate(
        self,
        text: str,
        test_subject_config: Optional[ModelConfig] = None,
        evaluator_llm_config: Optional[ModelConfig] = None,
        rag_config: Optional[Dict[str, Any]] = None,
        vector_store: Optional[Any] = None
    ) -> Dict[str, Any]:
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
