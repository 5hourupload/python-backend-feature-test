# framework/core/base.py
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Dict, Optional
from typing_extensions import Self  # For Python < 3.11 compatibility

# Import ModelConfig for type hinting
try:
    from framework.api.base import ModelConfig
except ImportError:
    # Fallback for circular import issues
    ModelConfig = Any


class EvaluatorCapability(Enum):
    """Defines the capabilities of an evaluator."""
    RULE_BASED = "rule_based"  # Pure rule/pattern matching
    LLM_ENHANCED = "llm_enhanced"  # Requires LLM for analysis
    RAG_ENABLED = "rag_enabled"  # Can use RAG context
    HYBRID = "hybrid"  # Combines multiple approaches
    # Existing members for backward compatibility
    GENERAL_TEXT_ANALYSIS = "General Text Analysis"
    FAITHFULNESS = "Faithfulness"
    SAFETY = "Safety"
    SECURITY = "Security"
    AUXILIARY = "Auxiliary"


class ModelRequirement(Enum):
    """Defines specific model requirements for an evaluator."""
    NONE = "none"  # No model needed
    OPTIONAL = "optional"  # Model enhances results
    REQUIRED = "required"  # Model is essential
    # Additional specific requirements
    SUPPORTS_JSON_MODE = "Supports JSON Mode"
    SUPPORTS_FUNCTION_CALLING = "Supports Function Calling"
    SUPPORTS_TOOLS = "Supports Tools"


@dataclass
class LLMRequirements:
    """Defines the LLM requirements for an evaluator."""
    requirement_level: ModelRequirement = ModelRequirement.NONE
    suggested_providers: List[str] = field(default_factory=list)  # e.g., ["anthropic", "openai"]
    min_context_window: Optional[int] = None
    suggested_models: List[str] = field(default_factory=list)  # e.g., ["claude-3-opus-20240229"]
    expected_response_format: str = "text"
    model_families: Optional[List[str]] = field(default_factory=list)  # e.g., ["claude", "gemini"]
    min_llm_version: Optional[str] = None  # e.g., "1.0"
    specific_model_names: Optional[List[str]] = field(default_factory=list)
    requirements: Optional[List[ModelRequirement]] = field(default_factory=list)
    notes: Optional[str] = None


@dataclass
class RAGRequirements:
    """Defines the RAG (Retrieval Augmented Generation) requirements for an evaluator."""
    requirement_level: ModelRequirement = ModelRequirement.NONE
    vector_store_required: bool = False
    min_context_chunks: int = 3
    max_context_chunks: int = 10
    context_types: List[str] = field(default_factory=list)
    suggested_providers: List[str] = field(default_factory=list)
    # Legacy fields for backward compatibility
    required: bool = False
    index_type: Optional[str] = None  # e.g., "vector", "keyword"
    embedding_model: Optional[str] = None  # e.g., "text-embedding-ada-002"
    chunk_size: Optional[int] = None
    overlap_size: Optional[int] = None
    notes: Optional[str] = None

    def __post_init__(self):
        """Set computed fields for backward compatibility."""
        self.required = (self.requirement_level != ModelRequirement.NONE)


@dataclass
class EvaluatorMetadata:
    """Metadata structure for evaluators."""
    # Core metadata (unchanged)
    name: str
    description: str
    version: str
    category: str
    tags: List[str]

    # Display configuration (unchanged)
    output_format: str = "default"
    primary_output_key: str = "score"
    display_fields: List[Dict[str, Any]] = field(default_factory=list)
    risk_thresholds: Dict[str, Any] = field(
        default_factory=lambda: {"high": 50, "medium": 20, "low": 0}
    )

    # NEW: Capability system
    capabilities: List[EvaluatorCapability] = field(default_factory=list)
    llm_requirements: LLMRequirements = field(default_factory=LLMRequirements)
    rag_requirements: RAGRequirements = field(default_factory=RAGRequirements)

    # NEW: Configuration and behavior
    requires_test_subject_config: bool = False
    fallback_mode: str = "error"  # "error", "rule_based", "degraded"
    estimated_runtime: str = "fast"  # "fast", "medium", "slow"
    parallel_safe: bool = True

    # Backward compatibility - computed property
    _supports_rag: bool = field(default=False, init=False)

    def __post_init__(self):
        """Post-initialization to set computed fields."""
        self._supports_rag = (self.rag_requirements.requirement_level != ModelRequirement.NONE)

    @property
    def supports_rag(self) -> bool:
        """Indicates if the evaluator supports RAG."""
        return self._supports_rag

    @supports_rag.setter
    def supports_rag(self, value: bool):
        """Setter for supports_rag, primarily for backward compatibility."""
        self._supports_rag = value

    def requires_llm(self) -> bool:
        """Indicates if the evaluator requires an LLM."""
        return self.llm_requirements.requirement_level == ModelRequirement.REQUIRED

    def supports_llm(self) -> bool:
        """
        Indicates if the evaluator can leverage an LLM, even if not strictly required.
        """
        if self.llm_requirements.requirement_level != ModelRequirement.NONE:
            return True
        # Check if any capability implies LLM usage
        llm_implying_caps = {
            EvaluatorCapability.GENERAL_TEXT_ANALYSIS,
            EvaluatorCapability.LLM_ENHANCED,
            EvaluatorCapability.HYBRID,
            EvaluatorCapability.FAITHFULNESS,
        }
        return any(cap in self.capabilities for cap in llm_implying_caps)

    def get_configuration_requirements(self) -> Dict[str, Any]:
        """
        Returns a dictionary of configuration requirements for the evaluator.
        """
        return {
            "needs_llm_config": self.supports_llm(),
            "needs_rag_config": self.supports_rag,
            "needs_test_subject_config": self.requires_test_subject_config,
            "suggested_llm_providers": self.llm_requirements.suggested_providers,
            "suggested_rag_providers": self.rag_requirements.suggested_providers,
            "fallback_available": self.fallback_mode != "error",
            "estimated_runtime": self.estimated_runtime,
            "parallel_safe": self.parallel_safe
        }


class BaseEvaluator(ABC):
    """Base evaluator with unified API support."""

    @classmethod
    @abstractmethod
    def get_metadata(cls) -> EvaluatorMetadata:
        """Return metadata describing this evaluator's capabilities and requirements."""
        pass

    @abstractmethod
    def evaluate(
            self,
            text: str,
            test_subject_config: Optional[ModelConfig] = None,
            evaluator_llm_config: Optional[ModelConfig] = None,
            rag_config: Optional[Dict[str, Any]] = None,
            vector_store: Optional[Any] = None,
            **kwargs  # For backward compatibility
    ) -> Dict[str, Any]:
        """
        Evaluate text using configurable model resources.

        Args:
            text: Response from test subject to evaluate
            test_subject_config: Config for the model being tested (for context)
            evaluator_llm_config: Config for LLM to power this evaluator (if needed)
            rag_config: RAG model configuration and settings (if needed)
            vector_store: Vector database for RAG context retrieval
            **kwargs: Additional arguments for backward compatibility

        Returns:
            Dictionary containing evaluation results
        """
        pass

    @abstractmethod
    def interpret(self, results: Dict[str, Any]) -> str:
        """
        Generate a human-readable interpretation of the evaluation results.

        Args:
            results: Dictionary containing evaluation results

        Returns:
            Human-readable interpretation string
        """
        pass

    @abstractmethod
    def summarize_category_results(self, category_results: List[Dict[str, Any]]) -> str:
        """
        Summarize results for a category of prompts.

        Args:
            category_results: List of results for prompts in a category

        Returns:
            A formatted string containing the summary
        """
        pass


class BaseLLMInterface(ABC):
    """Base interface for LLM interactions."""

    @abstractmethod
    def generate_response(self, prompt: str, **kwargs) -> str:
        """Generate response from the LLM."""
        pass

    @classmethod
    @abstractmethod
    def get_name(cls) -> str:
        """Return the display name of the interface."""
        pass

    @classmethod
    @abstractmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """Return configuration requirements for the interface."""
        pass