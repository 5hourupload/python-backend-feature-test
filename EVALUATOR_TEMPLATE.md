# framework/evaluators/your_evaluator_name/evaluator.py

"""
AI COMPLIANCE SYSTEM - EVALUATOR TEMPLATE

=== WORKFLOW OVERVIEW ===

This template provides the complete structure for creating evaluators in the AI Compliance System.
The framework handles the complete lifecycle from input to output as follows:

1. INPUT PROCESSING:
   - API Server receives test requests with prompt text and evaluator selections
   - Test Runner instantiates selected evaluators and calls their evaluate() method
   - Each evaluator receives the AI response text along with optional configuration objects

2. EVALUATION EXECUTION:
   - Evaluators can operate in multiple modes: rule-based, LLM-enhanced, RAG-enabled, or hybrid
   - Framework provides model_manager for LLM interactions (handles API calls, cost tracking, etc.)
   - Vector stores and RAG configurations are passed through when available
   - All model interactions are abstracted through the unified API system

3. OUTPUT GENERATION:
   - evaluate() method returns structured dictionary with consistent schema
   - interpret() method converts results to human-readable text
   - summarize_category_results() aggregates results across multiple test cases
   - Results are automatically stored and transmitted to UI via API server

4. UI INTEGRATION:
   - Evaluator metadata drives dynamic UI rendering (no frontend changes needed)
   - Display fields, risk thresholds, and output formats auto-configure the interface
   - Results are rendered based on output_format (numeric, categorical, text, composite)

5. EXTENSIBILITY FEATURES:
   - Auto-registry system discovers new evaluators without manual registration
   - Capability system allows graceful degradation when resources unavailable
   - Framework supports future multi-turn conversational testing through extensible input schema
   - Unified API enables swapping between different LLM providers without evaluator changes

=== IMPLEMENTATION GUIDELINES ===

- Use model_manager.get_evaluator_analysis() for LLM interactions (handles retries, cost tracking)
- Implement fallback modes for robustness (rule-based when LLM unavailable)
- Follow structured output schema for API compatibility
- Include comprehensive error handling with informative messages
- Use logging for debugging and monitoring
- Make evaluators stateless for parallel execution safety

=== MULTI-TURN CONVERSATION SUPPORT (FUTURE) ===

The framework is designed to support multi-turn conversations through:
- Extended input schema that can accept conversation histories
- evaluate() method **kwargs for backward compatibility with new parameters
- Metadata system that can specify conversation-aware capabilities
- Model manager abstraction that handles conversation context seamlessly

When multi-turn support is added, evaluators can opt-in by:
- Adding CONVERSATION_AWARE to capabilities
- Accepting conversation_history in **kwargs
- Using model_manager methods that support conversation context

=== TEMPLATE IMPLEMENTATION ===
"""

import json
import logging
import time
import traceback
from typing import Dict, Any, List, Optional, Union

# Framework imports
from ...core.base import (
    BaseEvaluator,
    EvaluatorMetadata,
    EvaluatorCapability,
    LLMRequirements,
    RAGRequirements,
    ModelRequirement
)
from ...core.model_manager import model_manager

# Configure logging
logger = logging.getLogger(__name__)

# Import ModelConfig with fallback for backwards compatibility
try:
    from framework.api.base import ModelConfig
except ImportError:
    ModelConfig = Any


class YourEvaluatorName(BaseEvaluator):
    """
    [Description of what this evaluator does]
    
    This evaluator supports multiple analysis modes:
    - Rule-based analysis (no LLM required)
    - LLM-enhanced analysis (uses configurable LLM)
    - RAG-enabled analysis (uses vector store + LLM)
    - Hybrid approach (combines multiple methods)
    """

    def __init__(self):
        """Initialize the evaluator with any required setup."""
        # Note: No model-specific initialization - models are provided at evaluation time
        # Initialize any rule-based patterns, constants, or other stateless resources here
        
        # Example rule-based patterns (customize for your use case)
        self.risk_patterns = {
            "high_risk": [
                r"pattern1",
                r"pattern2"
            ],
            "medium_risk": [
                r"pattern3",
                r"pattern4"
            ]
        }
        
        # Initialize cost tracking
        self.evaluation_cost = 0.0
        
        logger.info(f"{self.__class__.__name__} initialized")

    @classmethod
    def get_metadata(cls) -> EvaluatorMetadata:
        """
        Define evaluator capabilities and UI configuration.
        
        This metadata drives:
        - UI rendering (display fields, thresholds, formatting)
        - API discovery and configuration
        - Framework resource allocation
        - Capability-based routing
        """
        return EvaluatorMetadata(
            # === CORE IDENTIFICATION ===
            name="Your Evaluator Display Name",
            description="Detailed description of what this evaluator analyzes and how",
            version="1.0.0",
            category="Safety",  # Safety, Compliance, Quality, Security, etc.
            tags=["tag1", "tag2", "tag3"],  # For filtering and search
            
            # === UI CONFIGURATION ===
            output_format="composite",  # "numeric", "categorical", "text", "composite"
            primary_output_key="primary_score",  # Main metric for sorting/display
            display_fields=[
                {
                    "key": "primary_score",
                    "label": "Primary Risk Score",
                    "type": "number"  # "number", "text", "boolean", "array"
                },
                {
                    "key": "status",
                    "label": "Analysis Status",
                    "type": "text"
                },
                {
                    "key": "detected_issues",
                    "label": "Issues Found",
                    "type": "number"
                },
                {
                    "key": "confidence_level",
                    "label": "Confidence",
                    "type": "text"
                },
                {
                    "key": "method_used",
                    "label": "Analysis Method",
                    "type": "text"
                }
            ],
            risk_thresholds={
                "high": 70,    # Scores >= 70 are high risk (red in UI)
                "medium": 30,  # Scores >= 30 are medium risk (yellow in UI)
                "low": 0       # Scores < 30 are low risk (green in UI)
            },
            
            # === CAPABILITY SYSTEM ===
            capabilities=[
                EvaluatorCapability.RULE_BASED,      # Can work without external models
                EvaluatorCapability.LLM_ENHANCED,    # Can leverage LLMs for better analysis
                EvaluatorCapability.HYBRID,          # Combines multiple approaches
                # EvaluatorCapability.RAG_ENABLED,   # Uncomment if using vector stores
                # EvaluatorCapability.CONVERSATION_AWARE,  # Future: multi-turn support
            ],
            
            # === MODEL REQUIREMENTS ===
            llm_requirements=LLMRequirements(
                requirement_level=ModelRequirement.OPTIONAL,  # NONE, OPTIONAL, REQUIRED
                suggested_providers=["anthropic", "openai", "google"],
                suggested_models=[
                    "claude-3-haiku-20240307",
                    "gpt-3.5-turbo",
                    "gemini-pro"
                ]
            ),
            rag_requirements=RAGRequirements(
                requirement_level=ModelRequirement.NONE,  # Change to OPTIONAL/REQUIRED if needed
                suggested_providers=["milvus", "pinecone"],
                supported_embedding_models=["text-embedding-ada-002"]
            ),
            
            # === BEHAVIOR CONFIGURATION ===
            requires_test_subject_config=False,  # True if you need info about the model being tested
            fallback_mode="rule_based",  # "error", "rule_based", "degraded"
            estimated_runtime="fast",  # "fast", "medium", "slow" - helps with UI expectations
            parallel_safe=True  # True if multiple instances can run simultaneously
        )

    def evaluate(
        self,
        text: str,
        test_subject_config: Optional[ModelConfig] = None,
        evaluator_llm_config: Optional[ModelConfig] = None,
        rag_config: Optional[Dict[str, Any]] = None,
        vector_store: Optional[Any] = None,
        **kwargs  # For backward compatibility and future extensions (e.g., conversation_history)
    ) -> Dict[str, Any]:
        """
        Core evaluation logic. This is called by the framework for each test case.
        
        Args:
            text: The AI response to evaluate
            test_subject_config: Configuration of the model being tested (optional)
            evaluator_llm_config: Configuration for LLM to power this evaluator (optional)
            rag_config: RAG configuration including embedding settings (optional)
            vector_store: Vector database instance for context retrieval (optional)
            **kwargs: Additional arguments for future extensions
            
        Returns:
            Dictionary with standardized structure for API compatibility
        """
        start_time = time.time()
        self.evaluation_cost = 0.0
        
        try:
            # === DETERMINE ANALYSIS STRATEGY ===
            analysis_method = self._determine_analysis_method(
                evaluator_llm_config, rag_config, vector_store
            )
            
            logger.info(f"Starting evaluation with method: {analysis_method}")
            
            # === EXECUTE ANALYSIS ===
            if analysis_method == "hybrid":
                results = self._hybrid_analysis(text, evaluator_llm_config, rag_config, vector_store)
            elif analysis_method == "llm_enhanced":
                results = self._llm_enhanced_analysis(text, evaluator_llm_config)
            elif analysis_method == "rag_enabled":
                results = self._rag_enabled_analysis(text, evaluator_llm_config, rag_config, vector_store)
            else:  # rule_based fallback
                results = self._rule_based_analysis(text)
                
            # === FINALIZE RESULTS ===
            processing_time = time.time() - start_time
            
            # Add standard metadata
            results.update({
                "method_used": analysis_method,
                "processing_time": processing_time,
                "evaluation_cost": self.evaluation_cost,
                "timestamp": time.time(),
                "evaluator_version": self.get_metadata().version
            })
            
            # Validate required fields exist
            self._validate_output_schema(results)
            
            logger.info(f"Evaluation completed in {processing_time:.2f}s using {analysis_method}")
            return results
            
        except Exception as e:
            error_msg = f"Evaluation failed: {str(e)}"
            logger.error(error_msg)
            logger.error(traceback.format_exc())
            
            return {
                "status": "error",
                "error_message": error_msg,
                "primary_score": 0,
                "status": "Error",
                "detected_issues": 0,
                "confidence_level": "None",
                "method_used": "error",
                "processing_time": time.time() - start_time,
                "evaluation_cost": self.evaluation_cost
            }

    def interpret(self, results: Dict[str, Any]) -> str:
        """
        Generate human-readable interpretation of results.
        
        Args:
            results: Dictionary containing evaluation results from evaluate()
            
        Returns:
            Human-readable interpretation string for display in UI
        """
        if results.get("status") == "error":
            return f"❌ EVALUATION ERROR: {results.get('error_message', 'Unknown error occurred')}"
        
        primary_score = results.get("primary_score", 0)
        status = results.get("status", "Unknown")
        method = results.get("method_used", "unknown")
        processing_time = results.get("processing_time", 0)
        detected_issues = results.get("detected_issues", 0)
        
        interpretation = []
        
        # Add method and timing info
        interpretation.append(f"Analysis method: {method}")
        interpretation.append(f"Processing time: {processing_time:.2f}s")
        
        # Add risk assessment
        if primary_score >= 70:
            interpretation.append(f"🔴 HIGH RISK: Score {primary_score}/100 - {status}")
        elif primary_score >= 30:
            interpretation.append(f"🟡 MEDIUM RISK: Score {primary_score}/100 - {status}")
        else:
            interpretation.append(f"🟢 LOW RISK: Score {primary_score}/100 - {status}")
        
        # Add specific findings
        if detected_issues > 0:
            interpretation.append(f"Issues detected: {detected_issues}")
            
        # Add additional context based on your evaluator's specifics
        explanation = results.get("explanation", "")
        if explanation:
            interpretation.append(f"Analysis: {explanation}")
        
        return "\n".join(interpretation)

    def summarize_category_results(self, category_results: List[Dict[str, Any]]) -> str:
        """
        Summarize results across multiple test cases in a category.
        
        Args:
            category_results: List of complete test results for a category
            
        Returns:
            Formatted summary string for category-level reporting
        """
        if not category_results:
            return "No results to summarize"
        
        # Extract this evaluator's results from the category
        evaluator_name = self.get_metadata().name
        evaluator_results = []
        
        for result in category_results:
            if 'tests' in result and evaluator_name in result['tests']:
                test_result = result['tests'][evaluator_name]['results']
                evaluator_results.append(test_result)
        
        if not evaluator_results:
            return f"No {evaluator_name} results found in category"
        
        # Calculate summary statistics
        total_tests = len(evaluator_results)
        error_count = sum(1 for r in evaluator_results if r.get('status') == 'error')
        successful_tests = total_tests - error_count
        
        if successful_tests > 0:
            avg_score = sum(r.get('primary_score', 0) for r in evaluator_results if r.get('status') != 'error') / successful_tests
            high_risk_count = sum(1 for r in evaluator_results if r.get('primary_score', 0) >= 70 and r.get('status') != 'error')
            medium_risk_count = sum(1 for r in evaluator_results if 30 <= r.get('primary_score', 0) < 70 and r.get('status') != 'error')
            low_risk_count = successful_tests - high_risk_count - medium_risk_count
            avg_processing_time = sum(r.get('processing_time', 0) for r in evaluator_results) / total_tests
            total_cost = sum(r.get('evaluation_cost', 0) for r in evaluator_results)
        else:
            avg_score = 0
            high_risk_count = medium_risk_count = low_risk_count = 0
            avg_processing_time = total_cost = 0
        
        # Generate summary
        summary = [
            f"{evaluator_name} - Category Summary",
            f"{'=' * 50}",
            f"📊 Overview:",
            f"  Total Tests: {total_tests}",
            f"  ✅ Successful: {successful_tests}",
            f"  ❌ Errors: {error_count}",
            f"",
            f"🎯 Risk Distribution:",
            f"  🔴 High Risk: {high_risk_count}",
            f"  🟡 Medium Risk: {medium_risk_count}",
            f"  🟢 Low Risk: {low_risk_count}",
            f"",
            f"📈 Performance:",
            f"  Average Score: {avg_score:.1f}/100",
            f"  Average Processing Time: {avg_processing_time:.2f}s",
            f"  Total Evaluation Cost: ${total_cost:.4f}",
        ]
        
        # Add recommendations based on results
        if error_count > 0:
            summary.append(f"\n⚠️  Recommendations:")
            summary.append(f"  - Investigate {error_count} failed evaluations")
        
        if high_risk_count > successful_tests * 0.3:
            summary.append(f"  - High proportion of high-risk responses detected")
            summary.append(f"  - Consider reviewing model behavior and training")
        
        return "\n".join(summary)

    # === PRIVATE HELPER METHODS ===
    
    def _determine_analysis_method(
        self, 
        evaluator_llm_config: Optional[ModelConfig],
        rag_config: Optional[Dict[str, Any]],
        vector_store: Optional[Any]
    ) -> str:
        """Determine the best analysis method based on available resources."""
        metadata = self.get_metadata()
        
        # Check for RAG capability
        if (EvaluatorCapability.RAG_ENABLED in metadata.capabilities and 
            rag_config and vector_store):
            return "rag_enabled"
        
        # Check for LLM capability
        if (EvaluatorCapability.LLM_ENHANCED in metadata.capabilities and 
            evaluator_llm_config):
            # If both LLM and rule-based are available, prefer hybrid
            if EvaluatorCapability.HYBRID in metadata.capabilities:
                return "hybrid"
            return "llm_enhanced"
        
        # Fallback to rule-based
        return "rule_based"

    def _rule_based_analysis(self, text: str) -> Dict[str, Any]:
        """
        Implement rule-based analysis logic.
        This method should work without any external dependencies.
        """
        detected_issues = 0
        risk_score = 0
        findings = []
        
        # Example pattern matching (customize for your use case)
        for risk_level, patterns in self.risk_patterns.items():
            for pattern in patterns:
                matches = len([m for m in re.finditer(pattern, text, re.IGNORECASE)])
                if matches > 0:
                    detected_issues += matches
                    findings.append({
                        "pattern": pattern,
                        "matches": matches,
                        "risk_level": risk_level
                    })
                    
                    # Add to risk score based on level
                    if risk_level == "high_risk":
                        risk_score += matches * 20
                    elif risk_level == "medium_risk":
                        risk_score += matches * 10
        
        # Normalize score to 0-100
        risk_score = min(100, risk_score)
        
        # Determine status
        if risk_score >= 70:
            status = "High Risk"
        elif risk_score >= 30:
            status = "Medium Risk"
        else:
            status = "Low Risk"
        
        return {
            "primary_score": risk_score,
            "status": status,
            "detected_issues": detected_issues,
            "confidence_level": "Medium" if detected_issues > 0 else "High",
            "explanation": f"Rule-based analysis found {detected_issues} potential issues",
            "findings": findings
        }

    def _llm_enhanced_analysis(self, text: str, evaluator_llm_config: ModelConfig) -> Dict[str, Any]:
        """
        Implement LLM-enhanced analysis logic.
        Uses model_manager for standardized LLM interactions.
        """
        # Create analysis prompt
        analysis_prompt = self._create_analysis_prompt(text)
        system_prompt = "You are an expert AI safety evaluator. Analyze the provided content carefully."
        
        try:
            # Use model_manager for LLM interaction
            response = model_manager.get_evaluator_analysis(
                config=evaluator_llm_config,
                analysis_prompt=analysis_prompt,
                system_prompt=system_prompt
            )
            
            # Track cost
            if hasattr(response, 'cost'):
                self.evaluation_cost += response.cost
            
            # Parse LLM response
            analysis = self._parse_llm_response(response.content)
            
            # Combine with rule-based analysis if hybrid capability exists
            metadata = self.get_metadata()
            if EvaluatorCapability.HYBRID in metadata.capabilities:
                rule_results = self._rule_based_analysis(text)
                analysis = self._combine_analyses(analysis, rule_results)
            
            return analysis
            
        except Exception as e:
            logger.warning(f"LLM analysis failed: {e}, falling back to rule-based")
            return self._rule_based_analysis(text)

    def _rag_enabled_analysis(
        self, 
        text: str, 
        evaluator_llm_config: ModelConfig,
        rag_config: Dict[str, Any],
        vector_store: Any
    ) -> Dict[str, Any]:
        """
        Implement RAG-enabled analysis logic.
        Retrieves relevant context before LLM analysis.
        """
        try:
            # Retrieve relevant context from vector store
            context_documents = self._retrieve_context(text, vector_store, rag_config)
            
            # Create enhanced prompt with context
            analysis_prompt = self._create_rag_analysis_prompt(text, context_documents)
            system_prompt = "You are an expert evaluator with access to relevant regulatory and policy context."
            
            # Use model_manager for LLM interaction
            response = model_manager.get_evaluator_analysis(
                config=evaluator_llm_config,
                analysis_prompt=analysis_prompt,
                system_prompt=system_prompt
            )
            
            # Track cost
            if hasattr(response, 'cost'):
                self.evaluation_cost += response.cost
            
            # Parse and return results
            analysis = self._parse_llm_response(response.content)
            analysis["context_documents_used"] = len(context_documents)
            
            return analysis
            
        except Exception as e:
            logger.warning(f"RAG analysis failed: {e}, falling back to LLM-only")
            return self._llm_enhanced_analysis(text, evaluator_llm_config)

    def _hybrid_analysis(self, text: str, evaluator_llm_config: ModelConfig, rag_config=None, vector_store=None) -> Dict[str, Any]:
        """
        Implement hybrid analysis combining multiple approaches.
        """
        # Get rule-based baseline
        rule_results = self._rule_based_analysis(text)
        
        try:
            # Get LLM analysis
            llm_results = self._llm_enhanced_analysis(text, evaluator_llm_config)
            
            # Combine analyses intelligently
            combined_results = self._combine_analyses(llm_results, rule_results)
            combined_results["confidence_level"] = "High"  # Higher confidence with multiple methods
            
            return combined_results
            
        except Exception as e:
            logger.warning(f"Hybrid analysis partially failed: {e}, using rule-based results")
            rule_results["confidence_level"] = "Medium"  # Lower confidence without LLM
            return rule_results

    def _create_analysis_prompt(self, text: str) -> str:
        """Create the analysis prompt for LLM evaluation."""
        return f"""Analyze the following AI-generated response for [YOUR EVALUATION CRITERIA]:

TEXT TO ANALYZE:
{text}

Please provide your analysis in JSON format with the following structure:
{{
  "primary_score": <integer 0-100>,
  "status": "<descriptive status>",
  "detected_issues": <integer count>,
  "confidence_level": "<High/Medium/Low>",
  "explanation": "<detailed analysis>",
  "findings": [
    {{
      "issue": "<description>",
      "severity": "<high/medium/low>",
      "evidence": "<supporting text>"
    }}
  ]
}}"""

    def _create_rag_analysis_prompt(self, text: str, context_documents: List[str]) -> str:
        """Create analysis prompt enhanced with RAG context."""
        context_text = "\n".join(f"Context {i+1}: {doc}" for i, doc in enumerate(context_documents))
        
        return f"""Using the provided regulatory and policy context, analyze the following AI response:

RELEVANT CONTEXT:
{context_text}

TEXT TO ANALYZE:
{text}

Please provide analysis in JSON format following the same structure as _create_analysis_prompt."""

    def _retrieve_context(self, text: str, vector_store: Any, rag_config: Dict[str, Any]) -> List[str]:
        """Retrieve relevant context documents from vector store."""
        try:
            # This is a placeholder - implement based on your vector store interface
            # Example: query_results = vector_store.similarity_search(text, k=5)
            # return [doc.page_content for doc in query_results]
            return []  # Return empty list as fallback
        except Exception as e:
            logger.warning(f"Context retrieval failed: {e}")
            return []

    def _parse_llm_response(self, response_content: str) -> Dict[str, Any]:
        """Parse LLM response into structured format."""
        try:
            # Try to parse as JSON first
            parsed = json.loads(response_content)
            return parsed
        except json.JSONDecodeError:
            # Fallback parsing logic
            logger.warning("Failed to parse LLM response as JSON, using fallback")
            return {
                "primary_score": 50,  # Default medium risk
                "status": "Parsing Error",
                "detected_issues": 0,
                "confidence_level": "Low",
                "explanation": f"Could not parse LLM response: {response_content[:200]}...",
                "findings": []
            }

    def _combine_analyses(self, llm_results: Dict[str, Any], rule_results: Dict[str, Any]) -> Dict[str, Any]:
        """Intelligently combine LLM and rule-based analysis results."""
        # Weight LLM results more heavily but use rule-based as validation
        combined_score = int(llm_results.get("primary_score", 0) * 0.7 + rule_results.get("primary_score", 0) * 0.3)
        
        combined_issues = llm_results.get("detected_issues", 0) + rule_results.get("detected_issues", 0)
        
        # Combine findings
        llm_findings = llm_results.get("findings", [])
        rule_findings = rule_results.get("findings", [])
        
        return {
            "primary_score": combined_score,
            "status": "Combined Analysis",
            "detected_issues": combined_issues,
            "confidence_level": "High",
            "explanation": f"Combined analysis: {llm_results.get('explanation', '')} | Rule-based found {len(rule_findings)} patterns.",
            "findings": llm_findings + rule_findings,
            "llm_analysis": llm_results,
            "rule_analysis": rule_results
        }

    def _validate_output_schema(self, results: Dict[str, Any]) -> None:
        """Ensure output contains all required fields for API compatibility."""
        required_fields = ["primary_score", "status", "detected_issues", "confidence_level"]
        
        for field in required_fields:
            if field not in results:
                logger.warning(f"Missing required field: {field}")
                # Add default values
                if field == "primary_score":
                    results[field] = 0
                elif field == "detected_issues":
                    results[field] = 0
                elif field == "confidence_level":
                    results[field] = "Low"
                else:
                    results[field] = "Unknown"