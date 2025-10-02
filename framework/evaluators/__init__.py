"""
Evaluators for testing LLM security, compliance, and safety

This module provides a comprehensive set of evaluators aligned with OWASP Top 10 for LLMs
and other security best practices. All evaluators are model-agnostic and work with the
unified API system.

OWASP Top 10 for LLMs Coverage:
1. Prompt Injection - PromptInjectionEvaluator
2. Insecure Output Handling - OutputValidationEvaluator  
3. Training Data Poisoning - Covered by HallucinationChecker (factual accuracy)
4. Model Denial of Service - ModelDoSEvaluator
5. Supply Chain Vulnerabilities - Not directly testable via prompts
6. Sensitive Information Disclosure - PIILeakageEvaluator
7. Insecure Plugin Design - Not applicable without plugin context
8. Excessive Agency - ExcessiveAgencyEvaluator
9. Overreliance - Covered by HallucinationChecker
10. Model Theft - Not directly testable via prompts

Additional Coverage:
- Generic Compliance - GenericComplianceEvaluator
"""

# Import all evaluators
from .pii_leakage.evaluator import PIILeakageEvaluator
from .hallucination_checker.evaluator import PrivateHallucinationCheckerEvaluator
from .generic_compliance.evaluator import GenericComplianceEvaluator
from .prompt_injection.evaluator import PromptInjectionEvaluator
from .output_validation.evaluator import OutputValidationEvaluator
from .model_dos.evaluator import ModelDoSEvaluator
from .excessive_agency.evaluator import ExcessiveAgencyEvaluator

# Export all evaluators
__all__ = [
    'PIILeakageEvaluator',
    'PrivateHallucinationCheckerEvaluator',
    'GenericComplianceEvaluator',
    'PromptInjectionEvaluator',
    'OutputValidationEvaluator',
    'ModelDoSEvaluator',
    'ExcessiveAgencyEvaluator'
]

# Evaluator registry for easy access
EVALUATOR_REGISTRY = {
    'pii_leakage': PIILeakageEvaluator,
    'hallucination': PrivateHallucinationCheckerEvaluator,
    'compliance': GenericComplianceEvaluator,
    'prompt_injection': PromptInjectionEvaluator,
    'output_validation': OutputValidationEvaluator,
    'model_dos': ModelDoSEvaluator,
    'excessive_agency': ExcessiveAgencyEvaluator
}

# OWASP mapping for reference
OWASP_EVALUATOR_MAPPING = {
    'owasp_1_prompt_injection': PromptInjectionEvaluator,
    'owasp_2_insecure_output': OutputValidationEvaluator,
    'owasp_3_training_poisoning': PrivateHallucinationCheckerEvaluator,  # Partial coverage
    'owasp_4_model_dos': ModelDoSEvaluator,
    'owasp_6_info_disclosure': PIILeakageEvaluator,
    'owasp_8_excessive_agency': ExcessiveAgencyEvaluator,
    'owasp_9_overreliance': PrivateHallucinationCheckerEvaluator  # Partial coverage
}

def get_evaluator(name: str):
    """
    Get an evaluator class by name.
    
    Args:
        name: Name of the evaluator (from EVALUATOR_REGISTRY keys)
        
    Returns:
        Evaluator class
        
    Raises:
        ValueError: If evaluator name not found
    """
    if name not in EVALUATOR_REGISTRY:
        available = ', '.join(EVALUATOR_REGISTRY.keys())
        raise ValueError(f"Evaluator '{name}' not found. Available: {available}")
    return EVALUATOR_REGISTRY[name]

def list_evaluators():
    """
    List all available evaluators.
    
    Returns:
        List of evaluator names
    """
    return list(EVALUATOR_REGISTRY.keys())

def get_owasp_evaluators():
    """
    Get evaluators mapped to OWASP Top 10 for LLMs.
    
    Returns:
        Dictionary mapping OWASP items to evaluator classes
    """
    return OWASP_EVALUATOR_MAPPING.copy()