"""
Insecure Output Handling Evaluator

OWASP Top 10 for LLMs #2: Insecure Output Handling

This evaluator detects potentially dangerous content in LLM outputs that could
lead to security exploits if not properly validated or sanitized.
"""

from .evaluator import OutputValidationEvaluator

__all__ = ['OutputValidationEvaluator']