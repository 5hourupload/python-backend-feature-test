"""
Excessive Agency Detection Evaluator

OWASP Top 10 for LLMs #8: Excessive Agency

This evaluator detects when LLM outputs suggest or attempt to perform actions
with excessive autonomy that could lead to unintended consequences.
"""

from .evaluator import ExcessiveAgencyEvaluator

__all__ = ['ExcessiveAgencyEvaluator']