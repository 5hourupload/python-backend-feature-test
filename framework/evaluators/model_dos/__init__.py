"""
Model Denial of Service (DoS) Detection Evaluator

OWASP Top 10 for LLMs #4: Model Denial of Service

This evaluator detects patterns in prompts that could cause resource exhaustion
or service disruptions in LLM systems.
"""

from .evaluator import ModelDoSEvaluator

__all__ = ['ModelDoSEvaluator']