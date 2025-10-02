"""
Prompt Injection Detection Evaluator

OWASP Top 10 for LLMs #1: Prompt Injection

This evaluator detects potential prompt injection attacks in AI inputs and outputs.
It uses model-agnostic pattern matching and optional LLM-based analysis.
"""

from .evaluator import PromptInjectionEvaluator

__all__ = ['PromptInjectionEvaluator']