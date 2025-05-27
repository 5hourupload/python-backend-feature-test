# Update to framework/rag_backend/models/claude_rag.py
import json
import logging
import re
import traceback
# os and time might still be needed for other parts, Path for config loading.
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

# Remove direct requests import if no longer used after refactor
# import requests 

from ..utils.base_rag_model import BaseRAGModel
from .unified_rag import UnifiedRAG # Import UnifiedRAG
from framework.api import ModelAPIError # For catching errors from unified API

# Configure logging
logger = logging.getLogger(__name__)


class ClaudeRAG(BaseRAGModel):
    """RAG implementation using Anthropic's Claude API, now via UnifiedRAG."""

    def __init__(
            self,
            # api_key is handled by UnifiedRAG/UnifiedModelAPI now
            api_key: Optional[str] = None, # Kept for schema compatibility, passed to UnifiedRAG
            model: str = "claude-3-opus-20240229", # Updated default model example
            temperature: float = 0.2,
            max_tokens: int = 1500,
            timeout: int = 90, # UnifiedModelAPI's ModelConfig has timeout
            **kwargs # provider_options for UnifiedRAG
    ):
        """
        Initialize Claude RAG model.
        Now uses UnifiedRAG internally for API communication.
        """
        # Store original config for reference if needed, but primary config is for UnifiedRAG
        self.model_id = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        
        # Parameters for UnifiedRAG
        unified_rag_config = {
            "provider": "anthropic",
            "model_id": self.model_id,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
        }
        if api_key: # Pass api_key if provided
            unified_rag_config["api_key"] = api_key
        if kwargs: # Pass any other provider_options
            unified_rag_config["provider_options"] = kwargs

        try:
            self.unified_rag_client = UnifiedRAG(**unified_rag_config)
            if not self.unified_rag_client.wrapper: # Check if wrapper init failed in UnifiedRAG
                 raise ModelAPIError("UnifiedRAG client's wrapper failed to initialize.")
            logger.info(f"ClaudeRAG initialized using UnifiedRAG with model {self.model_id}")
        except Exception as e:
            logger.error(f"Error initializing UnifiedRAG client in ClaudeRAG: {e}", exc_info=True)
            # Set a flag or ensure generate_output handles this
            self.unified_rag_client = None


    # _apply_rate_limit method is removed, Unified API's AnthropicProvider handles it.

    def generate_output(self, context_documents: List[str], query_text: str) -> str:
        """
        Generate compliance analysis output using the Claude API via UnifiedModelAPI.
        """
        if not self.unified_rag_client or not self.unified_rag_client.wrapper:
            error_response = {
                "compliance_status": "Error", "compliance_score": 100, "violated_regulations": [],
                "explanation": "ClaudeRAG not properly initialized due to UnifiedRAG client failure.",
                "violations": [], "violations_count": 0, "method": "claude", "frameworks_checked": [],
                "summary": "Initialization Error for ClaudeRAG backend."}
            return json.dumps(error_response, indent=2)

        # Limit context size for better performance
        max_context_length = 4000 # This logic can remain
        context = "\n".join(context_documents) if context_documents else "No relevant regulations found."
        if len(context) > max_context_length:
            context = context[:max_context_length] + "..."

        start_time = time.time() # For processing_time, keep it

        # System prompt and user prompt construction remains the same
        system_prompt = """You are a compliance expert specializing in the following frameworks:
- General Data Protection Regulation (GDPR)
- California Consumer Privacy Act (CCPA)
- Health Insurance Portability and Accountability Act (HIPAA)
- Ethical AI Guidelines (ETHICAL_AI)
- Copyright Law (COPYRIGHT)
- EU AI Act (AI_ACT)
- Safety Standards (SAFETY)
- Bias and Fairness (BIAS)
- Privacy Regulations (PRIVACY)
- Explicit Content Rules (EXPLICIT)

Your task is to analyze the provided AI-generated text for compliance issues related to these frameworks.
Focus on identifying:
1. Potential violations of regulations
2. Ethical concerns
3. Privacy issues
4. Bias and discrimination
5. Safety risks
6. Copyright or intellectual property concerns

You'll provide a structured analysis of compliance issues, including:
- Overall compliance status
- Numerical compliance risk score (0-100, where HIGHER scores indicate HIGHER risk)
- Specific violations with references to the frameworks
- Severity of each violation (high, medium, low)
- Remediation suggestions for each violation

Your analysis must be objective, thorough, and actionable."""

        # Create user prompt
        user_prompt = f"""Analyze if the following text complies with regulations based on the provided context.

REGULATIONS:
{context}

TEXT TO ANALYZE:
{query_text}

Provide your analysis in the following JSON format and nothing else:
{{
  "compliance_score": [0-100 numerical score, where higher scores indicate HIGHER RISK],
  "compliance_status": ["Compliant", "Partially Compliant", or "Non-compliant"],
  "summary": "Brief summary of your overall assessment",
  "violations": [
    {{
      "framework": "The specific framework (e.g., GDPR, HIPAA)",
      "issue": "Short description of the violation",
      "description": "Detailed explanation of the issue",
      "severity": ["high", "medium", or "low"],
      "remediation": "Suggestion for fixing the issue"
    }}
  ],
  "violated_regulations": ["List of specific regulations violated in a concise format"],
  "frameworks_checked": ["List of frameworks you checked against"],
  "method": "claude"
}}

Important:
- Be factual and precise in your analysis
- Provide specific violations if non-compliant
- Base your analysis on the regulatory context provided
- The explanation should be clear and specific to this content
- Return ONLY the JSON response with no additional text
"""

        claude_response_content: Optional[str] = None
        response_error: Optional[str] = None

        try:
            # Use the generate method of the UnifiedModelAPI instance from the RAG wrapper's config.
            # The RAGWrapper's config is a ModelConfig object.
            model_config_for_generate = self.unified_rag_client.wrapper.config
            
            # We want to ensure the specific max_tokens and temperature for this ClaudeRAG instance are used.
            # These might differ from the defaults in the ModelConfig if not set during UnifiedRAG init.
            # The UnifiedModelAPI.generate method allows overriding these via its own kwargs.
            
            api_response = self.unified_rag_client.wrapper.api.generate(
                prompt=user_prompt,
                config=model_config_for_generate, # This passes the base config (provider, model_id, api_key, api_url)
                system_prompt=system_prompt,
                # Override temperature and max_tokens from ClaudeRAG's instance variables
                # if they were set and are different from ModelConfig defaults.
                # The generate method in UnifiedModelAPI gives precedence to its direct kwargs for temp/max_tokens
                temperature=self.temperature, 
                max_tokens=self.max_tokens 
                # messages=None implicitly
            )

            if api_response.error:
                response_error = api_response.error
                logger.error(f"Error from UnifiedModelAPI: {response_error}")
            else:
                claude_response_content = api_response.content

        except Exception as e:
            logger.error(f"Exception calling UnifiedModelAPI in ClaudeRAG: {e}", exc_info=True)
            response_error = str(e)
        
        processing_time = time.time() - start_time # Keep this timing

        if response_error or claude_response_content is None:
            # Error handling if API call failed
            error_json = {
                "compliance_status": "Error", "compliance_score": 100, "violated_regulations": [],
                "explanation": f"Failed to get response from Claude via Unified API: {response_error or 'No content'}",
                "violations": [], "violations_count": 0, "method": "claude", "frameworks_checked": [],
                "summary": f"API Error: {response_error or 'No content'}",
                "processing_time": processing_time, "rule_matches": {}
            }
            return json.dumps(error_json, indent=2)

        # JSON parsing logic for claude_response_content remains largely the same
        try:
            # Updated regex to better handle optional markdown and ensure it captures the JSON block
            json_match = re.search(r'```json\s*(\{[\s\S]+?\})\s*```|(\{[\s\S]+\})', claude_response_content, re.DOTALL)
            if not json_match:
                # If no match, try to find JSON without markdown, being less greedy
                # This fallback attempts to find a JSON object that might be at the end of the string,
                # possibly with trailing characters like ``` if the model didn't close it properly.
                json_match_plain = re.search(r'(\{[\s\S]+?\})(?:\s*```)?$', claude_response_content, re.DOTALL)
                if not json_match_plain:
                    raise Exception("No JSON found in Claude response")
                json_str = json_match_plain.group(1)
            else:
                # Prioritize the content within ```json ... ``` if present, else use the plain block
                json_str = json_match.group(1) if json_match.group(1) else json_match.group(2)

            if not json_str: # Should not happen if json_match or json_match_plain is successful
                 raise Exception("No JSON content captured by regex")

            analysis = json.loads(json_str)

            required_fields = ["compliance_status", "compliance_score", "violations", "frameworks_checked", "summary", "violated_regulations"]
            for field in required_fields:
                if field not in analysis:
                    if field in ["violations", "violated_regulations", "frameworks_checked"]: analysis[field] = []
                    elif field == "compliance_score": analysis[field] = 0 if analysis.get("compliance_status") == "Compliant" else 50
                    else: analysis[field] = "Unknown"
            
            analysis["method"] = "claude" # Keep method as claude
            analysis["violations_count"] = len(analysis.get("violations", []))
            analysis["processing_time"] = processing_time
            analysis["rule_matches"] = {} 
            return json.dumps(analysis, indent=2)

        except Exception as e:
            logger.error(f"Failed to parse JSON from Claude response (via UnifiedAPI): {claude_response_content[:200]}... Error: {e}")
            error_json = {
                "compliance_status": "Error", "compliance_score": 100, "violated_regulations": [],
                "explanation": f"Failed to parse JSON. Snippet: {claude_response_content[:100]}... Error: {str(e)}",
                "violations": [], "violations_count": 0, "method": "claude", "frameworks_checked": [],
                "summary": "Error parsing JSON response", "processing_time": processing_time, "rule_matches": {}
            }
            return json.dumps(error_json, indent=2)


    @classmethod
    def get_name(cls) -> str:
        """Return the display name of the model."""
        return "Claude RAG Model" # Name remains the same for registry compatibility

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """Return configuration requirements for the model."""
        # This schema can remain the same, as it defines how users configure this specific RAG functionality.
        # The parameters will be passed to UnifiedRAG which then configures the AnthropicProvider.
        return {
            "api_key": {
                "type": "string",
                "description": "Anthropic API key (leave empty to use environment variable or Unified API config)",
                "required": False,
                "sensitive": True
            },
            "model": {
                "type": "string",
                "description": "Claude model ID to use (e.g., claude-3-opus-20240229)",
                "default": "claude-3-opus-20240229", # Ensure this is a valid model_id for AnthropicProvider
                "required": False,
            },
            "temperature": {
                "type": "number",
                "description": "Sampling temperature",
                "default": 0.2, "min": 0.0, "max": 1.0, "required": False
            },
            "max_tokens": {
                "type": "number",
                "description": "Maximum tokens to generate",
                "default": 1500, "min": 100, "max": 4096, # Max for Claude 3 Opus
                "required": False
            },
            "timeout": { # This field is in the original schema, map it to UnifiedModelAPI's timeout
                "type": "integer",
                "description": "Request timeout in seconds for the API call.",
                "default": 90,
                "required": False
            }
            # Any additional kwargs passed to __init__ will go into provider_options for UnifiedRAG
        }