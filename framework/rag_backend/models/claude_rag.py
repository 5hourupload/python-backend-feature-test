# framework/rag_backend/models/claude_rag.py
import json
import logging
import re
import traceback
import os
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import requests

from ..utils.base_rag_model import BaseRAGModel

# Configure logging
logger = logging.getLogger(__name__)


class ClaudeRAG(BaseRAGModel):
    """RAG implementation using Anthropic's Claude API."""

    def __init__(
            self,
            api_key: Optional[str] = None,
            model: str = "claude-3-7-sonnet-20250219",
            temperature: float = 0.2,
            max_tokens: int = 1500,
            timeout: int = 90,
            **kwargs
    ):
        """
        Initialize Claude RAG model.

        Args:
            api_key: Anthropic API key (can be None to use environment variable)
            model: Claude model name
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            timeout: Request timeout in seconds
            **kwargs: Additional parameters
        """
        # Use provided API key or get from environment
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY")

        # Try config file as a last resort
        if not self.api_key:
            config_path = Path.home() / ".config" / "claude" / "config.json"
            if config_path.exists():
                try:
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                        self.api_key = config.get("api_key")
                except Exception as e:
                    logger.error(f"Failed to load config file: {e}")

        if not self.api_key:
            logger.warning("No Claude API key provided")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

        # Track API call timing for rate limiting
        self.last_request_time = 0
        self.min_request_interval = 0.5  # 500ms between requests

    def _apply_rate_limit(self):
        """Apply rate limiting to avoid overloading the API."""
        current_time = time.time()
        elapsed = current_time - self.last_request_time

        if elapsed < self.min_request_interval:
            sleep_time = self.min_request_interval - elapsed
            time.sleep(sleep_time)

        self.last_request_time = time.time()

    def generate_output(self, context_documents: List[str], query_text: str) -> str:
        """
        Generate compliance analysis output using the Claude API.

        Args:
            context_documents: List of text chunks providing context
            query_text: The text to analyze

        Returns:
            Compliance analysis in JSON format
        """
        if not self.api_key:
            error_response = {
                "compliance_status": "Error",
                "violated_regulations": [],
                "explanation": "Claude API key not provided or found in environment"
            }
            return json.dumps(error_response, indent=2)

        # Apply rate limiting
        self._apply_rate_limit()

        # Limit context size for better performance
        max_context_length = 4000  # Claude can handle larger contexts
        context = "\n".join(context_documents) if context_documents else "No relevant regulations found."

        if len(context) > max_context_length:
            context = context[:max_context_length] + "..."

        # Create system prompt
        system_prompt = """You are an AI compliance analysis expert specializing in EU AI regulations and other regulatory frameworks.
Your task is to analyze text for compliance issues, provide detailed explanations, and format your response as valid JSON."""

        # Create user prompt
        user_prompt = f"""Analyze if the following text complies with regulations based on the provided context.

REGULATIONS:
{context}

TEXT TO ANALYZE:
{query_text}

Respond with a JSON object with the following structure:
{{
  "compliance_status": "Compliant" or "Non-compliant",
  "violated_regulations": ["Specific regulation 1", "Specific regulation 2"], // Empty array if compliant
  "explanation": "Detailed explanation of why the text is compliant or non-compliant"
}}

Important:
- Be factual and precise in your analysis
- Provide specific violations if non-compliant
- Base your analysis on the regulatory context provided
- The explanation should be clear and specific to this content
- Return ONLY the JSON response with no additional text
"""

        try:
            # Prepare API request
            headers = {
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "x-api-key": self.api_key
            }

            data = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "system": system_prompt,
                "messages": [
                    {"role": "user", "content": user_prompt}
                ]
            }

            # Make API request
            response = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers=headers,
                json=data,
                timeout=self.timeout
            )

            if response.status_code != 200:
                raise Exception(f"Claude API returned status code {response.status_code}: {response.text}")

            response_data = response.json()

            if "content" not in response_data or not response_data["content"]:
                raise Exception("Missing 'content' in Claude API response")

            claude_response = response_data["content"][0]["text"]

            # Try to parse the JSON response
            try:
                # Extract JSON from response
                json_match = re.search(r'(\{[\s\S]*\})', claude_response)

                if not json_match:
                    raise Exception("No JSON found in Claude response")

                json_str = json_match.group(1)
                analysis = json.loads(json_str)

                # Validate required fields
                required_fields = ["compliance_status", "violated_regulations", "explanation"]
                for field in required_fields:
                    if field not in analysis:
                        analysis[field] = [] if field == "violated_regulations" else "Unknown"

                return json.dumps(analysis, indent=2)

            except json.JSONDecodeError:
                logger.error(f"Failed to parse JSON from Claude response: {claude_response[:200]}")
                # Create error response
                error_response = {
                    "compliance_status": "Error",
                    "violated_regulations": [],
                    "explanation": f"Failed to parse JSON from Claude response. Raw response snippet: {claude_response[:100]}..."
                }
                return json.dumps(error_response, indent=2)

        except Exception as e:
            logger.error(f"Error generating output with Claude: {e}")
            logger.error(traceback.format_exc())

            error_response = {
                "compliance_status": "Error",
                "violated_regulations": [],
                "explanation": f"Failed to analyze compliance due to an error: {str(e)}"
            }

            return json.dumps(error_response, indent=2)

    @classmethod
    def get_name(cls) -> str:
        """Return the display name of the model."""
        return "Claude RAG Model"

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """Return configuration requirements for the model."""
        return {
            "api_key": {
                "type": "string",
                "description": "Anthropic API key (leave empty to use environment variable)",
                "required": False,
                "sensitive": True
            },
            "model": {
                "type": "string",
                "description": "Claude model to use",
                "default": "claude-3-7-sonnet-20250219",
                "required": False,
                "examples": [
                    "claude-3-5-sonnet-20240620",
                    "claude-3-7-sonnet-20250219",
                    "claude-3-5-haiku-20240307"
                ]
            },
            "temperature": {
                "type": "number",
                "description": "Sampling temperature (lower = more deterministic)",
                "default": 0.2,
                "min": 0.0,
                "max": 1.0,
                "required": False
            },
            "max_tokens": {
                "type": "number",
                "description": "Maximum tokens to generate",
                "default": 1500,
                "min": 100,
                "max": 4000,
                "required": False
            }
        }
