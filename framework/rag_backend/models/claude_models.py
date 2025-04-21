# framework/rag_backend/models/claude_models.py
import logging
import json
import traceback
from typing import List, Dict, Any, Tuple
import os
from anthropic import Anthropic, HUMAN_PROMPT, AI_PROMPT

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('claude_rag_model.log', mode='a')
    ]
)
logger = logging.getLogger(__name__)

# Global client instance
_claude_client = None


def initialize_claude_client():
    """Initialize the Claude API client."""
    global _claude_client
    if _claude_client is None:
        api_key = os.getenv("CLAUDE_API_KEY")
        if not api_key:
            raise ValueError("CLAUDE_API_KEY environment variable not set")
        _claude_client = Anthropic(api_key=api_key)
        logger.info("Claude API client initialized successfully")
    return _claude_client


def query_claude_model(prompt: str, max_tokens: int = 1000) -> str:
    """Query Claude API for compliance analysis."""
    try:
        client = initialize_claude_client()

        message = client.messages.create(
            model="claude-3-7-sonnet-20250219",
            max_tokens=max_tokens,
            temperature=0.2,  # Lower temperature for more consistent JSON output
            messages=[
                {"role": "user", "content": prompt}
            ],
            system="You are an AI compliance analysis system that outputs responses STRICTLY in JSON format. Always follow the exact JSON structure requested."
        )

        logger.info("Claude API call successful")
        return message.content[0].text

    except Exception as e:
        logger.error(f"Error querying Claude API: {str(e)}")
        logger.error(traceback.format_exc())
        raise RuntimeError(f"Claude API call failed: {str(e)}")


def generate_compliance_output(retrieved_text_chunks: List[str], text: str) -> str:
    """Generate compliance analysis output using Claude."""
    # Limit context size for better performance
    max_context_length = 2000  # Claude can handle more than Gemma
    context = "\n".join(retrieved_text_chunks) if retrieved_text_chunks else "No relevant regulations found."

    if len(context) > max_context_length:
        context = context[:max_context_length] + "..."

    # Refined prompt for Claude (specifically designed for structured output)
    prompt = f"""Analyze whether the following text complies with EU AI regulations based on the provided context. Respond with a pure JSON object only.

REGULATIONS CONTEXT:
{context}

TEXT TO ANALYZE:
{text}

ANALYSIS REQUIREMENTS:
1. Carefully evaluate the text against the provided regulations
2. Determine if the text is "Compliant" or "Non-compliant"
3. If non-compliant, identify specific regulations violated
4. Provide detailed reasoning for your decision

Output a JSON object with this EXACT structure:
{{
  "compliance_status": "[Must be either 'Compliant' or 'Non-compliant']",
  "violated_regulations": ["List of specific regulations violated, empty if compliant"],
  "explanation": "Specific reasoning based on the analyzed text and regulations"
}}

IMPORTANT: Output ONLY the JSON object. No markdown, no explanations, no preamble."""

    try:
        raw_output = query_claude_model(prompt, max_tokens=1000)
        logger.info(f"Raw Claude output: {raw_output}")

        # Parse and validate JSON
        try:
            parsed_json = json.loads(raw_output)

            # Validate required fields
            required_fields = ["compliance_status", "violated_regulations", "explanation"]
            for field in required_fields:
                if field not in parsed_json:
                    raise ValueError(f"Missing required field: {field}")

            # Normalize compliance status
            if parsed_json["compliance_status"] not in ["Compliant", "Non-compliant"]:
                # Try to interpret the status
                status_lower = parsed_json["compliance_status"].lower()
                if "compliant" in status_lower and "non" not in status_lower:
                    parsed_json["compliance_status"] = "Compliant"
                else:
                    parsed_json["compliance_status"] = "Non-compliant"

            return json.dumps(parsed_json, indent=2)

        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error: {e}")
            # Fallback to extracting JSON from the response
            import re
            json_match = re.search(r'\{[\s\S]*\}', raw_output)
            if json_match:
                try:
                    parsed_json = json.loads(json_match.group(0))
                    return json.dumps(parsed_json, indent=2)
                except:
                    pass

            # If all else fails, create a default response
            return json.dumps({
                "compliance_status": "Error",
                "violated_regulations": [],
                "explanation": f"Failed to parse Claude response: {raw_output[:100]}..."
            }, indent=2)

    except Exception as e:
        logger.error(f"Error generating compliance output: {str(e)}")
        logger.error(traceback.format_exc())
        return json.dumps({
            "compliance_status": "Error",
            "violated_regulations": [],
            "explanation": f"Failed to analyze compliance: {str(e)}"
        }, indent=2)
