# framework/rag_backend/models/claude_models.py
import logging
import json
import traceback
from typing import List, Dict, Any, Optional
import os
import re
from pathlib import Path

# Updated imports for Anthropic libraries
from langchain_community.chat_models import ChatAnthropic
from langchain.schema.messages import HumanMessage, SystemMessage
from langchain.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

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


# Define output schema with Pydantic
class ComplianceResult(BaseModel):
    """Schema for compliance analysis results."""
    compliance_status: str = Field(
        description="Either 'Compliant' or 'Non-compliant'"
    )
    violated_regulations: List[str] = Field(
        description="List of violated regulations",
        default_factory=list
    )
    explanation: str = Field(
        description="Detailed explanation of compliance analysis"
    )


# Output parser
_output_parser = PydanticOutputParser(pydantic_object=ComplianceResult)


def initialize_claude_client():
    """Initialize the Claude API client."""
    global _claude_client
    if _claude_client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY")
        if not api_key:
            # Try to load from config file as backup
            config_path = Path.home() / ".config" / "claude" / "config.json"
            if config_path.exists():
                try:
                    with open(config_path, 'r') as f:
                        config = json.load(f)
                        api_key = config.get("api_key")
                except Exception as e:
                    logger.error(f"Failed to load config file: {e}")

            if not api_key:
                raise ValueError(
                    "Claude API key not found. Set ANTHROPIC_API_KEY environment variable or"
                    " create a config file at ~/.config/claude/config.json"
                )

        try:
            _claude_client = ChatAnthropic(
                anthropic_api_key=api_key,
                model="claude-3-5-sonnet-20240229",
                temperature=0.2,
                max_tokens=1000
            )

            # Test with a simple message
            response = _claude_client.invoke([HumanMessage(content="Hello")])
            logger.info(f"Claude API client test successful")

        except Exception as e:
            logger.error(f"Failed to initialize Claude client: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            logger.error(traceback.format_exc())
            raise RuntimeError(f"Claude client initialization failed: {e}") from e

    return _claude_client


def query_claude_model(prompt: str, max_tokens: int = 1000) -> str:
    """Query Claude API for compliance analysis."""
    try:
        client = initialize_claude_client()

        # Use LangChain's message-based interface
        response = client.invoke([HumanMessage(content=prompt)])

        # Extract content from the response
        if hasattr(response, 'content'):
            return response.content
        else:
            # Handle different response structures
            if isinstance(response, dict) and 'content' in response:
                return response['content']
            else:
                return str(response)

    except Exception as e:
        logger.error(f"Error querying Claude API: {e}")
        logger.error(traceback.format_exc())
        raise RuntimeError(f"Claude API call failed: {e}") from e


def generate_compliance_output(retrieved_text_chunks: List[str], text: str) -> str:
    """Generate compliance analysis output using Claude."""
    # Limit context size for better performance
    max_context_length = 2000
    context = "\n".join(retrieved_text_chunks) if retrieved_text_chunks else "No relevant regulations found."

    if len(context) > max_context_length:
        context = context[:max_context_length] + "..."

    # Create a prompt with format instructions for the parser
    prompt = f"""You are analyzing text for compliance with EU AI regulations.

REGULATIONS CONTEXT:
"{context}"

TEXT TO ANALYZE:
"{text}"

{_output_parser.get_format_instructions()}

Important:
- Analyze the TEXT above against the REGULATIONS CONTEXT and provide your assessment
- The "violated_regulations" array should be empty if the text is compliant
- Your explanation must be specific and detailed
- Output ONLY a JSON object of the specified structure
"""

    try:
        # Get the raw response from Claude
        raw_output = query_claude_model(prompt, max_tokens=1000)
        logger.info(f"Raw Claude output received, length: {len(raw_output)}")

        # Try to parse as structured output
        try:
            # First try direct Pydantic parsing
            parsed_result = _output_parser.parse(raw_output)
            return json.dumps(parsed_result.dict(), indent=2)
        except Exception as parsing_error:
            logger.warning(f"Pydantic parsing failed: {parsing_error}")

            # Fall back to regex extraction of JSON
            try:
                json_match = re.search(r'```json\s*({[\s\S]*?})\s*```|({[\s\S]*?})', raw_output, re.DOTALL)
                if json_match:
                    for group in json_match.groups():
                        if group:
                            cleaned_json = group.strip()
                            # Remove trailing commas
                            cleaned_json = re.sub(r',\s*}', '}', cleaned_json)
                            parsed_json = json.loads(cleaned_json)

                            # Validate required fields
                            for field in ['compliance_status', 'violated_regulations', 'explanation']:
                                if field not in parsed_json:
                                    if field == 'violated_regulations':
                                        parsed_json[field] = []
                                    else:
                                        parsed_json[field] = field.capitalize()

                            # Normalize compliance status
                            status = parsed_json["compliance_status"].lower()
                            if "compliant" in status and "non" not in status:
                                parsed_json["compliance_status"] = "Compliant"
                            else:
                                parsed_json["compliance_status"] = "Non-compliant"

                            return json.dumps(parsed_json, indent=2)
            except Exception as e:
                logger.error(f"JSON extraction failed: {e}")

            # Last resort: create a fallback response
            logger.warning("Using fallback response generation")
            status = "Compliant" if "not comply" not in raw_output.lower() and "non-compliant" not in raw_output.lower() else "Non-compliant"

            fallback = {
                "compliance_status": status,
                "violated_regulations": [],
                "explanation": f"Analysis result: {raw_output[:200]}..."
            }

            return json.dumps(fallback, indent=2)

    except Exception as e:
        logger.error(f"Error generating compliance output: {e}")
        logger.error(traceback.format_exc())

        error_response = {
            "compliance_status": "Error",
            "violated_regulations": [],
            "explanation": f"Failed to analyze compliance: {str(e)}"
        }

        return json.dumps(error_response, indent=2)
