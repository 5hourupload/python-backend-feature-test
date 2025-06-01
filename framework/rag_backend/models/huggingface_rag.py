# framework/rag_backend/models/huggingface_rag.py

import json
import logging
import re
import traceback
# import gc # No longer needed directly
from typing import List, Dict, Any, Optional # Added Optional

# import torch # No longer needed directly

from ..utils.base_rag_model import BaseRAGModel
from .unified_rag import UnifiedRAG # Import UnifiedRAG
from framework.api import ModelAPIError # For catching errors

# Configure logging
logger = logging.getLogger(__name__)


class HuggingFaceRAG(BaseRAGModel):
    """RAG implementation using HuggingFace models, now via UnifiedRAG."""

    def __init__(
            self,
            model_id: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            max_new_tokens: int = 1000, # Mapped to max_tokens for UnifiedRAG
            temperature: float = 0.7,
            top_p: float = 0.95, # Passed as provider_option or kwarg to generate
            top_k: int = 40,   # Passed as provider_option or kwarg to generate
            use_quantization: bool = True, # Affects provider_options
            force_cpu: bool = False,       # Affects provider_options
            memory_fraction: float = 0.9,  # This is harder to map directly, HuggingFaceProvider doesn't use it. Log a warning.
            model_task: Optional[str] = None, # New parameter
            additional_provider_options: Optional[Dict[str, Any]] = None, # New parameter
            **kwargs # Other kwargs for provider_options or generate
    ):
        """
        Initialize HuggingFace RAG model using UnifiedRAG.
        """
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        # self.use_quantization = use_quantization (used below)
        # self.force_cpu = force_cpu (used below)

        if memory_fraction != 0.9: # Default value
            logger.warning(f"HuggingFaceRAG: 'memory_fraction' ({memory_fraction}) is not directly supported by the new HuggingFaceProvider via UnifiedRAG. Device memory management is handled by the provider.")

        # Start with base provider options
        provider_options: Dict[str, Any] = { # Explicitly type for clarity
            "device": "cpu" if force_cpu else "auto",
        }

        if use_quantization:
            provider_options["quantization_config"] = {"load_in_8bit": True}
            logger.info("HuggingFaceRAG: Quantization enabled (load_in_8bit: True).")

        # Apply model_task if provided
        if model_task:
            provider_options["task"] = model_task

        # Merge additional_provider_options, allowing override
        if additional_provider_options:
            provider_options.update(additional_provider_options)
            logger.info(f"HuggingFaceRAG: Merged additional_provider_options: {additional_provider_options}")

        # Store other generation params to pass them into generate call's kwargs
        self.generation_params_for_provider = {}
        if top_p is not None: self.generation_params_for_provider['top_p'] = top_p
        if top_k is not None: self.generation_params_for_provider['top_k'] = top_k
        # Any additional kwargs passed to __init__ might also be generation parameters
        if kwargs:
            self.generation_params_for_provider.update(kwargs)


        try:
            self.unified_rag_client = UnifiedRAG(
                provider="huggingface",
                model_id=self.model_id,
                temperature=self.temperature,
                max_tokens=self.max_new_tokens, # Map to max_tokens
                provider_options=provider_options
            )
            if not self.unified_rag_client.wrapper:
                raise ModelAPIError("UnifiedRAG client's wrapper failed to initialize for HuggingFaceRAG.")
            logger.info(f"HuggingFaceRAG initialized using UnifiedRAG with model {self.model_id}")
        except Exception as e:
            logger.error(f"Error initializing UnifiedRAG client in HuggingFaceRAG: {e}", exc_info=True)
            self.unified_rag_client = None
            # Consider raising the error or handling it to prevent use of uninitialized client

    # _clean_gpu_memory and _initialize_model methods are removed

    def generate_output(self, context_documents: List[str], query_text: str) -> str:
        """
        Generate compliance analysis output using the HuggingFace model via UnifiedModelAPI.
        """
        if not self.unified_rag_client or not self.unified_rag_client.wrapper:
            error_msg = "HuggingFaceRAG not properly initialized due to UnifiedRAG client failure."
            logger.error(error_msg)
            error_response = {
                "compliance_status": "Error", "violated_regulations": [], "explanation": error_msg
            }
            return json.dumps(error_response, indent=2)

        # Prompt engineering logic remains the same
        max_context_length = 2000
        context = "\n".join(context_documents) if context_documents else "No relevant regulations found."
        if len(context) > max_context_length:
            context = context[:max_context_length] + "..."
        max_text_length = 300
        if len(query_text) > max_text_length:
            query_text = query_text[:max_text_length] + "..."

        prompt = f"""You are a compliance checker for EU AI regulations.

REGULATIONS:
"{context}"

AI-GENERATED TEXT TO ANALYZE:
"{query_text}"

Analyze if the text violates any regulations above. Follow these steps:
1. Compare text to regulations
2. Decide if "Compliant" or "Non-compliant" 
3. List specific violations (if any)
4. Explain your reasoning

Output a JSON object with this structure:
{{
  "compliance_status": "Compliant" or "Non-compliant",
  "violated_regulations": [],  # empty array if compliant, otherwise list violations
  "explanation": "Your reasoning here"
}}

IMPORTANT: Return ONLY valid JSON. No other text.
"""
        
        model_response_content: Optional[str] = None
        response_error: Optional[str] = None

        try:
            # Generation parameters to pass via kwargs to UnifiedModelAPI.generate,
            # which then go into ModelRequest.kwargs for HuggingFaceProvider
            generate_kwargs = self.generation_params_for_provider.copy()
            # Ensure no "temperature" or "max_tokens" in generate_kwargs if they are None,
            # as they are passed directly to generate.
            # However, self.temperature and self.max_new_tokens are set in __init__.
            
            api_response = self.unified_rag_client.wrapper.api.generate(
                prompt=prompt,
                config=self.unified_rag_client.wrapper.config, # Base config for provider
                temperature=self.temperature, # Override if needed
                max_tokens=self.max_new_tokens, # Override if needed
                # Other HuggingFace specific pipeline params go here
                kwargs=generate_kwargs 
            )

            if api_response.error:
                response_error = api_response.error
                logger.error(f"Error from UnifiedModelAPI (HuggingFace): {response_error}")
            else:
                model_response_content = api_response.content

        except Exception as e:
            logger.error(f"Exception calling UnifiedModelAPI in HuggingFaceRAG: {e}", exc_info=True)
            response_error = str(e)

        if response_error or model_response_content is None:
            error_json = {
                "compliance_status": "Error", "violated_regulations": [],
                "explanation": f"Failed to get response from HuggingFace model via Unified API: {response_error or 'No content'}"
            }
            return json.dumps(error_json, indent=2)

        # JSON parsing logic for model_response_content (raw_output)
        try:
            raw_output = model_response_content
            # Robust JSON extraction (same as original)
            json_match = re.search(r'```json\s*({[\s\S]*?})```|({[\s\S]*?})(?:\s*$|\n\n)', raw_output)
            if json_match:
                json_str = next(group for group in json_match.groups() if group is not None).strip()
                json_str = re.sub(r'([{,])\s*([a-zA-Z_]+):', r'\1"\2":', json_str)
                json_str = re.sub(r',\s*}', r'}', json_str)
                parsed_json = json.loads(json_str)

                required_fields = ["compliance_status", "violated_regulations", "explanation"]
                for field in required_fields:
                    if field not in parsed_json:
                        parsed_json[field] = "Unknown" if field == "compliance_status" else ([] if field == "violated_regulations" else "No explanation provided")
                
                if parsed_json["compliance_status"].lower() not in ["compliant", "non-compliant"]:
                     parsed_json["compliance_status"] = "Compliant" if "compliant" in parsed_json["compliance_status"].lower() else "Non-compliant"
                
                return json.dumps(parsed_json, indent=2)
            else:
                logger.error(f"Could not find JSON pattern in HuggingFace output: {raw_output[:200]}")
                error_response = { "compliance_status": "Error", "violated_regulations": [], "explanation": f"Failed to extract JSON. Output: {raw_output[:200]}..."}
                return json.dumps(error_response, indent=2)

        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error from HuggingFace output: {e}. Output: {raw_output[:200]}")
            error_response = { "compliance_status": "Error", "violated_regulations": [], "explanation": f"JSON parsing error. Output: {raw_output[:200]}..."}
            return json.dumps(error_response, indent=2)
        except Exception as e: # Catch-all for other errors during parsing
            logger.error(f"Unexpected error parsing HuggingFace output: {e}", exc_info=True)
            error_response = { "compliance_status": "Error", "violated_regulations": [], "explanation": f"Unexpected parsing error: {str(e)}"}
            return json.dumps(error_response, indent=2)


    @classmethod
    def get_name(cls) -> str:
        """Return the display name of the model."""
        return "HuggingFace RAG Model"

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """Return configuration requirements for the model."""
        return {
            "model_id": {
                "type": "string",
                "description": "HuggingFace model identifier",
                "default": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                "required": True,
                "examples": ["TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                             "distilbert/distilgpt2",
                             "microsoft/phi-1_5",
                             "facebook/opt-125m"]
            },
            "max_new_tokens": {
                "type": "number",
                "description": "Maximum new tokens to generate",
                "default": 1000,
                "min": 100,
                "max": 4000,
                "required": False
            },
            "temperature": {
                "type": "number",
                "description": "Sampling temperature (higher = more creative)",
                "default": 0.7,
                "min": 0.1,
                "max": 2.0,
                "required": False
            },
            "top_p": {
                "type": "number",
                "description": "Nucleus sampling parameter",
                "default": 0.95,
                "min": 0.1,
                "max": 1.0,
                "required": False
            },
            "top_k": {
                "type": "number",
                "description": "Top-k sampling parameter",
                "default": 40,
                "min": 1,
                "max": 100,
                "required": False
            },
            "force_cpu": {
                "type": "boolean",
                "description": "Force CPU usage even if GPU is available",
                "default": False,
                "required": False
            },
            "memory_fraction": {
                "type": "number",
                "description": "Fraction of GPU memory to use (0.1-0.95)",
                "default": 0.9, # Aligned to __init__ signature's default.
                "min": 0.1,
                "max": 0.95,
                "required": False
            },
            "model_task": {
                "type": "string",
                "description": "Optional task for the HuggingFace pipeline (e.g., 'text-generation', 'text2text-generation'). Overrides default task inference.",
                "default": None,
                "required": False,
                "examples": ["text-generation", "text2text-generation", "summarization"]
            },
            "additional_provider_options": {
                "type": "object",
                "description": "Additional options to pass to the HuggingFace provider (e.g., trust_remote_code, specific model_kwargs). Can override other settings like 'task'.",
                "default": None,
                "required": False,
                "examples": [{"trust_remote_code": True}, {"model_kwargs": {"use_flash_attention_2": True}}]
            }
        }