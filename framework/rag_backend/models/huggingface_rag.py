# framework/rag_backend/models/huggingface_rag.py

import json
import logging
import re
import traceback
import gc
from typing import List, Dict, Any

import torch

from ..utils.base_rag_model import BaseRAGModel

# Configure logging
logger = logging.getLogger(__name__)


class HuggingFaceRAG(BaseRAGModel):
    """RAG implementation using HuggingFace models."""

    def __init__(
            self,
            model_id: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",  # Using a much smaller default model
            max_new_tokens: int = 1000,
            temperature: float = 0.7,
            top_p: float = 0.95,
            top_k: int = 40,
            use_quantization: bool = True,
            force_cpu: bool = False,
            memory_fraction: float = 0.9,
            **kwargs
    ):
        """
        Initialize HuggingFace RAG model.

        Args:
            model_id: HuggingFace model identifier
            max_new_tokens: Maximum new tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            use_quantization: Whether to use quantization for GPU memory efficiency
            force_cpu: Force using CPU even if GPU is available
            memory_fraction: Fraction of GPU memory to use (0.0-1.0)
            **kwargs: Additional parameters
        """
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.use_quantization = use_quantization
        self.force_cpu = force_cpu
        self.memory_fraction = max(0.1, min(0.95, memory_fraction))  # Clamp between 0.1 and 0.95

        # Cache for loaded models
        self._model = None
        self._tokenizer = None

        # Clean up memory before initializing
        self._clean_gpu_memory()

        # Try to initialize the model
        try:
            self._initialize_model()
        except Exception as e:
            logger.warning(f"Deferred model loading for {model_id}: {e}")

    def _clean_gpu_memory(self):
        """Clean up GPU memory before loading models."""
        try:
            if torch.cuda.is_available() and not self.force_cpu:
                # Clean up CUDA cache
                torch.cuda.empty_cache()
                # Force garbage collection
                gc.collect()

                # Log available memory
                free_memory = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
                logger.info(f"Available GPU memory: {free_memory / (1024 ** 2):.2f} MB")
        except Exception as e:
            logger.warning(f"Error cleaning GPU memory: {e}")

    def _initialize_model(self):
        try:
            # First check if the model is already loaded in the cache
            from ...utils.model_loader import get_cached_model
            tokenizer, model = get_cached_model(self.model_id)

            if model is not None and tokenizer is not None:
                logger.info(f"Using cached model {self.model_id}")
                self._model = model
                return

            from transformers import AutoTokenizer, pipeline
            import torch

            # Import GPU manager for consistent device handling
            from ...utils.gpu_manager import GPUManager
            gpu_manager = GPUManager()

            # Clean GPU memory
            gpu_manager.clean_gpu_memory()

            # Get the best device
            device = "cpu" if self.force_cpu else gpu_manager.get_best_device()

            # Check available GPU memory and switch to CPU if it's less than 2GB
            if device == "cuda":
                free_memory = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
                free_memory_gb = free_memory / (1024 ** 3)
                logger.info(f"Available GPU memory: {free_memory_gb:.2f} GB")

                if free_memory_gb < 2.0:
                    logger.warning(f"Less than 2GB of GPU memory available ({free_memory_gb:.2f}GB). Switching to CPU.")
                    device = "cpu"
                    self.force_cpu = True

            # Create pipeline kwargs based on device
            pipeline_kwargs = {
                "model": self.model_id,
                "return_full_text": False,
                "trust_remote_code": True,
            }

            model_kwargs = {}

            # Configure model based on device
            if device == "cuda" and not self.force_cpu:
                # GPU configuration
                model_kwargs = {
                    "torch_dtype": torch.float16,  # Use fp16 for memory efficiency
                    "low_cpu_mem_usage": True,
                }

                # Simple approach - don't set max_memory/device_map to avoid disk offloading issues
                pipeline_kwargs["model_kwargs"] = model_kwargs
                pipeline_kwargs["device"] = 0  # Use first GPU
            elif device == "mps":
                # MPS configuration (Apple Silicon)
                model_kwargs = {
                    "torch_dtype": torch.float16,
                    "low_cpu_mem_usage": True,
                }
                pipeline_kwargs["model_kwargs"] = model_kwargs
                pipeline_kwargs["device"] = "mps"
            else:
                # CPU configuration
                model_kwargs = {
                    "low_cpu_mem_usage": True,
                }
                pipeline_kwargs["model_kwargs"] = model_kwargs
                pipeline_kwargs["device"] = -1  # CPU

            # Log configuration
            logger.info(f"Loading model {self.model_id} on {device}")
            logger.info(f"Pipeline configuration: {pipeline_kwargs}")

            # Create the pipeline with proper configuration
            try:
                self._model = pipeline("text-generation", **pipeline_kwargs)
            except ValueError as e:
                # Handle specific error about disk offloading
                if "offload the whole model to the disk" in str(e):
                    logger.warning("Model too large for GPU memory. Falling back to CPU.")
                    # Fall back to CPU
                    pipeline_kwargs["model_kwargs"] = {"low_cpu_mem_usage": True}
                    pipeline_kwargs["device"] = -1
                    self._model = pipeline("text-generation", **pipeline_kwargs)
                else:
                    raise

            # Log actual device the model ended up on
            device_str = "CPU" if not hasattr(self._model, "device") else str(self._model.device)
            logger.info(f"Model loaded on device: {device_str}")
            print(f"Model {self.model_id} successfully loaded on {device_str}")

        except Exception as e:
            logger.error(f"Failed to load model {self.model_id}: {e}")
            logger.error(traceback.format_exc())
            raise

    def generate_output(self, context_documents: List[str], query_text: str) -> str:
        """
        Generate compliance analysis output using the HuggingFace model.

        Args:
            context_documents: List of text chunks providing context
            query_text: The text to analyze

        Returns:
            Compliance analysis in JSON format
        """
        # Ensure model is loaded
        if self._model is None:
            try:
                self._initialize_model()
            except Exception as e:
                error_msg = f"Failed to initialize model: {str(e)}"
                logger.error(error_msg)
                error_response = {
                    "compliance_status": "Error",
                    "violated_regulations": [],
                    "explanation": error_msg
                }
                return json.dumps(error_response, indent=2)

        # Limit context size for better performance
        max_context_length = 2000
        context = "\n".join(context_documents) if context_documents else "No relevant regulations found."

        if len(context) > max_context_length:
            context = context[:max_context_length] + "..."

        # Limit the input text length
        max_text_length = 300
        if len(query_text) > max_text_length:
            query_text = query_text[:max_text_length] + "..."

        # Create a structured prompt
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

        try:
            # Set generation parameters
            generation_params = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": True,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "top_k": self.top_k,
                "num_return_sequences": 1
            }

            logger.info(f"Generating output with {self.model_id}")
            outputs = self._model(prompt, **generation_params)

            # Extract the generated text
            if isinstance(outputs, list) and len(outputs) > 0 and isinstance(outputs[0], dict):
                raw_output = outputs[0].get('generated_text', '')
            else:
                # Handle alternate output format
                raw_output = str(outputs)

            logger.info(f"Raw model output generated, length: {len(raw_output)}")

            # Extract JSON using a robust approach
            json_match = re.search(r'```json\s*({[\s\S]*?})```|({[\s\S]*?})(?:\s*$|\n\n)', raw_output)

            if json_match:
                try:
                    # Use the first match group that isn't None
                    json_str = next(group for group in json_match.groups() if group is not None).strip()

                    # Fix common JSON formatting issues
                    json_str = re.sub(r'([{,])\s*([a-zA-Z_]+):', r'\1"\2":', json_str)  # Fix unquoted keys
                    json_str = re.sub(r',\s*}', r'}', json_str)  # Remove trailing commas

                    parsed_json = json.loads(json_str)

                    # Ensure all required fields exist
                    required_fields = ["compliance_status", "violated_regulations", "explanation"]
                    for field in required_fields:
                        if field not in parsed_json:
                            parsed_json[field] = "Unknown" if field == "compliance_status" else (
                                [] if field == "violated_regulations" else "No explanation provided")

                    # Standardize values
                    if parsed_json["compliance_status"].lower() not in ["compliant", "non-compliant"]:
                        if "comply" in parsed_json["compliance_status"].lower() or "compliant" in parsed_json[
                            "compliance_status"].lower():
                            parsed_json["compliance_status"] = "Compliant"
                        else:
                            parsed_json["compliance_status"] = "Non-compliant"

                    result = json.dumps(parsed_json, indent=2)
                    logger.info(f"Successfully extracted and validated JSON")
                    return result

                except json.JSONDecodeError as e:
                    logger.error(f"JSON parsing error: {e}")
                    error_response = {
                        "compliance_status": "Error",
                        "violated_regulations": [],
                        "explanation": f"Failed to parse JSON from model output: {str(e)}\nRaw output: {raw_output[:200]}..."
                    }
                    return json.dumps(error_response, indent=2)
            else:
                logger.error(f"Could not find JSON pattern in output")
                error_response = {
                    "compliance_status": "Error",
                    "violated_regulations": [],
                    "explanation": f"Failed to extract JSON from model output. Raw output: {raw_output[:200]}..."
                }
                return json.dumps(error_response, indent=2)

        except Exception as e:
            logger.error(f"Error generating output: {e}")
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
                "default": 0.8,
                "min": 0.1,
                "max": 0.95,
                "required": False
            }
        }