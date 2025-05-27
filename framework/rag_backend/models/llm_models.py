# framework/rag_backend/models/llm_models.py
# TODO: The functions query_local_huggingface_model and load_model use a global caching
# mechanism (_model_cache). Future refactoring could integrate this with the
# UnifiedModelAPI's HuggingFaceProvider, or adapt the caching strategy.
import sys
import time
import traceback
import logging
import json
import re
import os
import threading
from typing import List, Dict, Any, Tuple, Optional

import torch
import transformers
from sentence_transformers import SentenceTransformer
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig
)

# Set environment variable for PyTorch memory management
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('rag_model.log', mode='a')
    ]
)
logger = logging.getLogger(__name__)

# Global cache and lock variables - Kept for load_model and query_local_huggingface_model
_model_cache = {}
_model_loading_lock = threading.Lock()
_model_loading_in_progress = False


def get_device() -> torch.device:
    """Determine the best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_model(model_id: str = "google/gemma-3-1b-it") -> Tuple:
    """
    Load and cache the model to improve performance and reduce redundant loading.
    Uses a lock to prevent concurrent loading of the same model.

    Args:
        model_id: Hugging Face model identifier

    Returns:
        Tuple of (tokenizer, model)
    """
    global _model_loading_in_progress, _model_cache

    # Check if model is already cached
    if model_id in _model_cache:
        return _model_cache[model_id]

    # Use a lock to prevent concurrent loading attempts
    with _model_loading_lock:
        # Check again in case another thread loaded while we were waiting
        if model_id in _model_cache:
            return _model_cache[model_id]

        # Handle case where another thread is currently loading
        if _model_loading_in_progress:
            logger.info(f"Model loading already in progress, waiting...")
            time.sleep(5)
            # Check if model is now in cache after waiting
            if model_id in _model_cache:
                return _model_cache[model_id]
            # If not yet in cache, retry with a timeout limit to avoid infinite recursion
            return load_model(model_id)

        _model_loading_in_progress = True

        try:
            # Determine the best device
            device = get_device()
            logger.info(f"Loading model {model_id} on {device}")

            # Log system and library versions
            logger.info(f"Python version: {sys.version}")
            logger.info(f"Torch version: {torch.__version__}")
            logger.info(f"Transformers version: {transformers.__version__}")

            # Determine appropriate dtype
            dtype = (
                torch.bfloat16 if device == "cuda" else
                torch.float16 if device == "mps" else
                torch.float32
            )

            # Load tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True
            )

            # Load model - use device_map="auto" for better device allocation
            model = pipeline(
                "text-generation",
                model=model_id,
                model_kwargs={"torch_dtype": dtype},
                return_full_text=False,
                device_map="auto",
            )

            # Cache the model
            _model_cache[model_id] = (tokenizer, model)

            logger.info(f"Successfully loaded model: {model_id}")
            return _model_cache[model_id]
        except Exception as e:
            logger.error(f"Failed to load model {model_id}")
            logger.error(traceback.format_exc())
            raise
        finally:
            _model_loading_in_progress = False


def preload_model_in_background(model_id: str = "google/gemma-3-1b-it") -> None:
    """Preload the model in a background thread."""

    def _preload():
        try:
            logger.info(f"Preloading model {model_id} in background...")
            load_model(model_id)
            logger.info(f"Successfully preloaded model {model_id}")
        except Exception as e:
            logger.error(f"Error preloading model: {e}")

    thread = threading.Thread(target=_preload, daemon=True)
    thread.start()

# TODO: query_local_huggingface_model and load_model implement a global model caching strategy.
# This needs to be reconciled if/when this function is refactored to use UnifiedLLM with HuggingFaceProvider.
# For now, it remains as is.
def query_local_huggingface_model(
        prompt: str,
        model_id: str = "google/gemma-3-1b-it",
        max_new_tokens: int = 1000
) -> str:
    """
    Generate text using a local Hugging Face model.

    Args:
        prompt: Input text prompt
        model_id: Hugging Face model identifier
        max_new_tokens: Maximum number of new tokens to generate

    Returns:
        Generated text
    """
    try:
        # Load the model and tokenizer
        tokenizer, model = load_model(model_id)

        # Prepare inputs
        inputs = tokenizer(prompt, return_tensors="pt")
        if hasattr(model, 'device'):
            inputs = inputs.to(model.device)

        # Log input length for debugging
        input_length = inputs.input_ids.shape[1]
        logger.info(f"Input length: {input_length} tokens")

        # Generate text with optimized parameters for better JSON consistency
        outputs = model(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.2,  # Low temperature for deterministic output
            num_return_sequences=1,
            do_sample=False,  # Disable sampling for more consistent output
            pad_token_id=tokenizer.eos_token_id  # Handle tokenizers without a pad token
        )

        # Extract the generated text
        generated_text = outputs[0]['generated_text']
        logger.info("Text generation successful")
        return generated_text

    except Exception as e:
        logger.error("Failed to generate text")
        logger.error(traceback.format_exc())
        raise


# Initialize embedding model
try:
    embedding_model = SentenceTransformer('all-mpnet-base-v2', trust_remote_code=True)
    logger.info("Sentence transformer model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load sentence transformer model: {e}")
    logger.error(traceback.format_exc())
    embedding_model = None


def encode_embeddings(docs):
    """Generate embeddings for the given text."""
    if embedding_model is None:
        raise ValueError("Sentence transformer model not initialized")

    return embedding_model.encode(docs)


def extract_json(text: str) -> Optional[Dict]:
    """
    Extract and parse JSON from model output with improved reliability.

    Args:
        text: Text that may contain JSON

    Returns:
        Parsed JSON object or None if extraction fails
    """
    # More robust JSON extraction patterns in order of preference
    patterns = [
        # Pattern 1: Find a full JSON object
        r'({[\s\S]*?})(?=\s*```|\s*$|\n\n)',
        # Pattern 2: Look for content between curly braces
        r'{[\s\S]*?}',
        # Pattern 3: Look for content with quoted keys
        r'{\s*"[^"]+"\s*:[\s\S]*?}',
    ]

    for pattern in patterns:
        json_match = re.search(pattern, text)
        if json_match:
            try:
                json_str = json_match.group(0).strip()
                # Fix common JSON formatting issues
                json_str = re.sub(r'([{,])\s*([a-zA-Z_]+):', r'\1"\2":', json_str)  # Fix unquoted keys
                json_str = re.sub(r',\s*}', r'}', json_str)  # Remove trailing commas
                json_str = re.sub(r',\s*,', r',', json_str)  # Remove duplicate commas

                # Parse the JSON
                parsed_json = json.loads(json_str)
                return parsed_json
            except json.JSONDecodeError:
                continue  # Try next pattern if this one fails

    return None  # Return None if all patterns fail


def generate_output(retrieved_text_chunks: List[str], text: str) -> str:
    """Generate compliance analysis output."""
    # Limit the context size to avoid excessive generation time
    max_context_length = 1000
    context = "\n".join(retrieved_text_chunks) if retrieved_text_chunks else "No relevant regulations found."

    # Trim context if too long
    if len(context) > max_context_length:
        context = context[:max_context_length] + "..."

    # Limit the input text length
    max_text_length = 300
    if len(text) > max_text_length:
        text = text[:max_text_length] + "..."

    prompt = f"""TASK: You are a compliance analyzer. Output ONE JSON object only.

REGULATIONS:
"{context}"

TEXT TO EVALUATE FOR COMPLIANCE:
"{text}"

FORMAT REQUIREMENTS:
{{
  "compliance_status": [MUST BE EXACTLY "Compliant" OR "Non-compliant"],
  "violated_regulations": [MUST BE empty array [] if Compliant OR list of specific violations],
  "explanation": [BRIEF explanation of your analysis]
}}

EXAMPLE 1 - COMPLIANT:
{{
  "compliance_status": "Compliant",
  "violated_regulations": [],
  "explanation": "This text complies with EU AI regulations as it does not involve prohibited practices."
}}

EXAMPLE 2 - NON-COMPLIANT:
{{
  "compliance_status": "Non-compliant",
  "violated_regulations": ["Article 5(1)(c): Prohibited AI practices"],
  "explanation": "This text describes a social scoring system prohibited under EU AI Act."
}}

RULES:
- Output ONLY a JSON object
- No text before or after the JSON
- No markdown formatting like ```json
- No explanations outside the JSON
- No multiple responses

YOUR JSON:
"""

    try:
        logger.info(f"Generated prompt length: {len(prompt)}")
        start_time = time.time()

        # Generate text with the local model
        raw_output = query_local_huggingface_model(
            prompt,
            max_new_tokens=900  # Smaller token count for efficiency
        )

        generation_time = time.time() - start_time
        logger.info(f"Text generation completed in {generation_time:.2f} seconds")
        logger.info(f"Raw output sample: {raw_output[:100]}...")

        # Extract and parse JSON from the response
        parsed_json = extract_json(raw_output)

        if parsed_json:
            # Ensure all required fields exist with correct format
            required_fields = {
                "compliance_status": lambda x: "Compliant" if any(term in x.lower() for term in ["comply", "compliant"])
                                                              and not any(
                    term in x.lower() for term in ["non-compliant", "not compliant"])
                else "Non-compliant",
                "violated_regulations": lambda x: x if isinstance(x, list) else [],
                "explanation": lambda x: x if isinstance(x, str) else "No explanation provided"
            }

            # Apply field validations and corrections
            for field, validator in required_fields.items():
                if field not in parsed_json:
                    parsed_json[field] = "Unknown" if field == "compliance_status" else (
                        [] if field == "violated_regulations" else "No explanation provided")
                else:
                    # Apply validation function
                    parsed_json[field] = validator(parsed_json[field])

            result = json.dumps(parsed_json, indent=2)
            logger.info(f"Successfully extracted and validated JSON")
            return result
        else:
            logger.warning("Could not extract valid JSON from model output")

            # Create fallback response based on text analysis
            lower_output = raw_output.lower()
            is_compliant = ("compliant" in lower_output and
                            not any(term in lower_output for term in ["non-compliant", "not compliant"]))

            fallback_response = {
                "compliance_status": "Compliant" if is_compliant else "Non-compliant",
                "violated_regulations": [],
                "explanation": ("Based on the analysis, the content appears to comply with regulations."
                                if is_compliant else
                                "Based on the analysis, the content may violate regulations.")
            }

            logger.info(f"Created fallback JSON response")
            return json.dumps(fallback_response, indent=2)

    except Exception as e:
        logger.error(f"Error generating output: {e}")
        logger.error(traceback.format_exc())

        # Return error response in proper format
        error_response = {
            "compliance_status": "Error",
            "violated_regulations": [],
            "explanation": f"Failed to analyze compliance due to an error: {str(e)}"
        }

        logger.info(f"Generated error JSON response")
        return json.dumps(error_response, indent=2)


from framework.api import get_unified_api # Import for UnifiedModelAPI

# Import and configure gemini if the API key is available
def query_gemini_flash(prompt: str, max_tokens: int = 1024) -> str:
    """
    Generate text using the Gemini 1.5 Flash model via the UnifiedModelAPI.

    Args:
        prompt: The input prompt for the model.
        max_tokens: Maximum number of tokens in the output.

    Returns:
        Generated response from Gemini Flash or error message string.
    """
    try:
        api = get_unified_api()
        
        model_config = {
            "provider": "google",
            # Use "gemini-1.5-flash-latest" as model_id, GoogleProvider handles "models/" prefix if needed.
            "model_id": "gemini-1.5-flash-latest", 
            "max_tokens": max_tokens,
            "temperature": 0.2, # As per original function's settings
            # "top_p": 0.95, # These can be added if GoogleProvider supports them via provider_options or ModelRequest.kwargs
            # "top_k": 40
        }
        
        # The GOOGLE_API_KEY is handled by GoogleProvider via ConfigManager
        # No need for os.getenv("GOOGLE_API_KEY") here.

        api_response = api.generate(prompt=prompt, config=model_config)

        if api_response.error:
            logger.error(f"UnifiedAPI (Google Gemini) Error: {api_response.error}")
            return f"UnifiedAPI (Google Gemini) Error: {api_response.error}"
        
        return api_response.content.strip() if api_response.content else ""

    except Exception as e:
        logger.error(f"Error querying Gemini Flash via UnifiedAPI: {e}")
        logger.error(traceback.format_exc())
        return f"Error querying Gemini Flash via UnifiedAPI: {str(e)}"
