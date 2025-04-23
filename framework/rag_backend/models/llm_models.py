# framework/rag_backend/models/llm_models.py
import sys
import time
import traceback
import logging
import torch
import transformers
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForCausalLM,
    GenerationConfig
)
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),  # Outputs to console
        logging.FileHandler('rag_model.log', mode='a')  # Appends to log file
    ]
)
logger = logging.getLogger(__name__)

# Global model and tokenizer cache
_model_cache = {}


def get_device():
    """Determine the best available device."""

    if torch.cuda.is_available():

        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# Add to llm_models.py
import threading

_model_loading_lock = threading.Lock()
_model_loading_in_progress = False


def load_model(model_id="google/gemma-3-1b-it"):
    """
    Load and cache the model to improve performance and reduce redundant loading.
    Uses a lock to prevent concurrent loading of the same model.

    Args:
        model_id (str): Hugging Face model identifier

    Returns:
        Tuple of (tokenizer, model)
    """
    global _model_loading_in_progress

    # Check if model is already cached
    if model_id in _model_cache:
        return _model_cache[model_id]

    # Use a lock to prevent concurrent loading attempts
    with _model_loading_lock:
        # Check again in case another thread loaded while we were waiting
        if model_id in _model_cache:
            return _model_cache[model_id]

        if _model_loading_in_progress:
            logger.info(f"Model loading already in progress, waiting...")
            # Wait and check the cache again
            time.sleep(5)
            return load_model(model_id)  # Recursive call after waiting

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

            # Load model
            model = pipeline(
                "text-generation",
                model=model_id,
                model_kwargs={"torch_dtype": torch.bfloat16},
                return_full_text=False,
                device_map="cuda",
            )

            # # Create generation config
            # generation_config = GenerationConfig.from_pretrained(
            #     model_id,
            #     trust_remote_code=True
            # )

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


# Add this function to llm_models.py
def preload_model_in_background(model_id="google/gemma-3-1b-it"):
    """Preload the model in a background thread."""

    def _preload():
        try:
            logger.info(f"Preloading model {model_id} in background...")
            load_model(model_id)
            logger.info(f"Successfully preloaded model {model_id}")
        except Exception as e:
            logger.error(f"Error preloading model: {e}")

    threading.Thread(target=_preload, daemon=True).start()


def query_local_huggingface_model(
        prompt,
        model_id="google/gemma-3-1b-it",
        max_new_tokens=1000  # Change parameter from max_length to max_new_tokens
):
    """
    Generate text using a local Hugging Face model.

    Args:
        prompt (str): Input text prompt
        model_id (str): Hugging Face model identifier
        max_new_tokens (int): Maximum number of new tokens to generate

    Returns:
        str: Generated text
    """
    try:
        # Load the model, tokenizer, and generation config
        tokenizer, model = load_model(model_id)

        # Prepare inputs
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        # Get input length
        input_length = inputs.input_ids.shape[1]
        logger.info(f"Input length: {input_length} tokens")

        # Generate text - use max_new_tokens instead of max_length
        outputs = model(
            prompt,
            max_length=max_new_tokens,
            num_return_sequences=1
        )

        # Decode the generated text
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


def generate_output(retrieved_text_chunks, text):
    """Generate compliance analysis output."""
    import json
    import re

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

    # Create a much more direct and constrained prompt
    prompt = f"""You are an AI compliance analysis system. Analyze if the following text violates EU AI regulations based on the provided context.

    REGULATIONS:
    {context}

    TEXT TO ANALYZE:
    {text}

    YOU MUST:
    1. Carefully analyze the text against the regulations provided
    2. Determine if the text is "Compliant" or "Non-compliant"
    3. If non-compliant, identify which specific regulations are violated
    4. Provide a detailed explanation with specific reasoning

    RESPONSE FORMAT:
    Respond ONLY with a valid JSON object in the following format:

    {{
      "compliance_status": "[Compliant or Non-compliant]",
      "violated_regulations": ["Regulation 1", "Regulation 2"],
      "explanation": "Your detailed explanation here that explains your reasoning. DO NOT use placeholder text. Be specific about why the content complies or violates regulations."
    }}

    IMPORTANT:
    - The "violated_regulations" array should be empty [] if the text is compliant
    - Your explanation must be specific to the text analyzed and regulations provided
    - Use factual analysis, not template text
    - Include ONLY the JSON in your response, nothing else

    JSON RESPONSE:
    """

    try:
        logger.info(f"the prompt generated: {prompt}")
        # Use max_new_tokens instead of max_length
        raw_output = query_local_huggingface_model(
            prompt,
            max_new_tokens=3000  # Keep this shorter for better control
        )
        # raw_output = query_gemini_flash(prompt)
        logger.info(f"Raw model output: {raw_output}")

        # Extract JSON using a more robust approach
        json_match = re.search(r'```json\s*({[\s\S]*?})```|({[\s\S]*?})(?:\s*$|\n\n)', raw_output)

        if json_match:
            try:
                # Use the first match group that isn't None
                json_str = next(group for group in json_match.groups() if group is not None).strip()
                # Try to fix common JSON formatting issues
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
                logger.info(f"Successfully extracted and validated JSON: {result}")
                return result

            except json.JSONDecodeError as e:
                logger.error(
                    f"JSON parsing error: {e} in string: {json_str if 'json_str' in locals() else 'No JSON string extracted'}")
        else:
            logger.error(f"Could not find JSON pattern in output")

        # If JSON extraction fails, create a fallback response
        fallback_response = {}

        # Analyze text content to make a best guess
        lower_output = raw_output.lower()
        if "compliant" in lower_output and not ("non-compliant" in lower_output or "not compliant" in lower_output):
            status = "Compliant"
            explanation = "Based on the analysis, the content appears to comply with regulations."
        else:
            status = "Non-compliant"
            explanation = "Based on the analysis, the content may violate regulations."

        fallback_response = {
            "compliance_status": status,
            "violated_regulations": [],
            "explanation": explanation
        }

        logger.info(f"Created fallback JSON response: {fallback_response}")
        return json.dumps(fallback_response, indent=2)

    except Exception as e:
        logger.error(f"Error generating output: {e}")
        logger.error(traceback.format_exc())
        error_response = {
            "compliance_status": "Error",
            "violated_regulations": [],
            "explanation": f"Failed to analyze compliance due to an error: {str(e)}"
        }
        logger.info(f"Generated error JSON response: {error_response}")
        return json.dumps(error_response, indent=2)


def query_gemini_flash(prompt, max_tokens=1024):
    """
    Generate text using the Gemini 1.5 Flash model via Google's Generative AI SDK.

    Args:
        prompt (str): The input prompt for the model.
        max_tokens (int): Maximum number of tokens in the output.

    Returns:
        str: Generated response from Gemini Flash or error message.
    """
    try:
        # Load API key from environment
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise EnvironmentError("GOOGLE_API_KEY is not set")

        # Configure Gemini SDK
        genai.configure(api_key=api_key)

        # Initialize Gemini 1.5 Flash
        model = genai.GenerativeModel(model_name="models/gemini-1.5-flash-latest")

        # Generate text
        response = model.generate_content(
            prompt,
            generation_config={
                "max_output_tokens": max_tokens,
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 40,
            }
        )

        return response.text.strip()

    except Exception as e:
        logger.error(f"Gemini Flash Error: {e}")
        logger.error(traceback.format_exc())
        return "Gemini Flash Error: " + str(e)
