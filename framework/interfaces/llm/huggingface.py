# framework/interfaces/llm/huggingface.py
import logging
import os
import tempfile
from typing import Any, Dict, List, Optional, Union, cast

import torch

try:
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        PreTrainedModel,
        PreTrainedTokenizer,
        StoppingCriteria,
        StoppingCriteriaList,
        pipeline,
    )

    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


    # Define placeholder classes/functions to avoid undefined name errors
    class AutoModelForCausalLM:
        pass


    class AutoModelForSeq2SeqLM:
        pass


    class AutoTokenizer:
        pass


    class PreTrainedModel:
        pass


    class PreTrainedTokenizer:
        pass


    class StoppingCriteria:
        pass


    class StoppingCriteriaList:
        pass


    def pipeline(*args, **kwargs):
        raise ImportError("transformers package is not installed")

from ...core.base import BaseLLMInterface

# Configure logging
logger = logging.getLogger(__name__)


class ModelNotFoundError(Exception):
    """Error when the requested model is not found."""
    pass


class HuggingFaceInitError(Exception):
    """Error initializing HuggingFace models."""
    pass


class HuggingFaceGenerationError(Exception):
    """Error during text generation."""
    pass


class CustomStoppingCriteria(StoppingCriteria):
    """Custom stopping criteria for text generation."""

    def __init__(self, stop_strings: List[str], tokenizer: PreTrainedTokenizer):
        """
        Initialize custom stopping criteria.

        Args:
            stop_strings: List of strings that should stop generation
            tokenizer: Tokenizer to convert strings to token IDs
        """
        super().__init__()
        self.stop_strings = stop_strings
        self.tokenizer = tokenizer

        # Pre-compute token sequences for each stop string
        self.stop_sequences = []
        for stop_str in stop_strings:
            # Handle empty or None stop strings
            if not stop_str:
                continue

            # Tokenize without adding special tokens
            tokens = self.tokenizer.encode(stop_str, add_special_tokens=False)
            if tokens:
                self.stop_sequences.append(tokens)

        # Keep track of partial matches
        self.partial_matches: Dict[int, List[int]] = {}

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        """
        Check if any stop sequence is present in the generated text.

        Args:
            input_ids: Current sequence of tokens
            scores: Scores for next tokens

        Returns:
            True if generation should stop, False otherwise
        """
        if not self.stop_sequences:
            return False

        # Convert to list for easier manipulation
        current_ids = input_ids[0].tolist()

        # Check each stop sequence
        for seq_idx, stop_seq in enumerate(self.stop_sequences):
            stop_len = len(stop_seq)

            # Check if the sequence ends with the complete stop sequence
            if stop_len <= len(current_ids) and current_ids[-stop_len:] == stop_seq:
                return True

            # Check for partial matches that could become complete
            for partial_len in range(1, min(stop_len, len(current_ids)) + 1):
                if current_ids[-partial_len:] == stop_seq[:partial_len]:
                    # Remember this partial match
                    if seq_idx not in self.partial_matches:
                        self.partial_matches[seq_idx] = []
                    self.partial_matches[seq_idx] = current_ids[-partial_len:]
                    break

        return False


class HuggingFaceLLM(BaseLLMInterface):
    """
    Interface for HuggingFace Transformers models.

    Examples:
        # Using GPT-2 (Causal LM)
        model = HuggingFaceLLM(model_name="gpt2", task="text-generation")

        # Using BART for Q&A
        model = HuggingFaceLLM(
            model_name="vblagoje/bart_lfqa",
            task="text2text-generation",
            prompt_template="Question: {input} Answer:"
        )

        # Using T5 for open-ended generation
        model = HuggingFaceLLM(
            model_name="google/flan-t5-base",
            task="text2text-generation",
            prompt_template="{input}"
        )
    """

    def __init__(
            self,
            model_name: str = "gpt2",
            task: str = "text-generation",
            prompt_template: Optional[str] = None,
            model_kwargs: Optional[Dict[str, Any]] = None,
            pipeline_kwargs: Optional[Dict[str, Any]] = None,
            device: Optional[str] = None,
            use_auth_token: Optional[str] = None,
            stop_strings: Optional[List[str]] = None,
            cache_dir: Optional[str] = None,
    ):
        """
        Initialize HuggingFace model interface.

        Args:
            model_name: Name of the model from HuggingFace Hub
            task: Task type ("text-generation" or "text2text-generation")
            prompt_template: Template for formatting input. Use {input} as placeholder
            model_kwargs: Additional arguments for model initialization
            pipeline_kwargs: Additional arguments for pipeline configuration
            device: Device to use ('cpu', 'cuda', 'mps'). None for auto-detection
            use_auth_token: HuggingFace auth token for private models
            stop_strings: List of strings that should stop generation
            cache_dir: Directory to store downloaded models
        """
        # Check if transformers is installed
        if not HAS_TRANSFORMERS:
            raise ImportError(
                "The 'transformers' package is required to use HuggingFaceLLM. "
                "Install it with 'pip install transformers'."
            )

        self.model_name = model_name
        self.task = task
        self.prompt_template = prompt_template
        self.model_kwargs = model_kwargs or {}
        self.stop_strings = stop_strings or []

        # Determine device if not specified
        self.device = device or self._get_default_device()
        logger.info(f"Using device: {self.device}")

        # Create a cache directory if not specified
        self.cache_dir = cache_dir or os.path.join(tempfile.gettempdir(), "huggingface_models")
        os.makedirs(self.cache_dir, exist_ok=True)

        # Set up auth token if provided
        if use_auth_token:
            self.model_kwargs["use_auth_token"] = use_auth_token

        # Set default generation parameters based on model architecture
        default_params = self._get_default_params(model_name)
        self.pipeline_kwargs = {**default_params, **(pipeline_kwargs or {})}

        try:
            # Initialize tokenizer with special handling for padding
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                padding_side="left",  # Left padding works better for generation
                trust_remote_code=True,
                **{k: v for k, v in self.model_kwargs.items() if k in ["use_auth_token"]}
            )

            # Ensure pad token exists
            if self.tokenizer.pad_token is None:
                if self.tokenizer.eos_token is not None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                else:
                    # Add a pad token if needed
                    self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})

            # Load the model
            self._load_model()

        except Exception as e:
            logger.error(f"Failed to initialize model {model_name}: {str(e)}")
            raise HuggingFaceInitError(
                f"Failed to initialize model {model_name}. "
                f"Error: {str(e)}. "
                f"Make sure the model name is correct and the model is compatible with the task."
            ) from e

    def _get_default_device(self) -> str:
        """
        Determine the best available device.

        Returns:
            Device name ('cuda', 'mps', or 'cpu')
        """
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load_model(self) -> None:
        """
        Load the appropriate model based on the task.

        Raises:
            HuggingFaceInitError: If model loading fails
        """
        try:
            # For text2text models (seq2seq)
            if self.task == "text2text-generation":
                # Load model directly instead of using pipeline for more customization
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    cache_dir=self.cache_dir,
                    torch_dtype=self._get_appropriate_dtype(),
                    device_map=self.device,
                    trust_remote_code=True,
                    **self.model_kwargs
                )

                # Make sure pad token id is set correctly in the model config
                if hasattr(model, "config") and hasattr(self.tokenizer, "pad_token_id"):
                    model.config.pad_token_id = self.tokenizer.pad_token_id

                self.model = model
                logger.info(f"Loaded Seq2Seq model {self.model_name}")

            # For casual language models (auto-regressive)
            else:
                # Load model directly
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    cache_dir=self.cache_dir,
                    torch_dtype=self._get_appropriate_dtype(),
                    device_map=self.device,
                    trust_remote_code=True,
                    **self.model_kwargs
                )

                # Make sure pad token id is set correctly in the model config
                if hasattr(model, "config") and hasattr(self.tokenizer, "pad_token_id"):
                    model.config.pad_token_id = self.tokenizer.pad_token_id

                self.model = model
                logger.info(f"Loaded Causal LM model {self.model_name}")

            # Set model to evaluation mode
            self.model.eval()

        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {str(e)}")
            raise HuggingFaceInitError(f"Failed to load model: {str(e)}")

    def _get_appropriate_dtype(self) -> torch.dtype:
        """
        Determine the most appropriate dtype based on the device.

        Returns:
            torch.dtype: The dtype to use for the model
        """
        if self.device == "cuda":
            # Use BF16 if available (newer GPUs support this)
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            else:
                return torch.float16
        elif self.device == "mps":
            # MPS (Apple Silicon) works well with float16
            return torch.float16
        else:
            # CPU generally works best with float32
            return torch.float32

    def _get_default_params(self, model_name: str) -> Dict[str, Any]:
        """
        Get default parameters based on model architecture.

        Args:
            model_name: HuggingFace model identifier

        Returns:
            Dictionary of default parameters
        """
        # Determine model type from name
        model_name_lower = model_name.lower()

        # Seq2Seq models (T5, BART, etc.)
        if any(name in model_name_lower for name in ["t5", "bart", "pegasus", "flan"]):
            # Using explicit Any to avoid type mismatch warnings
            params: Dict[str, Any] = {
                "max_new_tokens": 300,  # More modern parameter name
                "min_length": 20,
                "num_beams": 4,
                "temperature": 0.7,
                "no_repeat_ngram_size": 3,
                "early_stopping": True
            }
            return params
        # Newer large language models
        elif any(name in model_name_lower for name in ["llama", "falcon", "mistral", "phi", "gemma"]):
            params: Dict[str, Any] = {
                "max_new_tokens": 300,
                "temperature": 0.8,
                "top_p": 0.95,
                "top_k": 40,
                "do_sample": True,
                "repetition_penalty": 1.1
            }
            return params
        # Default parameters for GPT-like models
        else:
            params: Dict[str, Any] = {
                "max_new_tokens": 200,
                "temperature": 0.7,
                "top_p": 0.9,
                "do_sample": True,
                "repetition_penalty": 1.0
            }
            return params

    def _format_prompt(self, prompt: str) -> str:
        """
        Format the input prompt using the template if provided.

        Args:
            prompt: Raw input prompt

        Returns:
            Formatted prompt
        """
        if self.prompt_template:
            return self.prompt_template.format(input=prompt)
        return prompt

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """
        Define the configuration schema for the UI.

        Returns:
            Dictionary with configuration fields
        """
        # Using explicit Any typing to avoid type mismatch warnings
        schema: Dict[str, Any] = {
            "model_name": {
                "type": "string",
                "description": "HuggingFace model identifier",
                "default": "gpt2",
                "required": True,
                "examples": ["gpt2", "facebook/opt-350m", "google/flan-t5-base", "mistralai/Mistral-7B-v0.1"]
            },
            "task": {
                "type": "string",
                "description": "Task type for the model",
                "default": "text-generation",
                "required": False,
                "examples": ["text-generation", "text2text-generation"]
            },
            "max_new_tokens": {
                "type": "number",
                "description": "Maximum number of new tokens to generate",
                "default": 200,
                "required": False,
                "min": 10,
                "max": 4000
            },
            "temperature": {
                "type": "number",
                "description": "Temperature for sampling (higher = more random)",
                "default": 0.7,
                "required": False,
                "min": 0.1,
                "max": 2.0
            },
            "prompt_template": {
                "type": "string",
                "description": "Template for formatting input (use {input} as placeholder)",
                "required": False,
                "examples": ["Question: {input}\nAnswer:", "User: {input}\nAssistant:"]
            },
            "use_auth_token": {
                "type": "string",
                "description": "HuggingFace auth token for private models",
                "required": False,
                "sensitive": True
            }
        }
        return schema

    def generate_response(
            self,
            prompt: str,
            max_new_tokens: Optional[int] = None,
            temperature: Optional[float] = None,
            **kwargs
    ) -> str:
        """
        Generate response using the HuggingFace model.

        Args:
            prompt: Input text prompt
            max_new_tokens: Maximum number of new tokens to generate (overrides default)
            temperature: Temperature for sampling (overrides default)
            **kwargs: Additional generation parameters

        Returns:
            Generated text response

        Raises:
            HuggingFaceGenerationError: If text generation fails
        """
        formatted_prompt = self._format_prompt(prompt)

        # Override parameters if provided
        generation_config = self.pipeline_kwargs.copy()
        if max_new_tokens is not None:
            generation_config["max_new_tokens"] = max_new_tokens
        if temperature is not None:
            generation_config["temperature"] = temperature

        # Add any additional parameters
        for k, v in kwargs.items():
            if k not in ["prompt", "max_new_tokens", "temperature"]:
                generation_config[k] = v

        try:
            if self.task == "text2text-generation":
                # Handle text2text models (BART, T5, etc.)
                result = self._generate_seq2seq(formatted_prompt, generation_config)
            else:
                # Handle causal language models (GPT-2, OPT, LLaMA, etc.)
                result = self._generate_causal(formatted_prompt, generation_config)

            logger.debug(f"Generated text: {result}")
            return result

        except Exception as e:
            error_msg = f"Error generating response: {str(e)}"
            logger.error(error_msg)
            return f"Error generating response: {str(e)}"

    def _generate_seq2seq(self, prompt: str, config: Dict[str, Any]) -> str:
        """
        Generate text using a sequence-to-sequence model.

        Args:
            prompt: Formatted input prompt
            config: Generation configuration

        Returns:
            Generated text

        Raises:
            HuggingFaceGenerationError: If generation fails
        """
        try:
            # Tokenize the input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024  # Input length limit
            ).to(self.model.device)

            # Set up stopping criteria if needed
            stopping_criteria = None
            if self.stop_strings:
                stopping_criteria = StoppingCriteriaList([
                    CustomStoppingCriteria(self.stop_strings, self.tokenizer)
                ])

            # Extract generation parameters
            max_new_tokens = config.pop("max_new_tokens", 200)

            # Run generation
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    stopping_criteria=stopping_criteria,
                    **config
                )

            # Decode the output
            decoded_output = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )

            return decoded_output.strip()

        except Exception as e:
            logger.error(f"Error in sequence-to-sequence generation: {str(e)}")
            raise HuggingFaceGenerationError(f"Seq2Seq generation error: {str(e)}")

    def _generate_causal(self, prompt: str, config: Dict[str, Any]) -> str:
        """
        Generate text using a causal language model.

        Args:
            prompt: Formatted input prompt
            config: Generation configuration

        Returns:
            Generated text (without the original prompt)

        Raises:
            HuggingFaceGenerationError: If generation fails
        """
        try:
            # Tokenize the input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024  # Input length limit
            ).to(self.model.device)

            input_length = inputs.input_ids.size(1)
            logger.debug(f"Input length: {input_length} tokens")

            # Set up stopping criteria if needed
            stopping_criteria = None
            if self.stop_strings:
                stopping_criteria = StoppingCriteriaList([
                    CustomStoppingCriteria(self.stop_strings, self.tokenizer)
                ])

            # Extract generation parameters
            max_new_tokens = config.pop("max_new_tokens", 200)

            # Run generation
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    stopping_criteria=stopping_criteria,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **config
                )

            # Only decode the new tokens (skip the prompt)
            # This ensures we don't repeat the prompt in the output
            new_tokens = outputs[0][input_length:]
            decoded_output = self.tokenizer.decode(
                new_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )

            return decoded_output.strip()

        except Exception as e:
            logger.error(f"Error in causal language model generation: {str(e)}")
            raise HuggingFaceGenerationError(f"Causal LM generation error: {str(e)}")

    @classmethod
    def get_name(cls) -> str:
        """
        Return the display name of the interface.

        Returns:
            Interface display name
        """
        return "HuggingFace Model"
