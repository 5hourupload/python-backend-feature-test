import os
import logging
import time
import asyncio
from typing import Dict, Any, Generator, AsyncGenerator, Optional

# Attempt to import transformers and torch, critical for this provider
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
    import torch
except ImportError:
    # These are critical, so if not found, the provider can't function.
    # The _setup method will perform a more definitive check.
    pipeline = None
    AutoTokenizer = None
    AutoModelForCausalLM = None
    AutoModelForSeq2SeqLM = None
    torch = None

from ..base import (
    BaseModelProvider,
    ModelConfig,
    ModelRequest,
    ModelResponse,
    ModelAPIError,
    ModelAPIConnectionError # May not be directly applicable but good for consistency
)

logger = logging.getLogger(__name__)

# Default task mapping based on model type or common use cases
# This can be expanded or made configurable via provider_options
DEFAULT_TASK_MAPPING = {
    "text-generation": "text-generation",
    "summarization": "summarization",
    "translation": "translation_xx_to_yy", # Placeholder, specific language pairs needed
    # Models like FLAN-T5 are often just 'text2text-generation'
}

class HuggingFaceProvider(BaseModelProvider):
    """
    Provider for local Hugging Face transformer models using the `pipeline` API.
    """

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.pipeline = None
        self.tokenizer = None # Store tokenizer for token counting if possible
        self.task = None

    def _setup(self) -> None:
        """Load the model pipeline using transformers."""
        if not pipeline or not torch:
            raise ModelAPIError("HuggingFaceProvider: 'transformers' and 'torch' libraries are required. Please install them.")

        model_id = self.config.model_id
        if not model_id:
            raise ModelAPIError("HuggingFaceProvider: 'model_id' must be specified in ModelConfig.")

        # API Key / Token for gated models
        # Transformers library automatically uses HF_TOKEN or token from huggingface-cli login
        # We can explicitly pass it if provided in config.api_key
        token = self.config.api_key or os.environ.get("HF_TOKEN")

        # Device selection (GPU/CPU)
        device_option = self.config.provider_options.get("device", "auto")
        if device_option == "auto":
            device = 0 if torch.cuda.is_available() else -1 # device 0 for GPU, -1 for CPU
        elif device_option == "gpu":
            device = 0 if torch.cuda.is_available() else -1 
            if device == -1: logger.warning("HuggingFaceProvider: GPU requested but not available, falling back to CPU.")
        elif device_option == "cpu":
            device = -1
        else: # Assuming device is an integer (e.g. specific GPU index)
            try:
                device = int(device_option)
            except ValueError:
                logger.warning(f"Invalid device option '{device_option}'. Defaulting to auto.")
                device = 0 if torch.cuda.is_available() else -1
        
        if device != -1 and not torch.cuda.is_available():
             logger.warning(f"HuggingFaceProvider: CUDA device {device} requested but CUDA not available. Using CPU.")
             device = -1


        # Quantization (example using bitsandbytes, requires library)
        quantization_config = self.config.provider_options.get("quantization_config")
        # Example: {"load_in_8bit": True} or {"load_in_4bit": True}
        # This would typically be passed as `quantization_config=bnb_config` to AutoModelForXXX.from_pretrained
        # For pipeline, it's often handled if model is loaded with quantization first.
        # Simpler for now: pass relevant args to pipeline if supported, or assume model loaded with it.
        
        model_kwargs = self.config.provider_options.get("model_kwargs", {})
        if quantization_config and isinstance(quantization_config, dict):
            model_kwargs.update(quantization_config) # Might include load_in_8bit etc.

        # Determine the task for the pipeline
        # This can be complex. Some models are for specific tasks.
        # User can specify "task" in provider_options.
        self.task = self.config.provider_options.get("task")
        
        # If no task specified, try to infer or use a default like "text-generation"
        # This is a simplification; robust task inference is hard.
        if not self.task:
            # Attempt a very basic inference based on model name, or default
            if "t5" in model_id.lower() or "bart" in model_id.lower() or "pegasus" in model_id.lower():
                self.task = "text2text-generation" # Or summarization, translation based on full model card
            else: # Default to text-generation for most causal LMs
                self.task = "text-generation" 
            logger.info(f"HuggingFaceProvider: Task not specified, inferred as '{self.task}' for model {model_id}.")

        try:
            logger.info(f"HuggingFaceProvider: Loading model '{model_id}' for task '{self.task}' with token '{'present' if token else 'not present'}' and device {device}.")
            logger.info(f"Model kwargs: {model_kwargs}")

            # Load tokenizer separately for token counting (optional, but good for usage stats)
            # Some pipelines might not expose tokenizer easily, or it might be part of the model object.
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
            except Exception as e:
                logger.warning(f"HuggingFaceProvider: Could not load tokenizer for {model_id}. Token counting might be inaccurate. Error: {e}")
                self.tokenizer = None

            # Pipeline instantiation
            self.pipeline = pipeline(
                task=self.task,
                model=model_id,
                tokenizer=self.tokenizer if self.tokenizer else model_id, # Can pass tokenizer instance or model_id again
                device=device,
                token=token,
                model_kwargs=model_kwargs if model_kwargs else None,
                trust_remote_code=self.config.provider_options.get("trust_remote_code", False) # For some models
            )
            logger.info(f"HuggingFaceProvider: Model '{model_id}' loaded successfully for task '{self.task}'.")

        except Exception as e:
            logger.error(f"HuggingFaceProvider: Failed to load model '{model_id}'. Error: {e}", exc_info=True)
            raise ModelAPIError(f"HuggingFaceProvider: Failed to load model '{model_id}'. Error: {str(e)}") from e


    @classmethod
    def get_provider_name(cls) -> str:
        return "huggingface"

    @classmethod
    def validate_config(cls, config: ModelConfig) -> None:
        if not config.model_id:
            raise ValueError("HuggingFaceProvider: 'model_id' is required in ModelConfig.")
        # Further validation could check if 'transformers' and 'torch' are installed
        # if not pipeline or not torch:
        #    raise ModelAPIError("HuggingFaceProvider: 'transformers' and 'torch' libraries are not available.")


    def _count_tokens(self, text: str) -> Optional[int]:
        if self.tokenizer and text:
            try:
                return len(self.tokenizer.encode(text))
            except Exception as e:
                logger.warning(f"HuggingFaceProvider: Tokenizer failed to encode text for token counting: {e}")
        return None

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not self.pipeline:
            raise ModelAPIError("HuggingFaceProvider: Pipeline not initialized. Call _setup() first or check for errors during init.")

        start_time = time.time()
        
        # Map ModelRequest to pipeline arguments
        # For text-generation, the input is usually the prompt string directly.
        # For other tasks, it might be a dictionary or list.
        
        # Default pipeline arguments from ModelConfig and ModelRequest
        pipeline_args = {
            "max_length": request.max_tokens or self.config.max_tokens, # Often 'max_length' or 'max_new_tokens'
            # Transformers uses 'temperature', 'top_k', 'top_p', 'num_return_sequences' etc.
            # These should map from ModelConfig/ModelRequest if available.
        }
        if request.temperature is not None: # Usually supported
            pipeline_args["temperature"] = request.temperature 
        
        # Add any kwargs from the request, these might be pipeline-specific
        if request.kwargs:
            pipeline_args.update(request.kwargs)

        # Handle different tasks' input needs
        # This is a simplification. Real mapping can be complex.
        input_data = request.prompt
        if self.task == "text2text-generation" or self.task == "summarization" or "translation" in self.task :
             input_data = request.prompt # Usually a string
        elif self.task == "text-generation":
             input_data = request.prompt # Usually a string
             # text-generation often uses 'max_new_tokens' instead of 'max_length' for output control
             if "max_length" in pipeline_args and self.config.provider_options.get("use_max_new_tokens", True):
                 pipeline_args["max_new_tokens"] = pipeline_args.pop("max_length")

        # Remove None values from pipeline_args as some pipelines are picky
        pipeline_args = {k: v for k, v in pipeline_args.items() if v is not None}
        
        logger.debug(f"HuggingFaceProvider: Calling pipeline for model {self.config.model_id} with args: {pipeline_args} and input length {len(input_data)}")

        error_content: Optional[str] = None
        response_text: str = ""
        
        try:
            # Ensure pipeline_args are not passed if empty, some pipelines error out
            if pipeline_args:
                output = self.pipeline(input_data, **pipeline_args)
            else:
                output = self.pipeline(input_data)
            
            # Output format varies by pipeline task.
            # For text-generation, often a list of dicts: [{'generated_text': '...'}]
            # For summarization, often: [{'summary_text': '...'}]
            if isinstance(output, list) and output:
                first_result = output[0]
                if isinstance(first_result, dict):
                    if "generated_text" in first_result:
                        response_text = first_result["generated_text"]
                    elif "summary_text" in first_result:
                        response_text = first_result["summary_text"]
                    elif "translation_text" in first_result:
                        response_text = first_result["translation_text"]
                    else: # Try to find any text-like key
                        for key, value in first_result.items():
                            if isinstance(value, str):
                                response_text = value
                                logger.warning(f"HuggingFaceProvider: Used generic key '{key}' for response text.")
                                break
                        if not response_text:
                            error_content = "HuggingFaceProvider: Could not determine output key in pipeline response."
                elif isinstance(first_result, str): # Some pipelines might return list of strings
                    response_text = first_result
                else:
                    error_content = f"HuggingFaceProvider: Unexpected item type in pipeline output list: {type(first_result)}"
            elif isinstance(output, str): # Some pipelines might return a single string
                 response_text = output
            else:
                error_content = f"HuggingFaceProvider: Unexpected output format from pipeline: {type(output)}"
            
            # If the input prompt was part of the generated_text (common for CausalLMs), remove it.
            if self.task == "text-generation" and \
               self.config.provider_options.get("remove_prompt_from_response", True) and \
               response_text.startswith(request.prompt):
                response_text = response_text[len(request.prompt):].lstrip()


        except Exception as e:
            logger.error(f"HuggingFaceProvider: Error during pipeline execution for model {self.config.model_id}: {e}", exc_info=True)
            error_content = str(e)

        latency = time.time() - start_time
        
        # Token counting
        input_tokens = self._count_tokens(request.prompt)
        output_tokens = self._count_tokens(response_text)
        usage_data = {}
        if input_tokens is not None: usage_data["input_tokens"] = input_tokens
        if output_tokens is not None: usage_data["output_tokens"] = output_tokens


        return ModelResponse(
            content=response_text,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage_data if usage_data else None,
            metadata={"task": self.task, "latency_seconds": latency},
            error=error_content,
            latency=latency # Redundant with metadata but part of ModelResponse spec
        )

    # Basic fallbacks for async/streaming, true implementation requires more
    async def agenerate(self, request: ModelRequest) -> ModelResponse:
        logger.info("HuggingFaceProvider.agenerate is using asyncio.to_thread to run synchronous generate.")
        try:
            return await asyncio.to_thread(self.generate, request)
        except Exception as e:
            logger.error(f"HuggingFaceProvider.agenerate error: {e}", exc_info=True)
            return ModelResponse(
                content="",
                model_id=self.config.model_id,
                provider=self.get_provider_name(),
                error=f"Async execution error: {str(e)}"
            )

    def stream(self, request: ModelRequest) -> Generator[str, None, None]:
        # Streaming with pipeline is possible for some models/tasks (e.g. text-generation with TextIteratorStreamer)
        # This is a simplified version.
        logger.warning("HuggingFaceProvider.stream is a basic implementation. For full streaming, use a TextIteratorStreamer with the pipeline.")
        
        # For simplicity, generate full response and then yield it.
        # A true streaming implementation would involve TextIteratorStreamer or similar.
        response = self.generate(request)
        if response.error:
            yield f"ERROR: {response.error}"
        elif response.content:
            # Yield content in chunks (e.g. by words or sentences) to simulate streaming
            words = response.content.split(" ")
            for i, word in enumerate(words):
                if i < len(words) -1 :
                    yield word + " "
                else:
                    yield word
                time.sleep(0.01) # Simulate small delay between chunks
        else:
            yield ""


    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]:
        logger.warning("HuggingFaceProvider.astream is using asyncio.to_thread with self.stream, as self.stream is synchronous.")
        # self.stream() calls self.generate() which is synchronous and then simulates streaming.
        # We run the synchronous generator in a thread and collect its output.
        try:
            # The list() call will exhaust the generator returned by self.stream(request)
            stream_items = await asyncio.to_thread(list, self.stream(request))
            for item in stream_items:
                yield item
                await asyncio.sleep(0) # Yield control to the event loop between chunks
        except Exception as e:
            logger.error(f"HuggingFaceProvider.astream error during threaded execution: {e}", exc_info=True)
            yield f"ERROR: Async streaming error: {str(e)}"
```
