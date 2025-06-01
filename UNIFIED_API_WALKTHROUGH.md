# Unified API Management System Walkthrough

## 1. Introduction & Goals

The Unified API management system provides a standardized framework for interacting with various Large Language Models (LLMs) and RAG (Retrieval Augmented Generation) model backends within this AI testing framework.

**Goals & Benefits:**

*   **Provider Independence:** Allows components (like evaluators, test subjects) to use different LLM providers (e.g., Anthropic, Google, local Hugging Face models, generic REST APIs) without changing their core logic. The choice of provider and model becomes a configuration detail.
*   **Simplified Integration:** Makes it easier to integrate new LLM providers into the system. Developers only need to create a new "Provider" class that conforms to a common interface.
*   **Code Reusability:** Centralizes common tasks like request/response handling, error management, API key configuration, and retry logic within the Unified API core and specific providers, reducing duplication.
*   **Consistent Interface:** Offers a uniform way for different parts of the framework to make LLM calls, improving maintainability and understandability.
*   **Extensibility:** Designed to be easily extended with new providers or advanced features like model caching or more sophisticated configuration management in the future.

This system aims to make the framework more modular, flexible, and easier to adapt to the evolving landscape of LLM services.

## 2. Core Components (`framework/api/`)

The core logic for the Unified API system resides in the `framework/api/` directory. Here's an overview of its main components:

### `base.py`

This file defines the fundamental data structures and interfaces:

*   **`ModelConfig` (dataclass):**
    *   Standardizes the configuration for any LLM provider.
    *   Key fields: `provider` (str, e.g., "google"), `model_id` (str, e.g., "gemini-pro"), `api_key` (Optional[str]), `api_url` (Optional[str] for custom provider endpoints), `temperature` (float), `max_tokens` (int), `timeout` (int), `max_retries` (int), `retry_delay` (float).
    *   Includes `provider_options: Dict[str, Any]` for provider-specific settings (e.g., custom headers for a generic REST API, device settings for local Hugging Face models).
    *   `usage_type: ModelType` (Enum: `TEST_SUBJECT`, `EVALUATOR`, `RAG`, `UTILITY`) for logging/metrics.

*   **`ModelRequest` (dataclass):**
    *   Standardizes the data sent *to* a model for a generation task.
    *   Fields: `prompt` (str), `system_prompt` (Optional[str]), `messages` (Optional[List[Dict[str, str]]] for chat models), `context` (Optional[List[str]] for RAG).
    *   Allows overriding `temperature` and `max_tokens` from `ModelConfig` for a specific request.
    *   `kwargs: Dict[str, Any]` for additional parameters specific to a provider or model call.

*   **`ModelResponse` (dataclass):**
    *   Standardizes the data received *from* a model after a generation task.
    *   Fields: `content` (str, the main generated text), `model_id` (str), `provider` (str), `usage` (Optional[Dict[str, int]] for token counts), `metadata` (Dict[str, Any] for extra provider-specific info), `error` (Optional[str]), `latency` (Optional[float]).

*   **`BaseModelProvider` (Abstract Base Class - ABC):**
    *   Defines the contract (interface) that every specific provider implementation must follow.
    *   Key abstract methods:
        *   `_setup(self) -> None`: For provider-specific initialization (e.g., setting up API clients).
        *   `generate(self, request: ModelRequest) -> ModelResponse`: Synchronous text generation.
        *   `agenerate(self, request: ModelRequest) -> ModelResponse`: Asynchronous text generation.
        *   `stream(self, request: ModelRequest) -> Generator[str, None, None]`: Synchronous streaming generation.
        *   `astream(self, request: ModelRequest) -> AsyncGenerator[str, None]`: Asynchronous streaming generation.
        *   `get_provider_name(cls) -> str` (classmethod): Returns the unique string identifier for the provider (e.g., "google", "anthropic").
        *   `validate_config(cls, config: ModelConfig) -> None` (classmethod): Validates provider-specific aspects of a `ModelConfig`.

*   **Error Classes (`ModelAPIError`, `ModelAPIConnectionError`, `ModelAPIRateLimitError`):**
    *   Custom exception classes for consistent error handling across the unified API.

### `registry.py`

*   **`ProviderRegistry`:**
    *   Manages the registration and discovery of all available `BaseModelProvider` implementations.
    *   `register_provider(provider_class)`: Manually adds a provider class to the registry.
    *   `get_provider(name: str) -> Type[BaseModelProvider]`: Retrieves a provider class by its registered name.
    *   `list_providers() -> List[str]`: Returns a list of names of all registered providers.
    *   `auto_discover(package)`: Automatically imports modules from the `framework/api/providers/` package and registers any `BaseModelProvider` subclasses found.

### `config.py`

*   **`ConfigManager`:**
    *   Manages default configurations for providers, such as environment variable names for API keys (`env_key`) and default model IDs for a given provider.
    *   Used by `UnifiedModelAPI` to supplement `ModelConfig` instances if certain details (like `api_key` or `api_url`) are not explicitly provided by the user, allowing them to be sourced from environment variables or pre-defined defaults.

### `providers/` (Subdirectory)

This directory contains the concrete implementations of `BaseModelProvider` for various LLM services:

*   **`anthropic.py` (`AnthropicProvider`):** For Anthropic's Claude models.
*   **`google.py` (`GoogleProvider`):** For Google's Gemini models.
*   **`huggingface.py` (`HuggingFaceProvider`):** For local Hugging Face transformer models (using the `transformers.pipeline` API).
*   **`generic.py` (`GenericRestProvider`):** For interacting with LLMs exposed via generic REST APIs, requiring configuration for prompt/output keys and headers.
*   **`local.py` (`LocalProvider`):** A mock provider for testing and development. Can echo prompts, return fixed responses, or simulate errors and delays.

### `__init__.py` (in `framework/api/`)

This file acts as the main entry point and orchestrator for the unified API system:

*   **`UnifiedModelAPI`:**
    *   The central class that most components will interact with (often via the `get_unified_api()` singleton).
    *   Initializes and holds instances of `ProviderRegistry` and `ConfigManager`.
    *   `get_provider(config: Union[ModelConfig, Dict]) -> BaseModelProvider`:
        *   Takes a `ModelConfig` object or a dictionary to construct one.
        *   Resolves the full configuration by applying defaults from `ConfigManager` (e.g., for API keys from environment variables).
        *   Uses the `ProviderRegistry` to get the appropriate provider class based on `config.provider`.
        *   Instantiates the provider with the resolved `ModelConfig`.
        *   Caches provider instances to reuse them for similar configurations.
    *   `generate(prompt: str, config: ..., **kwargs) -> ModelResponse`:
        *   The primary method for making LLM calls.
        *   Constructs a `ModelRequest` from the input prompt and other parameters.
        *   Calls `get_provider()` to obtain the configured provider instance.
        *   Invokes the `provider.generate(request)` method.
        *   Returns the standardized `ModelResponse`.
    *   Also provides `agenerate()`, `stream()`, `astream()` methods mirroring the provider interface.
    *   Includes helper factory methods like `create_test_subject()`, `create_rag()`, `create_evaluator()` which return wrapper objects pre-configured for specific use cases.

*   **Wrapper Classes (`TestSubjectWrapper`, `RAGWrapper`, `EvaluatorWrapper`):**
    *   These classes adapt the `UnifiedModelAPI`'s functionality to specific interfaces or common usage patterns expected by other parts of the framework.
    *   For example, `TestSubjectWrapper` might implement the `BaseLLMInterface` from `framework.core.base` but make its calls using `self.api.generate()`. This allows existing components that expect a `BaseLLMInterface` to seamlessly use models via the unified API.

*   **`get_unified_api() -> UnifiedModelAPI`:**
    *   A singleton factory function that returns *the* instance of `UnifiedModelAPI`. This ensures that all parts of the system share the same API manager, provider registry, configuration settings, and provider instance cache.

## 3. Workflow Example 1: Using `UnifiedLLM`

This example demonstrates how a component (like a test subject or a simple evaluator) might use `UnifiedLLM` to get a response from an LLM, configured to use the `local` provider for simplicity.

**Scenario:** A component needs to generate text using an LLM configured as `provider="local"` and `model_id="echo-test"`.

1.  **Instantiation of `UnifiedLLM`:**
    *   The component would typically be configured with parameters like provider name, model ID, and any specific options.
    *   Code:
        ```python
        from framework.interfaces.llm.unified import UnifiedLLM
        
        # Configuration might come from a config file, UI, or test setup
        llm_config = {
            "provider": "local",
            "model_id": "echo-test",
            "provider_options": {"mode": "echo"} # Specific to LocalProvider
        }
        my_llm = UnifiedLLM(**llm_config)
        ```

2.  **Inside `UnifiedLLM.__init__(...)`:**
    *   `self.api_manager = get_unified_api()`: It retrieves the singleton instance of `UnifiedModelAPI`.
    *   It then calls `self.wrapper = self.api_manager.create_test_subject(model_id_or_provider=model_id, provider=provider, **other_configs)`.
        *   `create_test_subject` is a helper in `UnifiedModelAPI` that constructs a `ModelConfig` object using the provided parameters (e.g., `provider="local"`, `model_id="echo-test"`, `usage_type=ModelType.TEST_SUBJECT`, and `provider_options`).
        *   This `ModelConfig` is then used to get a provider instance (see next step).
        *   Finally, `create_test_subject` returns an instance of `TestSubjectWrapper`, initialized with the `UnifiedModelAPI` instance and the created `ModelConfig`. This `TestSubjectWrapper` is stored as `self.wrapper` in `UnifiedLLM`.

3.  **Inside `UnifiedModelAPI.get_provider(config: ModelConfig)` (called by `create_test_subject` indirectly):**
    *   **Configuration Resolution:** The `ModelConfig` object (e.g., for `provider="local"`, `model_id="echo-test"`) is finalized. If some fields like `api_key` or default `api_url` were missing, `ConfigManager` would be consulted to fill them from environment variables or predefined defaults for the "local" provider (though "local" typically doesn't need these).
    *   **Provider Retrieval:** `ProviderRegistry.get_provider("local")` is called, which returns the `LocalProvider` class definition.
    *   **Provider Validation & Instantiation:** `LocalProvider.validate_config(config)` is called. If valid, an instance of `LocalProvider` is created: `provider_instance = LocalProvider(config)`. The `provider_instance._setup()` method is called during its `__init__`.
    *   **Caching:** This `provider_instance` is cached in `UnifiedModelAPI._provider_cache` against a key derived from its configuration, so subsequent requests with the exact same config will reuse this instance.

4.  **Calling `my_llm.generate_response("Hello world")`:**
    *   This call is delegated to `self.wrapper.generate_response("Hello world")`, where `self.wrapper` is the `TestSubjectWrapper` instance.

5.  **Inside `TestSubjectWrapper.generate_response(prompt, **kwargs)`:**
    *   It calls `self.api.generate(prompt=prompt, config=self.config, **kwargs)`.
        *   `self.api` is the `UnifiedModelAPI` instance.
        *   `self.config` is the `ModelConfig` for `provider="local"`, `model_id="echo-test"`.

6.  **Inside `UnifiedModelAPI.generate(prompt, config, **kwargs)`:**
    *   A `ModelRequest` object is created: `ModelRequest(prompt="Hello world", temperature=config.temperature, ... , kwargs=kwargs)`.
    *   It calls `self.get_provider(config)` again. This time, due to caching, it likely returns the already instantiated `LocalProvider` for "echo-test".
    *   It then calls `provider_instance.generate(model_request_obj)`.

7.  **Inside `LocalProvider.generate(request: ModelRequest)`:**
    *   Since `provider_options` had `{"mode": "echo"}`, it prepends "Echo: " to the `request.prompt`.
    *   It constructs a `ModelResponse` object:
        ```python
        ModelResponse(
            content="Echo: Hello world",
            model_id="echo-test",
            provider="local",
            usage={"input_tokens": 2, "output_tokens": 3}, # Example usage
            error=None,
            latency=0.01 # Example latency
        )
        ```
    *   This `ModelResponse` is returned.

8.  **Back to `UnifiedModelAPI.generate()`:**
    *   It receives the `ModelResponse` from the provider.
    *   It might do some logging (e.g., `provider._log_usage(request, response)`).
    *   It returns this `ModelResponse`.

9.  **Back to `TestSubjectWrapper.generate_response()`:**
    *   It receives the `ModelResponse`.
    *   If `response.error` is present, it might log it or format an error string.
    *   It extracts and returns `response.content` (the string "Echo: Hello world").

10. **Back to the original caller:**
    *   The component receives the string "Echo: Hello world".

This flow demonstrates how the request goes through layers of abstraction, configuration is applied, the correct provider is chosen, and a standardized response is processed, ultimately providing the simple string output expected by `BaseLLMInterface`.

## 4. Workflow Example 2: Using a Refactored RAG Model (e.g., `ClaudeRAG`)

This example shows how a refactored RAG model, like `ClaudeRAG`, uses the unified API.

**Scenario:** An application uses `ClaudeRAG` to get a compliance analysis.

1.  **Instantiation of `ClaudeRAG`:**
    *   Code:
        ```python
        from framework.rag_backend.models.claude_rag import ClaudeRAG
        
        # Config for ClaudeRAG might specify the Anthropic model ID
        claude_rag_instance = ClaudeRAG(model="claude-3-sonnet-20240229", temperature=0.1)
        ```

2.  **Inside `ClaudeRAG.__init__(...)` (Refactored):**
    *   It takes parameters like `model` (which becomes `model_id` for the provider), `temperature`, etc.
    *   It constructs a configuration dictionary for `UnifiedRAG`:
        ```python
        unified_rag_config = {
            "provider": "anthropic", # Hardcoded for ClaudeRAG
            "model_id": "claude-3-sonnet-20240229",
            "temperature": 0.1,
            # api_key can be passed if available, otherwise ConfigManager handles it
        }
        ```
    *   It then instantiates `self.unified_rag_client = UnifiedRAG(**unified_rag_config)`.
    *   `UnifiedRAG.__init__` works similarly to `UnifiedLLM.__init__`:
        *   It gets the `UnifiedModelAPI` instance.
        *   It calls `self.api_manager.create_rag(model_id_or_provider="claude-3-sonnet...", provider="anthropic", **other_configs)`.
        *   `create_rag` builds a `ModelConfig` (with `usage_type=ModelType.RAG`) and gets the `AnthropicProvider` via `get_provider()`.
        *   `create_rag` returns a `RAGWrapper` instance, which is stored in `self.unified_rag_client.wrapper`.

3.  **Calling `claude_rag_instance.generate_output(context_documents, query_text)`:**
    *   `ClaudeRAG` first performs its specific logic:
        *   Constructs the detailed `system_prompt` for compliance.
        *   Constructs the detailed `user_prompt` using `context_documents` and `query_text`, asking for JSON output.
    *   Instead of making a direct `requests.post` call as it did before refactoring, it now uses its `self.unified_rag_client`.
    *   Crucially, because `ClaudeRAG` has very specific `system_prompt` and `user_prompt` needs that don't fit the `RAGWrapper`'s generic `generate_output(context, query)` method, it bypasses that and calls directly into the `UnifiedModelAPI` instance held by the wrapper:
        ```python
        # Inside ClaudeRAG.generate_output()
        model_config_for_generate = self.unified_rag_client.wrapper.config # Gets the ModelConfig for anthropic
        api_response = self.unified_rag_client.wrapper.api.generate(
            prompt=user_prompt,      # The fully constructed user prompt
            config=model_config_for_generate,
            system_prompt=system_prompt,
            temperature=self.temperature, # Specific overrides
            max_tokens=self.max_tokens
        )
        claude_response_content = api_response.content
        # Error handling for api_response.error...
        ```

4.  **Inside `UnifiedModelAPI.generate(...)` (with `AnthropicProvider`):**
    *   A `ModelRequest` is created with `user_prompt`, `system_prompt`, etc.
    *   `get_provider(model_config_for_generate)` is called, returning the cached `AnthropicProvider` instance.
    *   `anthropic_provider_instance.generate(model_request_obj)` is invoked.

5.  **Inside `AnthropicProvider.generate(request: ModelRequest)`:**
    *   It retrieves the API key from its `self.config.api_key` (which `UnifiedModelAPI` would have populated via `ConfigManager` if not explicitly set).
    *   It constructs the JSON payload specific to Anthropic's Messages API (using `request.messages` or `request.prompt`, `request.system_prompt`, `request.temperature`, `request.max_tokens`).
    *   It makes the actual HTTP POST request to the Anthropic API using its configured `requests.Session` (which includes retry logic).
    *   It handles API errors (like 429 rate limits, other HTTP errors) and parses the response.
    *   It extracts the generated text, usage data (input/output tokens from Anthropic's response), and any errors.
    *   It returns a `ModelResponse` object.

6.  **Back to `ClaudeRAG.generate_output()`:**
    *   It receives the `ModelResponse` (stored in `api_response`).
    *   It checks `api_response.error` and uses `api_response.content` (which is `claude_response_content`).
    *   It then proceeds with its existing logic to parse the JSON from `claude_response_content`, calculate scores, and format the final JSON string result.

This workflow shows how a previously complex, direct-API-accessing class (`ClaudeRAG`) can be refactored to delegate its core LLM communication to the Unified API, thereby benefiting from centralized API key management, retry logic, and the potential to switch underlying providers (though `ClaudeRAG` is hardcoded to Anthropic, its internal `UnifiedRAG` client could be made more flexible if needed). The specialized prompting and output parsing logic specific to `ClaudeRAG`'s task remain within `ClaudeRAG`.

## 5. Configuration Guide

Configuring components (like evaluators, test subjects, or RAG models that use the Unified API) to use specific LLM providers and models is primarily done through the parameters passed when instantiating them, which in turn populate a `ModelConfig` object.

**Key Configuration Parameters (via `ModelConfig`):**

When a component uses `UnifiedLLM`, `UnifiedRAG`, or interacts directly with `UnifiedModelAPI.generate()`, the choice of LLM is determined by the `ModelConfig` (or a dictionary that gets converted into one). The most important fields are:

*   **`provider: str`**: (Mandatory) The name of the provider to use. This must match one of the registered provider names (e.g., `"anthropic"`, `"google"`, `"huggingface"`, `"generic_rest"`, `"local"`).
*   **`model_id: str`**: (Mandatory) The specific model identifier for the chosen provider (e.g., `"claude-3-sonnet-20240229"`, `"gemini-1.5-pro-latest"`, `"TinyLlama/TinyLlama-1.1B-Chat-v1.0"` for HuggingFace). For `generic_rest`, this should be a descriptive name for your endpoint (e.g., "my-custom-summarizer"), while the actual URL goes into `api_url`.
*   **`api_key: Optional[str]`**: The API key for the service.
    *   If provided explicitly here, it will be used.
    *   If `None` (default), the `UnifiedModelAPI` (via `ConfigManager` and the specific provider's `_setup` logic) will attempt to find it from environment variables (e.g., `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `HF_TOKEN`). Some providers (like `GoogleProvider`) might also support default credentials in managed environments.
*   **`api_url: Optional[str]`**: For providers that connect to a REST API, this can specify a custom base URL for the API. If `None`, the provider will use its default API URL (e.g., `AnthropicProvider` defaults to the standard Anthropic API URL). For `GenericRestProvider`, this is the main endpoint URL.
*   **`temperature: Optional[float]`**: Sets the default sampling temperature for generation.
*   **`max_tokens: Optional[int]`**: Sets the default maximum number of tokens to generate.
*   **`timeout: Optional[int]`**: Request timeout in seconds.
*   **`max_retries: Optional[int]`**: Maximum number of retries for transient errors.
*   **`retry_delay: Optional[float]`**: Base delay for exponential backoff retries.
*   **`provider_options: Optional[Dict[str, Any]]`**: A dictionary for any settings unique to the chosen provider. Examples:
    *   For `LocalProvider`: `{"mode": "echo"}` or `{"mode": "fixed_response", "fixed_response_content": "..."}`.
    *   For `GenericRestProvider`: `{"prompt_key": "input", "output_key": "result", "headers": {"X-Custom-Header": "value"}}`.
    *   For `HuggingFaceProvider`: `{"device": "cpu", "task": "text-generation", "model_kwargs": {"load_in_8bit": True}}`.

**Example: Configuring `UnifiedLLM` directly:**

```python
from framework.interfaces.llm.unified import UnifiedLLM

# Example 1: Using Google Gemini
gemini_llm = UnifiedLLM(
    provider="google",
    model_id="gemini-1.5-pro-latest",
    # api_key will be sourced from GOOGLE_API_KEY env var by default
    temperature=0.5,
    max_tokens=2048
)
# response = gemini_llm.generate_response("Tell me about the Unified API.")

# Example 2: Using a local Hugging Face model on CPU
hf_llm_cpu = UnifiedLLM(
    provider="huggingface",
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    provider_options={
        "device": "cpu",
        "task": "text-generation" 
        # HuggingFaceProvider will attempt to load token from HF_TOKEN if needed
    }
)
# response_hf = hf_llm_cpu.generate_response("What is a small language model?")

# Example 3: Using a generic REST API
# Assumes GenericRestProvider is registered and ApiLLM uses it
# Or using UnifiedLLM directly:
generic_api_llm = UnifiedLLM(
    provider="generic_rest",
    model_id="my-custom-llm-service", # Descriptive name for the generic REST service
    api_key="my_generic_api_secret_key",          # Auth for this generic API
    api_url="http://my.custom.llm/api/generate",  # Actual endpoint URL for the service
    provider_options={
        "prompt_key": "my_prompt_field",
        "output_key": "choices[0].text", # Example for a nested output
        "headers": {"X-Client-ID": "framework-test"}
    }
)
# response_generic = generic_api_llm.generate_response("Call my generic LLM.")
```

**Configuration for Evaluators (e.g., `GenericComplianceEvaluator`):**

When an evaluator (like `GenericComplianceEvaluator`) is designed to be configurable with different RAG models, its configuration would typically include a `model_type` (the registered name of the RAG model, e.g., "Claude RAG Model", "HuggingFace RAG Model", or "Unified RAG Model") and a `model_config` dictionary.

If `model_type="Unified RAG Model"` is chosen, the `model_config` would then contain the `provider`, `model_id`, and other `ModelConfig` parameters for `UnifiedRAG`:

```python
# Example: How GenericComplianceEvaluator might be configured in a test script or UI setup
evaluator_setup = {
    "evaluator_name": "Generic Compliance Analysis",
    "config": { # This is the config for GenericComplianceEvaluator itself
        "model_type": "Unified RAG Model", # Tells it to use UnifiedRAG
        "model_config": {                  # This dict is passed to UnifiedRAG's __init__
            "provider": "google",
            "model_id": "gemini-pro",
            "temperature": 0.1,
            "max_tokens": 1000
            # API key for Google provider will be picked from env var by default
        }
    }
}
# generic_eval = GenericComplianceEvaluator(
#     model_type=evaluator_setup["config"]["model_type"],
#     model_config=evaluator_setup["config"]["model_config"]
# )
# result = generic_eval.evaluate("Text to check for compliance.")
```

This allows the `GenericComplianceEvaluator` to remain provider-independent, as its RAG backend (via `UnifiedRAG`) can be configured to use any supported LLM provider.

**Role of `ConfigManager`:**

The `ConfigManager` (used internally by `UnifiedModelAPI`) helps by:
*   Providing default API URLs for known providers if not specified in `ModelConfig`.
*   Identifying standard environment variable names for API keys (e.g., `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`). If `ModelConfig.api_key` is not set, the respective provider's `_setup` method (using `ConfigManager`) will try to load it from these environment variables.

This reduces the need to explicitly pass API keys in every `ModelConfig` if they are already set in the environment.

## 6. Adding a New Provider

The Unified API system is designed to be extensible. Adding support for a new LLM provider (e.g., Cohere, AI21, a new local model type) involves these main steps:

1.  **Create a New Provider Class:**
    *   In the `framework/api/providers/` directory, create a new Python file (e.g., `cohere_provider.py`).
    *   Define a new class that inherits from `BaseModelProvider` (e.g., `class CohereProvider(BaseModelProvider):`).

2.  **Implement Required Methods:**

    *   **`__init__(self, config: ModelConfig)` and `_setup(self) -> None`:**
        *   The `__init__` should call `super().__init__(config)`.
        *   `_setup()` is where you'll initialize the client for the new LLM service.
        *   Retrieve the API key from `self.config.api_key` (which might have been populated from an env var by `ConfigManager` if not given explicitly).
        *   Store the API client instance (e.g., `self.cohere_client = cohere.Client(self.api_key)`).
        *   Handle any other provider-specific setup.

    *   **`get_provider_name(cls) -> str` (classmethod):**
        *   Return a unique string identifier for this provider (e.g., `"cohere"`). This name will be used in `ModelConfig.provider`.

    *   **`validate_config(cls, config: ModelConfig) -> None` (classmethod):**
        *   Implement any provider-specific validation for the `ModelConfig`. For example, check if required `model_id` patterns are met, or if necessary `provider_options` are present. Raise `ValueError` for invalid configurations.

    *   **`generate(self, request: ModelRequest) -> ModelResponse`:**
        *   This is the core method for synchronous generation.
        *   Translate the incoming `ModelRequest` (prompt, messages, temperature, max_tokens, etc.) into the format expected by the new provider's SDK or API.
        *   Make the API call to the LLM service.
        *   Handle errors from the API call (e.g., connection errors, API errors, rate limits) and wrap them in `ModelAPIError` or its subtypes if possible.
        *   Parse the LLM's response.
        *   Construct and return a `ModelResponse` object containing the generated `content`, `model_id` used, `provider` name, `usage` (token counts, if available), and any `error` or `metadata`.

    *   **`agenerate(...)`, `stream(...)`, `astream(...)` (Optional but Recommended):**
        *   Implement these for asynchronous and streaming capabilities if the provider's API supports them.
        *   If not implemented, they can either raise `NotImplementedError` or provide a basic synchronous fallback (though true async/streaming is preferred).

3.  **API Key Configuration (Optional but Recommended):**
    *   In `framework/api/config.py`, update the `ConfigManager.providers_config` dictionary to include an entry for your new provider, specifying the `env_key` (environment variable for its API key) and a `default_model` if applicable.
        ```python
        # In ConfigManager
        self.providers_config = {
            # ... other providers ...
            "cohere": {
                "env_key": "COHERE_API_KEY",
                "default_model": "command-r", # Example
                "api_url": "https://api.cohere.ai" # Default API URL
            }
        }
        ```

4.  **Auto-Discovery:**
    *   Once your new provider class (`CohereProvider` in `cohere_provider.py`) is created in the `framework/api/providers/` directory, the `ProviderRegistry`'s `auto_discover` mechanism (called by `UnifiedModelAPI` during its initialization) should automatically find and register it. No manual registration call is typically needed.

5.  **Testing:**
    *   Add unit tests for your new provider, similar to those for existing providers (e.g., `tests/framework/api/test_local_provider.py`). These tests should mock the actual API calls and verify that your provider correctly handles requests, configurations, and responses.

**Example Snippet for a New Provider (`MyNewProvider`):**

```python
# In framework/api/providers/my_new_provider.py
# import my_new_llm_sdk # Hypothetical SDK for the new service
from ..base import BaseModelProvider, ModelConfig, ModelRequest, ModelResponse, ModelAPIError
# Need to import logger if used
import logging
logger = logging.getLogger(__name__)


class MyNewProvider(BaseModelProvider):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.client = None # To be initialized in _setup

    def _setup(self):
        api_key = self.config.api_key # Already resolved by UnifiedModelAPI + ConfigManager
        if not api_key:
            raise ModelAPIError(f"{self.get_provider_name()}: API key is required.")
        # self.client = my_new_llm_sdk.Client(api_key=api_key, some_option=self.config.provider_options.get("option1"))
        # For example:
        self.client = True # Placeholder for actual client init
        logger.info(f"{self.get_provider_name()} setup complete for model {self.config.model_id}")


    @classmethod
    def get_provider_name(cls):
        return "my_new_provider"

    @classmethod
    def validate_config(cls, config: ModelConfig):
        if not config.model_id:
            raise ValueError("model_id is required for MyNewProvider.")
        # Add other specific validations if needed

    def generate(self, request: ModelRequest) -> ModelResponse:
        if not self.client:
            raise ModelAPIError("MyNewProvider client not initialized.")
        
        # 1. Convert ModelRequest to the format MyNewProvider's SDK/API expects
        #    provider_specific_payload = {"text": request.prompt, "max_len": request.max_tokens, ...}
            
        # 2. Make the API call using self.client
        #    try:
        #        raw_response = self.client.generate(provider_specific_payload)
        #    except Exception as e:
        #        raise ModelAPIError(f"MyNewProvider API error: {e}") from e
            
        # 3. Parse raw_response
        #    content = raw_response.get("text_output")
        #    usage = {"input_tokens": ..., "output_tokens": ...} # If available
            
        # For this example, let's return a mock response
        content = f"Response from {self.get_provider_name()} for model {self.config.model_id} to prompt: {request.prompt}"
        usage = {"input_tokens": 10, "output_tokens": 20}
            
        return ModelResponse(
            content=content,
            model_id=self.config.model_id,
            provider=self.get_provider_name(),
            usage=usage
        )
    
    # Implement agenerate, stream, astream as needed
    async def agenerate(self, request: ModelRequest) -> ModelResponse: # Basic fallback
        from typing import AsyncGenerator # Added for astream example
        return self.generate(request) 
    def stream(self, request: ModelRequest) -> Generator[str, None, None]: # Basic fallback
        response = self.generate(request)
        if response.content: yield response.content
    async def astream(self, request: ModelRequest) -> AsyncGenerator[str, None]: # Basic fallback
        response = await self.agenerate(request) # Corrected to await agenerate
        if response.content: yield response.content

```

By following this pattern, the new provider seamlessly integrates into the Unified API system and becomes available for use by any component that leverages `UnifiedModelAPI`, `UnifiedLLM`, or `UnifiedRAG`.

## 7. Runtime Considerations

Several aspects of the Unified API system are important to understand for its runtime behavior:

*   **Error Handling:**
    *   The system uses custom exceptions defined in `framework.api.base.py`: `ModelAPIError` (base class), `ModelAPIConnectionError`, and `ModelAPIRateLimitError`.
    *   Specific providers are responsible for catching their own SDK/API errors (e.g., network issues, authentication failures, rate limit responses from the actual LLM service) and wrapping them in these standard `ModelAPIError` subtypes.
    *   Components using `UnifiedModelAPI.generate()` (or wrappers like `UnifiedLLM`) should be prepared to catch these exceptions.
    *   The `ModelResponse` object also has an `error` field, which can contain error messages even if an exception wasn't raised (e.g., if a provider handles an error gracefully and returns it in the response object).

*   **Singleton `UnifiedModelAPI`:**
    *   The `get_unified_api()` function ensures that only one instance of `UnifiedModelAPI` exists throughout the application.
    *   This means the `ProviderRegistry`, `ConfigManager`, and the cache for provider instances (`_provider_cache` within `UnifiedModelAPI`) are shared globally.
    *   **Benefits:** Efficient reuse of provider instances (e.g., an `AnthropicProvider` for a specific model config is created only once). Consistent configuration access.
    *   **Considerations:** If different parts of the application needed radically different `ConfigManager` settings or `ProviderRegistry` states, the singleton model would need careful management or extension (though this is not a typical requirement).

*   **Provider Instantiation and Caching:**
    *   `UnifiedModelAPI.get_provider()` caches instances of providers based on a key derived from their `ModelConfig` (provider name, model ID, usage type).
    *   This means if multiple components request an LLM with the exact same configuration, they will share the same underlying provider instance.
    *   The `_setup()` method of a provider is called only once when it's first instantiated for a given configuration.

*   **API Key Management:**
    *   API keys are primarily managed via `ModelConfig.api_key`.
    *   If `api_key` is not explicitly set in `ModelConfig`, the `ConfigManager` (used by `UnifiedModelAPI`) and the individual provider's `_setup()` method will attempt to find the key in predefined environment variables (e.g., `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`).
    *   Providers for services that support default credentials (like Google Cloud's Application Default Credentials) may also attempt to use them if no explicit key is found.
    *   It's crucial to ensure that the necessary environment variables are set in the deployment environment if API keys are not being passed directly in configurations.

*   **Configuration Precedence:**
    *   When `UnifiedModelAPI.get_provider()` resolves the final `ModelConfig` for a provider:
        1.  Explicit parameters in the `ModelConfig` object (or dictionary) passed to `get_provider()` take highest precedence.
        2.  If certain fields (like `api_key`, `api_url`, `model_id`) are missing, `ConfigManager` defaults are applied (e.g., loading API key from env var, using a default model for the provider).
        3.  Finally, the default values defined in the `ModelConfig` dataclass itself apply if nothing else sets the field.
    *   Similarly, when calling `UnifiedModelAPI.generate()`, parameters like `temperature` or `max_tokens` passed directly to `generate()` (which go into `ModelRequest`) will override the defaults set in the `ModelConfig` for that specific call.

*   **Dependencies:**
    *   Each provider may bring its own dependencies (e.g., `GoogleProvider` needs `google-generativeai`, `HuggingFaceProvider` needs `transformers` and `torch`). These must be installed in the environment.
    *   The core unified API itself has minimal dependencies beyond standard Python.

## 8. Impact on Evaluators & Provider Independence

A key goal of the Unified API is to make other components, particularly evaluators, independent of the specific LLM provider being used.

**How Provider Independence is Achieved for Evaluators:**

1.  **Using Unified Interfaces:**
    *   If an evaluator needs general text generation capabilities, it can be designed to use `UnifiedLLM` (which implements `BaseLLMInterface`).
    *   The configuration for this evaluator would then specify the `provider`, `model_id`, and any other `ModelConfig` parameters for the `UnifiedLLM` instance it should use.
    *   Example: An evaluator that checks for politeness might use a `UnifiedLLM` instance to rephrase text or to ask an LLM to score politeness. By changing the `provider` in its config (e.g., from "anthropic" to "google"), the evaluator's logic remains the same, but the backend LLM changes.

2.  **Using `UnifiedModelAPI.generate()` Directly:**
    *   For evaluators with very specific or simple generation needs that don't require the full `BaseLLMInterface`, they can directly use `get_unified_api().generate(...)`.
    *   The `EvaluatorWrapper` (defined in `framework/api/__init__.py`) is an example of this, where it takes a `ModelConfig` and uses it for its internal `generate` calls.

3.  **Using Refactored RAG Models:**
    *   The `GenericComplianceEvaluator` demonstrates another pattern. It was already designed to dynamically load RAG models by name using `RAGModelRegistry.get_model()`.
    *   Since the RAG models it can load (like `ClaudeRAG`, `HuggingFaceRAG`) have been refactored to use `UnifiedRAG` (and thus `UnifiedModelAPI`) internally, the `GenericComplianceEvaluator` indirectly benefits from provider independence.
    *   Furthermore, `GenericComplianceEvaluator` can be configured to directly use `model_type="Unified RAG Model"`. In this case, its `model_config` would specify the `provider`, `model_id`, etc., for `UnifiedRAG`, allowing it to use any supported LLM as the backend for its RAG tasks.

**Example Scenario:**

Imagine an evaluator designed to check if an LLM's response to a question is "on-topic."

*   **Old way (potentially):** The evaluator might have hardcoded logic or specific configuration to use, say, `ApiLLM` pointed to a particular custom endpoint, or directly used a `ClaudeRAG` instance. Switching this to use a local Llama model would require code changes.
*   **New way:**
    *   The evaluator's `__init__` method takes a `model_config: Dict[str, Any]` (or parameters to build one).
    *   Inside, it gets an LLM client:
        ```python
        # In the evaluator's __init__
        # self.llm_config_dict = model_config # Store the dict
        # self.api_manager = get_unified_api()
        # self.llm_model_config = ModelConfig(**model_config) # Convert dict to ModelConfig
        
        # In its evaluate method, when it needs to ask the LLM something:
        # response_obj = self.api_manager.generate(
        #     prompt="Is the following response on topic...?", 
        #     config=self.llm_model_config
        # )
        # generated_text = response_obj.content
        ```
    *   Now, to change the LLM this evaluator uses, you only change its input `model_config` (e.g., from `{"provider": "anthropic", "model_id": "claude-2"}` to `{"provider": "huggingface", "model_id": "meta-llama/Llama-2-7b-chat-hf", "provider_options": {"device":"cpu"}}`). The evaluator's code doesn't change.

**Considerations for Specialized Evaluators:**

*   Some evaluators, like the `PrivateHallucinationCheckerEvaluator`, use highly specialized local models (e.g., NLI classifiers) that don't fit the general-purpose text generation model of the current `UnifiedModelAPI.generate()` method.
*   For such cases, these evaluators may continue to use their local models directly. The Unified API is primarily for standardizing access to generative LLMs or RAG processes that produce text.
*   If, in the future, the Unified API were extended to support other model types (e.g., `api.classify()`, `api.embed()`), then these specialized evaluators could also be migrated for those specific tasks.

By adhering to these patterns, the framework allows evaluators (and other components) to be developed with a focus on their specific logic, leaving the choice of the underlying LLM technology as a flexible configuration option. This promotes easier experimentation, adaptation to new models, and overall system maintainability.
```
