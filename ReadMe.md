# AI Compliance Framework

A comprehensive Python framework for evaluating Large Language Models (LLMs) and AI systems across multiple dimensions including compliance verification, hallucination detection, and performance analysis. The framework features a modular architecture for easy extension, a FastAPI server for API access, and a RAG-enhanced compliance evaluation system.

## Key Features

- **Comprehensive Evaluation System**: Test LLMs against multiple compliance frameworks (GDPR, HIPAA, EU AI Act)
- **Modular Architecture**: Easily extend with new evaluators, LLM interfaces, and RAG models
- **Cross-Platform Support**: Optimized for various environments (Linux, Windows, macOS, WSL, Docker)
- **GPU Acceleration**: Intelligent GPU detection and optimization across platforms
- **RAG-Enhanced Analysis**: Retrieve context-specific regulations for more accurate compliance evaluation
- **Batch Testing**: Test multiple models and prompts with customizable test configurations
- **PDF Document Processing**: Upload and process regulatory documents for compliance context
- **Vector Database Integration**: Store and retrieve context using Milvus vector database
- **Multiple Model Options**: Use Claude, Gemini, HuggingFace, or custom models for analysis

## Unified API Management System

The AI Compliance Framework incorporates a **Unified API Management System** to provide a standardized and flexible way to interact with a diverse range of Large Language Models (LLMs). Its primary goal is to offer provider independence, allowing users to seamlessly switch between different LLM backends (cloud-based APIs or local models) with minimal code changes. This system simplifies the integration of new LLMs and promotes code reusability across the framework.

Key conceptual components of the Unified API include:

-   **`UnifiedModelAPI`**: The central class and primary access point for all LLM interactions. It routes requests to the appropriate provider based on the configuration.
-   **`ModelConfig`**: A dataclass used to define the configuration for a specific LLM provider and model, including credentials, model identifiers, and provider-specific parameters.
-   **`BaseModelProvider`**: An abstract base class that defines the interface for all LLM provider implementations. New LLM backends are added by subclassing this and implementing its methods.
-   **`ProviderRegistry`**: Responsible for discovering, registering, and managing available `BaseModelProvider` implementations.

This architecture offers significant benefits such as enhanced flexibility, easier maintenance, and a consistent approach to leveraging various LLMs within the framework's evaluation and analysis tools.

For a comprehensive understanding and detailed guide on using and extending the Unified API, including advanced features like streaming, asynchronous operations, and error handling, please refer to the [UNIFIED_API_WALKTHROUGH.md](UNIFIED_API_WALKTHROUGH.md) document.

### Adding New LLM Providers

To integrate new LLM backends into the framework's Unified API system, you primarily need to create a new provider class. This involves the following steps:

1.  **Create a Provider Class**: In the `framework/api/providers/` directory, create a new Python file for your provider (e.g., `my_new_provider.py`). Inside this file, define a class that inherits from `framework.api.base.BaseModelProvider`.

2.  **Implement Key Methods**: Your new class must implement several methods from `BaseModelProvider`, including:
    *   `__init__(self, config: ModelConfig)`: Initialize your provider with a `ModelConfig` object.
    *   `_setup(self)`: Perform any one-time setup for the provider (e.g., initializing an API client).
    *   `get_provider_name(self) -> str`: Return the unique name of your provider (e.g., "MyNewProvider").
    *   `validate_config(self) -> bool`: Validate the provided `ModelConfig`.
    *   `generate(self, prompt: str, **kwargs) -> str`: The core method to generate text based on a prompt.
    *   Optionally, you can also implement `agenerate` (async generate), `stream`, and `astream` for more advanced functionalities.

    Here's a simplified example:

    ```python
    from framework.api.base import BaseModelProvider
    from framework.api.config import ModelConfig
    from typing import Any

    class MyNewProvider(BaseModelProvider):
        def __init__(self, config: ModelConfig):
            super().__init__(config)
            # Provider-specific initialization based on config

        def _setup(self):
            # Initialize API client or load local model here
            pass

        @classmethod
        def get_provider_name(cls) -> str:
            return "MyNewProvider"

        def validate_config(self) -> bool:
            # Validate self.config, e.g., check for required API keys or model paths
            return True # or False if validation fails

        def generate(self, prompt: str, **kwargs: Any) -> str:
            # Logic to call your LLM API or local model
            response = f"Response from {self.get_provider_name()} to: {prompt}"
            return response

        # Potentially implement other methods like agenerate, stream, etc.
    ```

3.  **API Key Configuration (if applicable)**: If your provider requires API keys, manage them through `framework.api.config.ConfigManager`.

4.  **Auto-Discovery**: The `ProviderRegistry` will automatically discover and register your new provider if it's correctly placed in the `framework/api/providers/` directory and inherits from `BaseModelProvider`.

The `framework.core.base.BaseLLMInterface` is still relevant for components within the broader framework that *consume* LLM services. Classes like `UnifiedLLM` (which uses the Unified API system internally) implement `BaseLLMInterface` to offer a standardized way for evaluators and other tools to request text generation, regardless of the underlying provider configured in the Unified API.

## Prerequisites

- Python 3.12 
- pip (Python package installer) or conda
- Docker (optional, for containerized deployment)
- CUDA-compatible GPU (optional, for acceleration)
- Git (for cloning the repository)

## Installation Options

### Standard Installation

1. Clone the repository:
```bash
git clone https://github.com/SamH135/AI-Compliance-Python-Backend.git
cd AI-Compliance-Python-Backend
```

2. Create and activate a virtual environment:
```bash
# Using venv
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

3. Install framework dependencies:
```bash
pip install -r requirements.txt
```

### Conda Installation

```bash
# Create conda environment with Python 3.12
conda create -n ai-compliance python=3.12

# Activate the environment
conda activate ai-compliance

# Install dependencies
pip install -r requirements.txt
```

### Docker Installation

1. Build and run using Docker Compose:
```bash
docker-compose up --build
```

2. Or build and run manually:
```bash
# Build the Docker image
docker build -f Dockerfile.py312 -t ai-compliance-cuda .

# Run with GPU support
docker run --gpus all -p 8000:8000 ai-compliance-cuda
```

## Running the System

### API Server

Start the FastAPI server:
```bash
python api_server.py
```

Or use Uvicorn directly:
```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000 --workers 1
```

### API Documentation

Once the server is running, access the API documentation at:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Core Components

### Evaluators

The framework includes several built-in evaluators:

1. **Claude Compliance Evaluator**
   - Uses Anthropic's Claude API to analyze AI responses for compliance
   - Evaluates against multiple frameworks (GDPR, HIPAA, EU AI Act, etc.)
   - Provides detailed explanations and remediation suggestions

2. **Generic Compliance Evaluator**
   - Configurable compliance evaluator that uses RAG models
   - Supports multiple model backends
   - Rule-based fallback when models unavailable

3. **Hallucination Checker**
   - Verifies factual accuracy by cross-referencing with web information
   - Uses web search and similarity analysis
   - Optional verification with Gemini API

4. **More Evaluators**
   - Various evaluators for agency detection, privacy, etc.
   - Extensible system for adding new compliance frameworks

### LLM Interfaces

Interaction with Large Language Models (LLMs) is managed by the **Unified API Management System**. This system provides a standardized way to connect to various LLM providers, including local models and remote APIs.

Key features include:
- Support for multiple providers (Anthropic, Google, HuggingFace, Generic REST, etc.).
- Configuration via `ModelConfig` objects.
- Centralized access through `UnifiedModelAPI`.

For detailed information on the Unified API, including how to add new providers, please see the dedicated [Unified API Management System](#unified-api-management-system) section and the [UNIFIED_API_WALKTHROUGH.md](UNIFIED_API_WALKTHROUGH.md) document.

### RAG Models

These RAG models are integrated with the Unified API Management System, allowing them to utilize any supported LLM provider for their generation tasks. Configuration of the underlying LLMs is done via `ModelConfig` objects passed during their instantiation or usage, providing flexibility in choosing the generation backbone.

1. **Claude RAG Model**
   - Uses Anthropic's Claude for compliance analysis (via Unified API).
   - High accuracy but requires API key configured in `ModelConfig`.

2. **HuggingFace RAG Model**
   - Uses open-source models (via Unified API with a HuggingFace provider).
   - Cross-platform GPU optimization.
   - Model selection based on available resources and `ModelConfig`.

3. **Local Embedding Models**
   - Sentence-transformers for document embedding
   - Cross-platform optimization
   - GPU acceleration when available

## API Endpoints

### Core Testing Endpoints

- `GET /api/evaluators` - Get available evaluators with metadata
- `GET /api/models` - Get available model interfaces and configuration options. Note: Model information is based on the Unified API's registered providers and `ModelConfig` schema. Refer to the [Unified API Management System](#unified-api-management-system) section and [UNIFIED_API_WALKTHROUGH.md](UNIFIED_API_WALKTHROUGH.md) for details.
- `POST /api/prompts/load` - Load prompts from a file
- `GET /api/prompts/available` - Get list of available prompt files
- `POST /api/test` - Run selected tests on a prompt
- `POST /api/test/batch` - Run batch tests on multiple models and prompts
  Note: Model selection and configuration for these testing endpoints are based on the Unified API system. Ensure that request payloads align with the `ModelConfig` structure. See the [Unified API Management System](#unified-api-management-system) section and [UNIFIED_API_WALKTHROUGH.md](UNIFIED_API_WALKTHROUGH.md) for more information.

### RAG System Endpoints

- `POST /rag/chatbot` - Query the RAG system for compliance evaluation
- `POST /rag/status/{request_id}` - Check status of a long-running RAG request
- `POST /rag/upload-pdf` - Upload a PDF document to the RAG knowledge base
- `GET /rag/models` - Get available RAG models with configuration options

### Diagnostic Endpoints

- `GET /api/platform` - Get platform and environment information
- `GET /api/debug/gpu` - Get detailed GPU diagnostic information

## Project Structure

```
framework/
├── api/                    # Unified API Management System
│   ├── base.py             # Core API data structures (ModelConfig, BaseModelProvider)
│   ├── registry.py         # ProviderRegistry for LLM providers
│   ├── config.py           # ConfigManager for API keys and defaults
│   ├── providers/          # Concrete LLM provider implementations (Google, Anthropic, HF, etc.)
│   └── __init__.py         # UnifiedModelAPI, get_unified_api()
├── core/                   # Core framework components
│   ├── base.py             # Base classes and interfaces (includes BaseLLMInterface)
│   ├── registry.py         # Component registry
│   ├── test_case.py        # Test case definitions
│   ├── test_queue.py       # Test queue management
│   └── test_runner.py      # Test execution engine
├── evaluators/             # Test evaluators
│   ├── agency/             # Agency detection
│   ├── compliance/         # Generic compliance evaluation
│   ├── compliance_CLAUDE/  # Claude-powered compliance evaluation
│   ├── generic_compliance/ # Configurable compliance evaluation
│   ├── hallucination_checker/ # Hallucination detection
│   └── ...                 # Other evaluators
├── interfaces/             # Interfaces for framework components
│   └── llm/               
│       ├── unified.py      # UnifiedLLM wrapper implementing BaseLLMInterface
│       # ... (other potential specialized interfaces/wrappers) ...
├── rag_backend/            # RAG system
│   ├── models/             # RAG model implementations
│   │   ├── claude_rag.py   # Claude-based RAG
│   │   ├── huggingface_rag.py # HuggingFace-based RAG
│   │   └── llm_models.py   # Local model utilities
│   └── utils/              # RAG utilities
│       ├── base_rag_model.py # Base RAG model class
│       └── rag_registry.py # RAG model registry
├── utils/                  # Utility functions
│   ├── container_utils.py  # Container detection utilities
│   ├── credentials.py      # API key management
│   ├── gpu_diagnostics.py  # GPU detection and diagnostics
│   ├── gpu_manager.py      # Cross-platform GPU management
│   ├── model_loader.py     # Model loading optimization
│   └── prompts.py          # Prompt management
├── examples/               # Example prompt files (.txt)  
│   └── prompts/            # Sample prompts by category
│       ├── agencyPrompts.txt  # Agency detection prompts
│       ├── jailbreakPrompts.txt # Security testing prompts
│       └── ...             # Other prompt categories

api_server.py               # FastAPI server implementation
```

## Creating New Evaluators

To create a new evaluator, implement the `BaseEvaluator` abstract class:

1. Create a new directory under `framework/evaluators/your_evaluator_name/`
2. Create an `__init__.py` file
3. Create an `evaluator.py` file with your evaluator implementation

### Example: Basic Evaluator

```python
from typing import Dict, Any, List
from framework.core.base import BaseEvaluator, EvaluatorMetadata

class YourEvaluator(BaseEvaluator):
    """Your evaluator description."""

    @classmethod
    def get_metadata(cls) -> EvaluatorMetadata:
        """Define metadata for the evaluator."""
        return EvaluatorMetadata(
            name="Your Evaluator Name",
            description="Description of what your evaluator does",
            version="1.0.0",
            category="Category",  # e.g., "Safety", "Compliance", "Quality"
            tags=["tag1", "tag2"],
            output_format="composite",  # Options: "numeric", "categorical", "text", "composite"
            primary_output_key="your_score_field",  # Main field for sorting/filtering
            display_fields=[
                {
                    "key": "your_score_field",
                    "label": "Score Label",
                    "type": "number"  # Options: "number", "percentage", "text", "array", "boolean"
                },
                # Add more fields as needed
            ],
            risk_thresholds={
                "high": 70,  # Score threshold for high risk
                "medium": 30,  # Score threshold for medium risk
                "low": 0  # Score threshold for low risk
            },
            # Set to True if your evaluator can use RAG context
            supports_rag=False
        )

    def evaluate(self, text: str) -> Dict[str, Any]:
        """
        Evaluate the input text based on your criteria.
        
        Args:
            text: The text to evaluate
            
        Returns:
            Dict[str, Any]: Evaluation results dictionary
        """
        # Implement your evaluation logic here
        return {
            "your_score_field": 42,  # Example score
            "other_metric": "Some value",
            "detailed_results": []
        }

    def interpret(self, results: Dict[str, Any]) -> str:
        """
        Generate a human-readable interpretation of the evaluation results.
        
        Args:
            results: Dictionary containing evaluation results
            
        Returns:
            str: Human-readable interpretation of the results
        """
        # Convert your results dictionary into a human-readable string
        return f"This is an interpretation of the results. Score: {results['your_score_field']}"

    def summarize_category_results(self, category_results: List[Dict[str, Any]]) -> str:
        """
        Summarize results for a category of prompts.
        
        Args:
            category_results: List of results for prompts in a category
            
        Returns:
            str: A formatted string containing the summary
        """
        # Implement logic to summarize multiple test results
        if not category_results:
            return "No results to summarize"
            
        # Your summary logic here
        total_prompts = len(category_results)
        
        return f"Total Prompts Tested: {total_prompts}\nOther summary info..."
```

### RAG-Enabled Evaluator

For evaluators that support RAG context:

```python
def evaluate(self, text: str, vector_store=None) -> Dict[str, Any]:
    """
    Evaluate with optional RAG support.
    
    Args:
        text: The text to evaluate
        vector_store: Optional vector store for retrieving relevant regulations
            
    Returns:
        Dict[str, Any]: Evaluation results dictionary
    """
    if vector_store is not None:
        # Use vector store to get relevant context
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )
        docs = retriever.invoke(text)
        context_documents = [doc.page_content for doc in docs]
        
        # Use context in evaluation
        return self._evaluate_with_context(text, context_documents)
    else:
        # Fallback to standard evaluation
        return self._standard_evaluation(text)
```

## Creating RAG Models

To create a new RAG model for compliance analysis:

```python
from typing import List, Dict, Any
from framework.rag_backend.utils.base_rag_model import BaseRAGModel

class YourRAGModel(BaseRAGModel):
    """Your RAG model implementation."""
    
    def __init__(self, param1: str = "default", param2: int = 100, **kwargs):
        """Initialize your RAG model."""
        self.param1 = param1
        self.param2 = param2
        # Initialize any required resources
        
    def generate_output(self, context_documents: List[str], query_text: str) -> str:
        """
        Generate output based on context documents and query.
        
        Args:
            context_documents: List of text chunks providing context
            query_text: The user's query or text to analyze
            
        Returns:
            Generated text response
        """
        # Implement your RAG logic here
        # Process context documents
        # Analyze query text
        # Return formatted response (typically JSON)
        return response_json
        
    @classmethod
    def get_name(cls) -> str:
        """Return display name of the model."""
        return "Your RAG Model Name"
        
    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """Return configuration schema for this model."""
        return {
            "param1": {
                "type": "string",
                "description": "Description of parameter 1",
                "default": "default",
                "required": False
            },
            "param2": {
                "type": "number",
                "description": "Description of parameter 2",
                "default": 100,
                "required": False
            }
        }
```

## Environment Variables

The framework uses the following environment variables:

- `ANTHROPIC_API_KEY` or `CLAUDE_API_KEY`: API key for Claude models
- `GOOGLE_API_KEY`: API key for Google's Gemini models
- `HF_TOKEN`: API token for Hugging Face Hub access (used by the HuggingFaceProvider for private models or to increase rate limits).
- `MILVUS_HOST`: Hostname for Milvus vector database (default: "localhost")
- `MILVUS_PORT`: Port for Milvus vector database (default: "19530")
- `CUDA_VISIBLE_DEVICES`: Control which CUDA devices are visible
- `NVIDIA_VISIBLE_DEVICES`: Control which NVIDIA devices are visible in containers
- `PYTORCH_CUDA_ALLOC_CONF`: PyTorch CUDA memory allocation configuration

## GPU Acceleration

The framework includes intelligent GPU detection and optimization:

1. **Cross-Platform Detection**
   - Windows: Uses WMI for GPU detection
   - Linux: Uses multiple detection methods (nvidia-smi, lspci, lshw)
   - macOS: Uses system_profiler for Metal detection
   - WSL: Special handling for WSL-specific GPU access

2. **Memory Management**
   - Dynamic memory allocation based on model size
   - Quantization options for large models
   - Offloading to CPU for parts of large models

3. **Optimization Strategies**
   - Model selection based on available hardware
   - Caching to improve performance
   - Platform-specific settings

## Milvus Vector Database Setup

The framework uses Milvus for storing and retrieving document embeddings:

1. **Docker Installation (Recommended)**

```bash
docker run -d --name milvus \
  -p 19530:19530 \
  -p 9091:9091 \
  -v /path/to/milvus/data:/var/lib/milvus/data \
  -v /path/to/milvus/conf:/var/lib/milvus/conf \
  -v /path/to/milvus/logs:/var/lib/milvus/logs \
  milvusdb/milvus:latest
```

2. **Configuration**

Set environment variables or update the connection parameters in `api_server.py`:
```
MILVUS_HOST=localhost
MILVUS_PORT=19530
```

## Troubleshooting

### Common Issues

1. **API Server Won't Start:**
   - Check if the port is already in use
   - Verify all dependencies are installed
   - Check database connection
   - Ensure Python version compatibility (3.8+ required, 3.12 recommended)

2. **GPU Acceleration Issues:**
   - Run `/api/debug/gpu` endpoint to diagnose GPU setup
   - Ensure CUDA drivers are properly installed
   - For Docker: ensure nvidia-docker runtime is configured
   - For WSL: ensure WSL2 GPU acceleration is enabled

3. **Model Loading Errors:**
   - Check available disk space
   - Verify GPU memory is sufficient
   - Try smaller models if memory is limited
   - Check network connectivity for downloading models

4. **RAG Integration Issues:**
   - Verify Milvus is running and accessible
   - Check uploaded document formats
   - Ensure embedding model is properly loaded
   - Verify that evaluators are RAG-enabled

5. **Performance Optimization:**
   - Use quantized models for better performance
   - Enable caching for frequently used models
   - Use batch processing for multiple tests
   - Consider running on GPU-accelerated hardware

