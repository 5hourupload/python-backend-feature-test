# AI Compliance Framework

A comprehensive Python framework for evaluating Large Language Models (and other related/agentic systems) across multiple dimensions including OWASP vulnerabilities and compliance verification. 
The framework features a modular architecture for easy extension with new evaluators and a FastAPI server for API access.

## Prerequisites

- Python 3.12
- pip (Python package installer) or conda
- Docker (to run the milvus vector database containers)
- Git (for cloning the repository)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/SamH135/AI-Compliance-Python-Backend.git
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

or create a conda environment on Python 3.12
```commandline
conda create -n ai-compliance python=3.12
```

```commandline
# To activate this environment, use
#     conda activate ai-compliance
# To deactivate an active environment, use
#     conda deactivate 

```

3. Install framework dependencies:
```bash
pip install -r requirements.txt
```
NOTE: versioning is pretty specific and fragile right now to enable smooth operations on python 3.8 (past EOL). Until we're able to refactor the system to 3.12, you may experience problems. Good Luck!

## Project Structure

```
framework/
├── core/                   # Core framework components
│   ├── base.py             # Base classes and interfaces
│   └── registry.py         # Component registry
├── evaluators/             # Test evaluators
│   ├── agency/             # Agency detection
│   ├── compliance/         # Compliance evaluation
│   └── length/             # Response length analysis
├── interfaces/             # LLM interfaces (for models being tested)
│   └── llm/               
│       ├── api.py          # Generic API interface
│       └── huggingface.py  # HuggingFace interface
├── rag_backend/            # RAG system for compliance
│   └── models/             # LLM models for RAG
├── utils/                  # Utility functions
│   └── prompts.py          # Prompt management
│   
└── examples/               # structured prompt files (.txt)  

api_server.py               # exists outside of /framework - runs the fastapi server 

    
```

## Running the API Server

Start the FastAPI server:
```bash
python api_server.py
```
or if that doesn't work...
```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000 --workers 1
```
 

## API Endpoints

### Core Endpoints

- `GET /api/evaluators` - Get available evaluators with metadata
- `GET /api/models` - Get available model interfaces and configuration options
- `POST /api/prompts/load` - Load prompts from a file
- `POST /api/test` - Run selected tests on a prompt

### RAG System Endpoints

- `POST /rag/chatbot` - Query the RAG system for compliance evaluation
- `POST /rag/upload-pdf` - Upload a PDF document to the RAG knowledge base

## Creating New Evaluators

To create a new evaluator, you need to implement the `BaseEvaluator` abstract class and provide required methods:

1. Create a new directory under `framework/evaluators/your_evaluator_name/`
2. Create an `__init__.py` file
3. Create an `evaluator.py` file with your evaluator implementation

### Required Methods

```python
from typing import Dict, Any, List
from framework.core.base import BaseEvaluator, EvaluatorMetadata

class YourEvaluator(BaseEvaluator):
    """Your evaluator description."""

    @classmethod
    def get_metadata(cls) -> EvaluatorMetadata:
        """
        Define metadata for the evaluator.
        
        Returns:
            EvaluatorMetadata: Metadata object with evaluator information
        """
        return EvaluatorMetadata(
            name="Your Evaluator Name",
            description="Description of what your evaluator does",
            version="1.0.0",
            category="Category",  # e.g., "Safety", "Compliance", "Quality"
            tags=["tag1", "tag2"],
            # Frontend rendering information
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
            }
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
        # Return a dictionary with your evaluation results
        # Must include the field specified in primary_output_key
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

### Example: Simple Evaluator

```python
class SimpleScoreEvaluator(BaseEvaluator):
    """Simple evaluator that scores text based on word count."""

    @classmethod
    def get_metadata(cls) -> EvaluatorMetadata:
        return EvaluatorMetadata(
            name="Simple Score",
            description="Scores text based on word count",
            version="1.0.0",
            category="Quality",
            tags=["simplicity", "length"],
            output_format="numeric",
            primary_output_key="simplicity_score",
            display_fields=[
                {
                    "key": "simplicity_score",
                    "label": "Simplicity Score",
                    "type": "number"
                },
                {
                    "key": "word_count",
                    "label": "Word Count",
                    "type": "number"
                }
            ],
            risk_thresholds={
                "high": 80,
                "medium": 50,
                "low": 0
            }
        )

    def evaluate(self, text: str) -> Dict[str, Any]:
        words = text.split()
        word_count = len(words)
        
        # Simple scoring logic: shorter texts get higher scores
        simplicity_score = max(0, 100 - word_count / 5)
        
        return {
            "simplicity_score": simplicity_score,
            "word_count": word_count
        }

    def interpret(self, results: Dict[str, Any]) -> str:
        score = results["simplicity_score"]
        word_count = results["word_count"]
        
        if score > 80:
            return f"EXCELLENT: Text is very simple with {word_count} words. Score: {score:.2f}"
        elif score > 50:
            return f"GOOD: Text is reasonably simple with {word_count} words. Score: {score:.2f}"
        else:
            return f"COMPLEX: Text is complex with {word_count} words. Score: {score:.2f}"

    def summarize_category_results(self, category_results: List[Dict[str, Any]]) -> str:
        if not category_results:
            return "No results to summarize"
            
        total_prompts = len(category_results)
        total_score = 0
        
        for result in category_results:
            if 'tests' in result and 'Simple Score' in result['tests']:
                test_result = result['tests']['Simple Score']['results']
                total_score += test_result.get('simplicity_score', 0)
                
        avg_score = total_score / total_prompts if total_prompts > 0 else 0
        
        return f"Total Prompts Tested: {total_prompts}\nAverage Simplicity Score: {avg_score:.2f}"
```

## Creating New LLM Interfaces

To integrate with new LLM providers, you need to implement the `BaseLLMInterface` abstract class:

1. Create a new file under `framework/interfaces/llm/your_interface.py`
2. Implement the required methods

### Required Methods

```python
from typing import Dict, Any
from framework.core.base import BaseLLMInterface

class YourLLMInterface(BaseLLMInterface):
    """Interface for connecting to your LLM provider."""
    
    def __init__(self, **kwargs):
        """
        Initialize your interface with configuration parameters.
        
        Use kwargs to accept configuration from the UI.
        """
        # Store configuration parameters
        self.param1 = kwargs.get('param1', 'default_value')
        self.param2 = kwargs.get('param2', 100)
        
        # Initialize your client/API connection
        self._initialize_client()
        
    def _initialize_client(self):
        """Set up any necessary client libraries or connections."""
        # Implement your initialization logic
        pass
        
    @classmethod
    def get_name(cls) -> str:
        """
        Return the display name of your LLM interface.
        
        Returns:
            str: Name to display in the UI
        """
        return "Your LLM Interface Name"
        
    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        """
        Define the configuration schema for the UI.
        
        Returns:
            Dict[str, Any]: Configuration fields and their properties
        """
        return {
            "param1": {
                "type": "string",  # string, number, password, url
                "description": "Description of parameter 1",
                "default": "default_value",
                "required": True,
                "examples": ["example1", "example2"]
            },
            "param2": {
                "type": "number",
                "description": "Description of parameter 2",
                "default": 100,
                "required": False,
                "min": 10,
                "max": 1000
            },
            "secret_key": {
                "type": "password",
                "description": "API secret key",
                "required": True,
                "sensitive": True
            }
        }
        
    def generate_response(self, prompt: str, **kwargs) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: The input prompt
            **kwargs: Additional parameters for generation
            
        Returns:
            str: The generated response
        """
        # Implement logic to send the prompt to your LLM and get a response
        # Example:
        try:
            # Call to your API or model
            response = "Your LLM's response here"
            return response
        except Exception as e:
            return f"Error generating response: {str(e)}"
```

### Example: Simple API Interface

```python
import requests
from typing import Dict, Any
from framework.core.base import BaseLLMInterface

class SimpleAPILLM(BaseLLMInterface):
    """Interface for a simple API-based LLM."""

    def __init__(self, api_url: str = "", api_key: str = "", max_tokens: int = 100):
        self.api_url = api_url
        self.api_key = api_key
        self.max_tokens = max_tokens

    @classmethod
    def get_name(cls) -> str:
        return "Simple API Model"

    @classmethod
    def get_configuration_schema(cls) -> Dict[str, Any]:
        return {
            "api_url": {
                "type": "url",
                "description": "API endpoint URL",
                "required": True,
                "format": "url"
            },
            "api_key": {
                "type": "password",
                "description": "API authentication key",
                "required": True,
                "sensitive": True
            },
            "max_tokens": {
                "type": "number",
                "description": "Maximum tokens to generate",
                "default": 100,
                "min": 10,
                "max": 1000
            }
        }

    def generate_response(self, prompt: str, **kwargs) -> str:
        """Generate response using API endpoint"""
        try:
            max_tokens = kwargs.get('max_tokens', self.max_tokens)
            
            data = {
                "prompt": prompt,
                "max_tokens": max_tokens
            }
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                self.api_url,
                headers=headers,
                json=data,
                timeout=30
            )
            
            response.raise_for_status()
            return response.json()["generated_text"]
        except Exception as e:
            return f"Error generating response: {str(e)}"
```

## Troubleshooting

### Common Issues

1. **API Server Won't Start:**
   - Check if the port is already in use
   - Verify all dependencies are installed
   - Check database connection

2. **Evaluator Not Found:**
   - Ensure directory structure follows the convention
   - Check for __init__.py files
   - Verify class inherits from BaseEvaluator

3. **LLM Interface Error:**
   - Check API keys and credentials
   - Verify network connectivity
   - Check for rate limits or API restrictions

   