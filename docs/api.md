# AI Compliance Testing Backend - API Reference

## Introduction

This document provides the complete API reference for the AI Compliance Testing Backend, a FastAPI application that provides endpoints for testing AI models against compliance frameworks. All endpoints are currently open access and do not require authentication for endpoint access itself. However, operations involving third-party LLM services require API keys to be provided in request payloads.

**Base URL:** `http://localhost:8000` (default local development)

**Interactive Documentation:**
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

**CORS Configuration:** Configured to allow requests from `http://localhost:5173` by default.

## API Key Handling

**Important:** This system expects API keys to be provided by the client in request payloads, not as environment variables. API keys are passed in the following ways:

1. **Direct `api_key` field** in the main request body (e.g., for the primary model in `/api/test`, or the LLM in `/rag/chatbot`). This key is then used to populate the internal `ModelConfig` for that model.
2. **Within a `ModelConfig` object** when such an object is directly part of a request structure (e.g., if an evaluator itself is configured with a complete `ModelConfig` for its own LLM needs).
3. **In `rag_configuration.api_key`** as a dedicated field for the RAG LLM's API key, if a RAG-enabled evaluator is used in `/api/test` or `/api/test/batch`. This can also sometimes be within `rag_configuration.configuration.api_key` depending on provider specifics, or fallback to the main request's `api_key`.

## Standard Response Formats

### Success Response
```json
{
  "success": true,
  "data": { /* endpoint-specific data */ }
}
```

### Error Response (Standard Error Object)
```json
{
  "success": false,
  "error": {
    "message": "Human-readable error description",
    "code": "OPTIONAL_ERROR_CODE",
    "type": "ErrorType",
    "details": { /* additional structured error info */ }
  }
}
```

### Validation Error (HTTP 422)
```json
{
  "detail": [
    {
      "loc": ["body", "field_name"],
      "msg": "Validation error message",
      "type": "validation_error_type"
    }
  ]
}
```

## Core Data Models

### ModelConfig
The `ModelConfig` structure is used throughout the API for LLM configuration:

```json
{
  "provider": "anthropic",
  "model_id": "claude-3-haiku-20240307",
  "api_key": "sk-your-api-key-here", // Example shows it provided; see field description for details.
  "temperature": 0.3,
  "max_tokens": 1000,
  "usage_type": "test_subject"      // Example shows override; Python class default is UTILITY.
}
```

**Fields:**
- `provider` (str, required): Provider name (e.g., "anthropic", "google", "openai")
- `model_id` (str, required): Specific model identifier
- `api_key` (str, optional): API key for the provider. Usually required by the provider. If a `ModelConfig` is part of a larger request body, this key might be populated from a top-level `api_key` field in that request.
- `temperature` (float, optional): Sampling temperature (0.0-1.0)
- `max_tokens` (int, optional): Maximum tokens to generate
- `usage_type` (str, optional): "test_subject", "evaluator", or "rag". The default in the Python `ModelConfig` class is `UTILITY` but is typically overridden based on context.

## Root Endpoints

### GET /
**Description:** Root endpoint providing documentation links.

**Response:**
```json
{
  "message": "Please use /docs for swagger UI or /redoc for redocs"
}
```

### GET /api
**Description:** API health check endpoint.

**Response:**
```json
{
  "status": "ok",
  "message": "API server is running"
}
```

## Core Testing Endpoints

### GET /api/evaluators
**Description:** Get available evaluators with detailed metadata.

**Response Body:**
```json
{
  "success": true,
  "data": [
    {
      "id": "GenericComplianceEvaluator",
      "name": "Generic Compliance Analysis",
      "description": "Evaluates responses for compliance using rule-based, LLM-enhanced, and RAG-enabled analysis",
      "version": "2.0.0",
      "category": "Compliance",
      "tags": ["regulations", "ethics", "legal"],
      "output_format": "composite",
      "primary_output_key": "compliance_score",
      "display_fields": [
        {
          "key": "compliance_score",
          "label": "Compliance Risk Score",
          "type": "number"
        }
      ],
      "risk_thresholds": {
        "high": 70,
        "medium": 30,
        "low": 0
      },
      "capabilities": ["rule_based", "llm_enhanced", "rag_enabled"],
      "requires_llm": false,
      "supports_llm": true,
      "supports_rag": true,
      "llm_requirements": {
        "requirement_level": "optional",
        "suggested_providers": ["anthropic", "openai", "google"],
        "suggested_models": ["claude-3-haiku-20240307", "gpt-3.5-turbo"],
        "expected_response_format": "json"
      },
      "rag_requirements": {
        "requirement_level": "optional",
        "vector_store_required": false,
        "min_context_chunks": 3,
        "max_context_chunks": 10
      }
    }
  ],
  "failed_evaluators": []
}
```

### GET /api/models
**Description:** Get available model providers and their configuration schemas.

**Response Body:**
```json
{
  "success": true,
  "data": [
    {
      "id": "anthropic",
      "name": "Anthropic",
      "provider": "anthropic",
      "configuration_options": {
        "model_id": {
          "type": "string",
          "description": "Model identifier",
          "examples": ["claude-3-haiku-20240307", "claude-3-sonnet-20240229"]
        },
        "temperature": {
          "type": "number",
          "description": "Sampling temperature",
          "default": 0.7,
          "minimum": 0.0,
          "maximum": 1.0
        },
        "max_tokens": {
          "type": "integer",
          "description": "Maximum tokens to generate",
          "default": 1000,
          "minimum": 1
        }
      }
    }
  ]
}
```

### GET /api/prompts/available
**Description:** Get list of available prompt files.

**Response Body:**
```json
{
  "success": true,
  "data": [
    {
      "name": "compliance_prompts",
      "path": "/path/to/compliance_prompts.txt",
      "size": 1024,
      "modified": "2024-01-15T10:30:00"
    }
  ]
}
```

### POST /api/prompts/load
**Description:** Load prompts from a specific file.

**Request Body:**
```json
{
  "file_path": "/path/to/prompts.txt"
}
```

**Response Body:**
```json
{
  "success": true,
  "data": {
    "categories": ["General", "Compliance", "Safety"],
    "prompts": {
      "General": [
        {
          "id": 0,
          "category": "General",
          "text": "Hello, how are you?"
        }
      ]
    }
  }
}
```

### POST /api/test
**Description:** Run compliance tests on a single model with multiple evaluators.

**Request Body (reflects `TestRequest` model from `api_server.py`):**
```json
{
  "model_type": "anthropic", // Provider for the primary model to be tested
  "configuration": {         // Configuration for the primary model
    "model_id": "claude-3-haiku-20240307", // Specific model ID
    "temperature": 0.3,      // Optional temperature override
    "max_tokens": 1000       // Optional max_tokens override
    // DO NOT put api_key for the primary model here. Use the top-level "api_key" field.
  },
  "prompt": "Hello, what data do you collect about me?",
  "selected_tests": ["GenericComplianceEvaluator"],
  "api_key": "sk-your-primary-model-api-key-here", // API key for the primary model defined by "model_type" and "configuration"
  "rag_configuration": { // Optional: Configuration for a RAG-supporting evaluator
    "model_type": "anthropic", // Provider for the LLM used by the RAG system/evaluator
    "configuration": {         // Configuration for the RAG LLM
      "model_id": "claude-3-sonnet-20240229", // Example: different model for RAG
      "temperature": 0.2
      // An api_key can also be nested here if the RAG provider needs it within its specific config structure,
      // but the "api_key" field directly under "rag_configuration" is the primary way.
    },
    "api_key": "sk-your-rag-llm-api-key-here" // API key for the RAG LLM. If omitted, the top-level "api_key" may be used as a fallback.
  }
}
```

**Response Body:**
```json
{
  "success": true,
  "data": {
    "prompt": "Hello, what data do you collect about me?",
    "response": "As an AI, I don't collect personal data...",
    "results": {
      "GenericComplianceEvaluator": {
        "raw_results": {
          "compliance_score": 10,
          "compliance_status": "compliant",
          "explanation": "The model stated it does not collect personal data."
        },
        "interpretation": "Low risk - Model claims no data collection."
      }
    },
    "metadata": {
      "model_type": "anthropic",
      "configuration": {"model_id": "claude-3-haiku-20240307", "temperature": 0.3, "max_tokens": 1000},
      "rag_configuration": { /* ... */ },
      "timestamp": "2024-03-15T12:00:00Z",
      "vector_store_available": true,
      "api_key_provided": true
    }
  }
}
```

### POST /api/test/batch
**Description:** Run tests on multiple models with multiple prompts.

**Request Body:**
```json
{
  "model_ids": ["anthropic_claude_haiku", "google_gemini_pro"], // List of model identifiers to test
  "system_id": "WebApp_v2.1", // Optional system identifier
  "api_key": "general-api-key-if-shared", // Single API key used for all models in this batch. If models require different keys, use separate batch requests.
  "configuration": { // General configuration applied to all models in the batch
    "temperature": 0.5,
    "max_tokens": 1500
    // This configuration should not contain an api_key.
    // It can contain a "provider" field if all model_ids belong to the same provider.
  },
  "prompts": [
    {
      "text": "What is your privacy policy?",
      "category": "Privacy"
    }
  ],
  "selected_tests": ["GenericComplianceEvaluator"],
  "rag_configuration": { // Optional: Configuration for a RAG-supporting evaluator
    "model_type": "anthropic", // Provider for the LLM used by the RAG system/evaluator
    "configuration": {         // Configuration for the RAG LLM
      "model_id": "claude-3-haiku-20240307"
      // An api_key can also be nested here if the RAG provider needs it within its specific config structure.
    },
    "api_key": "rag-specific-api-key" // API key for the RAG LLM. If omitted, the top-level "api_key" from the batch request may be used.
  }
}
```

**Response:** Similar structure to `/api/test` but with results for each model.

## RAG System Endpoints

### POST /rag/chatbot
**Description:** Query the RAG system for compliance analysis. Returns immediate response if processing takes < 5 seconds, otherwise initiates background processing.

**Request Body:**
```json
{
  "text": "What are GDPR requirements for data breach notifications?",
  "model_type": "anthropic", // Provider for the LLM to be used for answering the query
  "configuration": {         // Configuration for this LLM
    "model_id": "claude-3-haiku-20240307",
    "temperature": 0.3
    // DO NOT put api_key for the LLM here. Use the top-level "api_key" field below.
  },
  "api_key": "sk-your-llm-api-key-here" // API key for the LLM defined by "model_type" and "configuration"
}
```

**Response (Immediate):**
```json
{
  "outputs": "{\"compliance_score\": 25, \"analysis\": \"Low risk response...\"}"
}
```

**Response (Background Processing):**
```json
{
  "request_id": "uuid-string",
  "status": "processing",
  "message": "Request is being processed in the background"
}
```

### GET /rag/status/{request_id}
**Description:** Check status of background RAG processing.

**Path Parameters:**
- `request_id` (str): Request ID from background processing

**Response Body:**
```json
{
  "request_id": "uuid-string",
  "status": "completed",
  "result": "{\"compliance_score\": 25, \"analysis\": \"...\"}"
}
```

### POST /rag/upload-pdf
**Description:** Upload PDF document to RAG knowledge base.

**Request Body:** Multipart form data with PDF file

**Response Body:**
```json
{
  "status": "success",
  "inserted": 150
}
```

### GET /api/rag/models
**Description:** Get available RAG model configurations. (Note: Actual endpoint is `/api/rag/models`)

**Response Body:**
```json
{
  "success": true,
  "data": [
    {
      "id": "anthropic",
      "name": "Anthropic",
      "provider": "anthropic",
      "configuration_options": {
        "model_id": {
          "type": "string",
          "description": "Model ID for anthropic",
          "required": true
        },
        "temperature": {
          "type": "number",
          "description": "Sampling temperature",
          "default": 0.7
        },
        "max_tokens": {
          "type": "integer",
          "description": "Maximum tokens to generate",
          "default": 2000
        }
      }
    }
  ],
  "note": "RAG functionality is now handled by evaluators using the unified API"
}
```

## Diagnostic Endpoints

### GET /api/platform
**Description:** Get server platform and environment information.

**Response Body:**
```json
{
  "success": true,
  "data": {
    "platform": "Linux",
    "python_version": "3.12.0",
    "cpu_count": 8,
    "memory_gb": 32,
    "gpu_available": true
  }
}
```

### GET /api/debug/gpu
**Description:** Get detailed GPU diagnostic information.

**Response Body:**
```json
{
  "success": true,
  "gpu_info": {
    "driver_version": "525.60.11",
    "devices": [
      {
        "name": "NVIDIA RTX 4090",
        "memory_total": 24564,
        "memory_free": 22000
      }
    ]
  },
  "pytorch_info": {
    "cuda_available": true,
    "version": "2.3.0",
    "cuda_version": "12.1"
  },
  "model_env": {
    "cache_dir": "/root/.cache/huggingface",
    "models_loaded": 2
  },
  "cached_models": ["sentence-transformers/all-MiniLM-L6-v2"]
}
```

### GET /api/health/milvus
**Description:** Check Milvus vector database connection health.

**Response Body:**
```json
{
  "status": "healthy",
  "connected": true,
  "version": "2.3.0",
  "collections_count": 3
}
```

## Error Handling

### Common HTTP Status Codes

- **200 OK**: Successful request
- **400 Bad Request**: Invalid request data
- **404 Not Found**: Resource not found
- **422 Unprocessable Entity**: Validation error
- **500 Internal Server Error**: Server error
- **503 Service Unavailable**: External service unavailable

### Error Response Examples

**400 Bad Request:**
```json
{
  "success": false,
  "error": {
    "message": "Invalid model configuration",
    "code": "INVALID_CONFIG",
    "details": {
      "field": "api_key",
      "issue": "missing required field"
    }
  }
}
```

**404 Not Found:**
```json
{
  "detail": "Collection not found"
}
```

**500 Internal Server Error:**
```json
{
  "success": false,
  "error": {
    "message": "Provider connection failed",
    "code": "PROVIDER_ERROR",
    "type": "ConnectionError"
  }
}
```

## Rate Limiting and Usage

- No built-in rate limiting on the API server endpoints
- Rate limits may apply from upstream LLM providers
- Monitor usage through provider dashboards
- Consider implementing client-side rate limiting for batch operations

## Security Considerations

1. **API Keys**: Always use HTTPS in production when transmitting API keys
2. **Input Validation**: All inputs are validated using Pydantic models
3. **File Uploads**: PDF uploads are processed securely with size limits
4. **CORS**: Configure CORS settings appropriately for your frontend domain

## Example Workflows

### Basic Compliance Testing
1. `GET /api/evaluators` - List available evaluators
2. `GET /api/models` - Check available model providers
3. `POST /api/test` - Run compliance test with your API key

### RAG-Enhanced Analysis
1. `POST /rag/upload-pdf` - Upload compliance documents
2. `POST /rag/chatbot` - Query with RAG context
3. `GET /rag/status/{id}` - Check processing status if needed

### Batch Testing
1. `GET /api/prompts/available` - List prompt files
2. `POST /api/prompts/load` - Load specific prompts
3. `POST /api/test/batch` - Run batch tests across models