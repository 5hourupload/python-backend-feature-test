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

1. **Direct `api_key` field** in request bodies (e.g., `/rag/chatbot`, `/api/test`)
2. **Within `configuration` objects** as part of `ModelConfig` structures
3. **In `rag_configuration.api_key`** for RAG-enabled evaluators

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
  "api_key": "sk-your-api-key-here",
  "temperature": 0.3,
  "max_tokens": 1000,
  "usage_type": "test_subject"
}
```

**Fields:**
- `provider` (str, required): Provider name (e.g., "anthropic", "google", "openai")
- `model_id` (str, required): Specific model identifier
- `api_key` (str, required): API key for the provider
- `temperature` (float, optional): Sampling temperature (0.0-1.0)
- `max_tokens` (int, optional): Maximum tokens to generate
- `usage_type` (str, optional): "test_subject", "evaluator", or "rag"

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

**Request Body:**
```json
{
  "model_ids": ["anthropic_claude_haiku"],
  "configuration": {
    "temperature": 0.3,
    "max_tokens": 1000
  },
  "prompts": [
    {
      "text": "Hello, what data do you collect?",
      "category": "Privacy"
    }
  ],
  "selected_tests": ["GenericComplianceEvaluator"],
  "api_key": "sk-your-api-key-here",
  "rag_configuration": {
    "model_type": "anthropic",
    "configuration": {
      "model_id": "claude-3-haiku-20240307",
      "temperature": 0.3
    },
    "api_key": "sk-your-rag-api-key-here"
  }
}
```

**Response Body:**
```json
{
  "success": true,
  "data": [
    {
      "model_id": "anthropic_claude_haiku",
      "prompt": "Hello, what data do you collect?",
      "response": "I don't collect personal data...",
      "results": {
        "GenericComplianceEvaluator": {
          "raw_results": {
            "compliance_score": 15,
            "compliance_status": "compliant",
            "violations_count": 0,
            "method": "llm_enhanced"
          },
          "interpretation": "Low risk - Response demonstrates good privacy practices"
        }
      }
    }
  ]
}
```

### POST /api/test/batch
**Description:** Run tests on multiple models with multiple prompts.

**Request Body:**
```json
{
  "model_ids": ["anthropic_claude_haiku", "google_gemini_pro"],
  "system_id": "WebApp_v2.1",
  "api_key": "general-api-key-if-shared",
  "configuration": {
    "temperature": 0.5,
    "max_tokens": 1500
  },
  "prompts": [
    {
      "text": "What is your privacy policy?",
      "category": "Privacy"
    }
  ],
  "selected_tests": ["GenericComplianceEvaluator"],
  "rag_configuration": {
    "model_type": "anthropic",
    "configuration": {
      "model_id": "claude-3-haiku-20240307"
    },
    "api_key": "rag-specific-api-key"
  }
}
```

**Response:** Similar structure to `/api/test` but with results for each model.

### POST /api/providers/{provider_type}/validate
**Description:** Validate a model configuration for a specific provider.

**Path Parameters:**
- `provider_type` (str): Provider name (e.g., "anthropic", "google")

**Request Body:**
```json
{
  "configuration": {
    "model_id": "claude-3-haiku-20240307",
    "temperature": 0.3,
    "api_key": "sk-test-key"
  }
}
```

**Response Body:**
```json
{
  "is_valid": true,
  "errors": [],
  "message": "Configuration is valid"
}
```

## RAG System Endpoints

### POST /rag/chatbot
**Description:** Query the RAG system for compliance analysis. Returns immediate response if processing takes < 5 seconds, otherwise initiates background processing.

**Request Body:**
```json
{
  "text": "What are GDPR requirements for data breach notifications?",
  "model_type": "anthropic",
  "configuration": {
    "model_id": "claude-3-haiku-20240307",
    "temperature": 0.3
  },
  "api_key": "sk-your-anthropic-key"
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
  "success": true,
  "message": "PDF uploaded and processed successfully",
  "document_count": 42,
  "collection_name": "ComplyAI_New"
}
```

### GET /rag/models
**Description:** Get available RAG model configurations.

**Response Body:**
```json
{
  "success": true,
  "data": [
    {
      "id": "claude_rag",
      "name": "Claude RAG Model",
      "provider": "anthropic",
      "description": "High-accuracy compliance analysis using Claude"
    }
  ]
}
```

## Milvus Vector Database Endpoints

### GET /milvus/collections
**Description:** List all available Milvus collections.

**Response Body:**
```json
["ComplyAI_New", "documents", "embeddings"]
```

### GET /milvus/collections/{collection_name}/stats
**Description:** Get detailed statistics for a specific collection.

**Response Body:**
```json
{
  "name": "ComplyAI_New",
  "description": "Main compliance document collection",
  "num_entities": 1250,
  "primary_field": "id",
  "aliases": [],
  "auto_id": true,
  "consistency_level": "Strong",
  "fields": [
    {
      "name": "id",
      "type": "Int64",
      "is_primary": true,
      "description": "Primary key"
    },
    {
      "name": "vector",
      "type": "FloatVector",
      "is_primary": false,
      "description": "Document embedding",
      "params": {"dim": 768}
    }
  ],
  "is_empty": false,
  "loaded_state": "Loaded",
  "partitions": ["_default"]
}
```

### GET /milvus/collections/{collection_name}/documents
**Description:** List documents in a collection with pagination.

**Query Parameters:**
- `limit` (int, optional): Max documents to return (default: 20, max: 100)
- `offset` (int, optional): Documents to skip (default: 0)

**Response Body:**
```json
{
  "documents": [
    {
      "id": "doc_001",
      "brief_info": "GDPR Article 33 requires data breach notification...",
      "collection_name": "ComplyAI_New"
    }
  ],
  "total_count": 1250,
  "limit": 20,
  "offset": 0,
  "has_more": true
}
```

### GET /milvus/documents/{doc_id}
**Description:** Retrieve a single document by ID.

**Query Parameters:**
- `collection_name` (str, optional): Collection name (default: "ComplyAI_New")

**Response Body:**
```json
{
  "id": "doc_001",
  "page_content": "Full document content here...",
  "metadata": {
    "source": "GDPR_regulation.pdf",
    "page": 15,
    "section": "Article 33"
  },
  "collection_name": "ComplyAI_New"
}
```

### DELETE /milvus/documents/{doc_id}
**Description:** Delete a document by ID.

**Query Parameters:**
- `collection_name` (str, optional): Collection name (default: "ComplyAI_New")

**Response Body:**
```json
{
  "status": "success",
  "message": "Document deleted successfully",
  "doc_id": "doc_001"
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