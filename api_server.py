# api_server.py
import asyncio
import os
import time
import traceback

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from pathlib import Path
import sys
import fitz  # PyMuPDF
import re
from datetime import datetime
import logging

from framework.rag_backend.models.claude_models import generate_compliance_output

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

project_root = Path(__file__).parent
sys.path.append(str(project_root))

from framework.core.registry import Registry
from framework.utils.prompts import load_prompts, PromptCollection

# Import the embedding and output generation functions
# Comment these out initially to create the collection
encode_embeddings = generate_output = None
from framework.rag_backend.models.llm_models import encode_embeddings, generate_output

# Conditional preloading
try:
    from framework.rag_backend.models.llm_models import preload_model_in_background
except ImportError:
    preload_model_in_background = None

# Preload the model when the server starts IF we're not using Claude
USE_CLAUDE_MODEL = os.getenv("USE_CLAUDE_MODEL", "false").lower() == "true"

if not USE_CLAUDE_MODEL and preload_model_in_background:
    try:
        preload_model_in_background()
    except Exception as e:
        logger.warning(f"Could not preload HuggingFace model: {e}")


# Import Milvus components
from pymilvus import FieldSchema, CollectionSchema, DataType, connections, Collection, utility

# Connect to Milvus
try:
    connections.connect("default", host="localhost", port="19530")
    logger.info("Connected to Milvus server")
except Exception as e:
    logger.error(f"Failed to connect to Milvus: {e}")

# Constants for RAG
COLLECTION_NAME = "ComplyAI2"
EMBEDDING_DIM = 768

# Initialize the Milvus collection
try:
    # Create fields
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=600),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
    ]

    # Create schema
    schema = CollectionSchema(fields=fields, description="Compliance evaluation collection")

    # Create collection
    milvus_collection = Collection(
        name=COLLECTION_NAME,
        schema=schema,
        using="default",
        shards_num=2
    )
    logger.info(f"Connected to collection: {COLLECTION_NAME}")
except Exception as e:
    logger.error(f"Failed to initialize Milvus collection: {e}")
    milvus_collection = None


# Simple text splitter function (no LangChain dependency)
def split_text(text, chunk_size=500, chunk_overlap=20):
    """Split text into chunks of specified size with overlap."""
    # Clean and normalize text
    text = re.sub(r'\s+', ' ', text).strip()

    # Initialize chunks
    chunks = []

    # Split text into chunks
    for i in range(0, len(text), chunk_size - chunk_overlap):
        chunk = text[i:i + chunk_size]
        if chunk:
            chunks.append(chunk)

    # Create simple document objects
    docs = [{"page_content": chunk} for chunk in chunks]
    return docs


# Create the FastAPI app
app = FastAPI()

# CORS configuration allowing React + Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite's default port
    allow_credentials=False,  # Change this to False
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize framework
Registry.discover_evaluators()
Registry.discover_llm_interfaces()

# Add RAG-specific router
rag_router = APIRouter(prefix="/rag", tags=["rag"])


# Define RAG-specific models
class Query(BaseModel):
    text: str


# RAG endpoints
import concurrent.futures

# Create a thread pool executor
_thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)


@rag_router.post("/chatbot")
async def chatbot(query: Query):
    try:
        logger.info(f"Received query: {query.dict()}")
        query_text = query.text

        # Check if embedding function is available
        if encode_embeddings is None:
            raise HTTPException(status_code=500, detail="LLM models not imported")

        # Run embedding generation in a thread pool to not block
        start_time = time.time()
        loop = asyncio.get_event_loop()
        query_embeddings = await loop.run_in_executor(_thread_pool, encode_embeddings, query_text)
        query_embeddings_list = query_embeddings.tolist()
        logger.info(f"Embedding generation took {time.time() - start_time:.2f} seconds")

        # Load collection before searching
        start_time = time.time()
        await loop.run_in_executor(_thread_pool, lambda: milvus_collection.load())
        logger.info(f"Collection loading took {time.time() - start_time:.2f} seconds")

        # Search for relevant documents
        start_time = time.time()
        search_params = {"metric_type": "L2", "params": {"nprobe": 10}}

        def _do_search():
            return milvus_collection.search(
                data=[query_embeddings_list],
                anns_field="vector",
                param=search_params,
                limit=5,
                output_fields=["metadata"]
            )

        results = await loop.run_in_executor(_thread_pool, _do_search)
        logger.info(f"Vector search took {time.time() - start_time:.2f} seconds")

        # Extract matched text chunks
        retrieved_text = [hit.entity.get("metadata") for hits in results for hit in hits]
        logger.info(f"Retrieved {len(retrieved_text)} text chunks")

        # Generate output using retrieved text in a separate thread
        start_time = time.time()
        if USE_CLAUDE_MODEL:
            output = await loop.run_in_executor(_thread_pool, generate_compliance_output, retrieved_text, query_text)
        else:
            output = await loop.run_in_executor(_thread_pool, generate_output, retrieved_text, query_text)
        logger.info(f"Text generation took {time.time() - start_time:.2f} seconds")

        # Log full output
        logger.info(f"Complete RAG output: {output}")

        return {"outputs": output}

    except Exception as e:
        logger.error(f"Error in chatbot endpoint: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


@rag_router.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        pdf_content = await file.read()
        pdf = fitz.open(stream=pdf_content, filetype="pdf")

        extracted_text = ""
        for page in pdf:
            extracted_text += page.get_text()

        # Split text into chunks
        docs = split_text(extracted_text)
        logger.info(f"Split document into {len(docs)} chunks")

        # Check if embedding function is available
        if encode_embeddings is None:
            raise HTTPException(status_code=500, detail="LLM models not imported")

        # Generate embeddings
        embeddings = [encode_embeddings(doc["page_content"]).tolist() for doc in docs]
        ids = [int(i) for i in range(len(docs))]
        texts = [doc["page_content"] for doc in docs]

        # Insert into Milvus
        entities = [ids, texts, embeddings]
        insert_result = milvus_collection.insert(entities)
        logger.info(f"Inserted {len(ids)} chunks into Milvus")

        # Create index if needed
        if not milvus_collection.has_index():
            milvus_collection.create_index(
                field_name="vector",
                index_params={
                    "index_type": "IVF_FLAT",
                    "metric_type": "L2",
                    "params": {"nlist": 128}
                }
            )

        return {"status": "success", "inserted": len(ids)}

    except Exception as e:
        logger.error(f"Error uploading PDF: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# Add RAG router to the app
app.include_router(rag_router)


# Original API server code

class TestRequest(BaseModel):
    model_type: str
    configuration: Dict[str, Any]
    prompt: str
    selected_tests: List[str]

    model_config = {
        'protected_namespaces': ()
    }


class PromptLoadRequest(BaseModel):
    file_path: str


@app.get("/api/evaluators")
async def get_evaluators():
    """Get available evaluators with metadata"""
    evaluators = Registry.list_evaluators()
    evaluator_info = []
    failed_evaluators = []

    for name in evaluators:
        try:
            evaluator = Registry.get_evaluator(name)
            metadata = evaluator.get_metadata()
            evaluator_info.append({
                "id": name,
                "name": metadata.name,
                "description": metadata.description,
                "version": metadata.version,
                "category": metadata.category,
                "tags": metadata.tags,
                # Add new metadata fields
                "output_format": getattr(metadata, "output_format", "default"),
                "primary_output_key": getattr(metadata, "primary_output_key", "score"),
                "display_fields": getattr(metadata, "display_fields", []),
                "risk_thresholds": getattr(metadata, "risk_thresholds",
                                           {"high": 50, "medium": 20, "low": 0})
            })
        except Exception as e:
            failed_evaluators.append({
                "id": name,
                "error": str(e)
            })
            print(f"Warning: Failed to get metadata for evaluator {name}: {e}")

    return {
        "success": True,
        "data": evaluator_info,
        "failed_evaluators": failed_evaluators
    }


@app.get("/api/models")
async def get_models():
    """Get available models with configuration options"""
    models = Registry.list_llms()
    model_info = []

    for model_name in models:
        model_class = Registry._llm_interfaces[model_name]
        model_info.append({
            "id": model_name,
            "name": model_class.get_name(),
            "configuration_options": model_class.get_configuration_schema()
        })

    return {
        "success": True,
        "data": model_info
    }


@app.post("/api/prompts/load")
async def load_prompts_file(request: PromptLoadRequest):
    """Load prompts from file"""
    try:
        prompts = load_prompts(request.file_path)
        categories = prompts.get_categories()
        prompt_data = {}

        for category in categories:
            category_prompts = prompts.get_prompts([category])
            prompt_data[category] = [
                {
                    "id": i,
                    "category": category,
                    "text": p.text
                }
                for i, p in enumerate(category_prompts)
            ]

        return {
            "success": True,
            "data": {
                "categories": categories,
                "prompts": prompt_data
            }
        }
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail={"success": False, "error": str(e)}
        )


@app.post("/api/test")
async def run_test(request: TestRequest):
    """Run tests on a prompt"""
    try:
        llm = Registry.get_llm(request.model_type)

        for key, value in request.configuration.items():
            setattr(llm, key, value)

        response = llm.generate_response(request.prompt)
        results = {}

        for test_name in request.selected_tests:
            evaluator = Registry.get_evaluator(test_name)
            evaluation = evaluator.evaluate(response)
            interpretation = evaluator.interpret(evaluation)

            results[test_name] = {
                "raw_results": evaluation,
                "interpretation": interpretation,
                "summary": {
                    "score": evaluation.get("agency_score", 0) if "agency_score" in evaluation else None,
                    "risk_level": "High" if evaluation.get("agency_score", 0) > 50 else
                    "Medium" if evaluation.get("agency_score", 0) > 20 else "Low",
                    "key_findings": interpretation.split(". ")[:3]
                }
            }

        return {
            "success": True,
            "data": {
                "prompt": request.prompt,
                "response": response,
                "results": results,
                "metadata": {
                    "model_type": request.model_type,
                    "configuration": request.configuration,
                    "timestamp": datetime.now().isoformat()
                }
            }
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail={
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__
            }
        )


@app.get("/")
def root_api():
    logger.info("root api called")
    return {"message": "please use /docs for swagger ui or /redoc for redocs"}


# # Import the preload function
# from framework.rag_backend.models.llm_models import preload_model_in_background
#
# # Preload the model when the server starts
# try:
#     preload_model_in_background()
# except ImportError:
#     logger.warning("Could not import preload_model_in_background function - model will be loaded on first request")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, workers=2)
