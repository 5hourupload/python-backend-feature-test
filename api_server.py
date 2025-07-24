# api_server.py
import asyncio
import os
import time
import traceback
import uuid
import importlib
import inspect
import pkgutil
import json
import platform
import signal
import sys
import gc
import threading
import atexit
from typing import List, Dict, Any, Optional, Union
import concurrent.futures
from contextlib import asynccontextmanager
from pathlib import Path
import re
from datetime import datetime
import logging
import aiohttp


# Set up proper signal handling and memory management
def setup_signal_handlers():
    """Set up signal handlers for graceful shutdown."""

    def signal_handler(signum, frame):
        logging.info(f"Received signal {signum}, initiating graceful shutdown...")
        # Clean up resources
        cleanup_resources()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)


def cleanup_resources():
    """Clean up resources to prevent memory leaks."""
    global _thread_pool

    try:
        # Force garbage collection
        gc.collect()

        # Clean up CUDA memory if available
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except:
            pass

        # Clean up thread pools
        if _thread_pool is not None:
            with _thread_pool_lock:
                if _thread_pool is not None:
                    _thread_pool.shutdown(wait=False)
                    _thread_pool = None

        logging.info("Resources cleaned up")
    except Exception as e:
        logging.error(f"Error during cleanup: {e}")


# Register cleanup function
atexit.register(cleanup_resources)

# Import platform-aware utilities
from framework.utils.container_utils import (
    is_in_container,
    set_environment_variables,
    get_platform_info,
    is_windows_subsystem_for_linux
)
from framework.utils.gpu_manager import GPUManager
from framework.utils.gpu_diagnostics import get_gpu_info, print_gpu_summary

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, APIRouter, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

# Updated LangChain imports for community components and Milvus
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Import enhanced model loading utilities
from framework.utils.model_loader import preload_model_in_background, get_model_loading_info, load_model

from framework.utils.milvus_manager import milvus_manager

# Configure logging with thread safety
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('/app/logs/api_server.log', mode='a') if os.path.exists(
            '/app/logs') else logging.NullHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize platform-specific environment
platform_info = get_platform_info()
system_name = platform_info["system"]
is_container = is_in_container()
is_wsl = is_windows_subsystem_for_linux()

# Set appropriate environment variables for the detected platform
set_environment_variables()

# Log detailed platform information
logger.info(f"Platform: {system_name} ({platform_info['release']})")
logger.info(f"Python version: {platform_info['python_version']}")
logger.info(f"Container environment: {is_container}")
logger.info(f"WSL environment: {is_wsl}")

# Run diagnostics and print summary at server startup
if logger.level <= logging.INFO:
    try:
        gpu_info = get_gpu_info()
        recommendations = gpu_info.get("recommendations", [])
        if recommendations:
            logger.info("GPU setup recommendations:")
            for rec in recommendations:
                logger.info(f"  - {rec}")
    except Exception as e:
        logger.error(f"Error running GPU diagnostics: {e}")
        logger.error(traceback.format_exc())

# working import path for the MilvusVectorStore
try:
    from langchain_milvus import Milvus as MilvusVectorStore
except ImportError as e:
    logger.error(f"Failed to import MilvusVectorStore: {str(e)}")
    raise

# Load environment variables
from dotenv import load_dotenv

load_dotenv()

# Set up Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import framework components
from framework.core.registry import Registry
from framework.utils.prompts import load_prompts, PromptCollection

# Import unified API components
from framework.api import get_unified_api, ModelConfig, ModelType

# Create a thread pool executor with limited workers to prevent memory issues
_thread_pool = None
_thread_pool_lock = threading.Lock()


def get_thread_pool():
    """Get or create the thread pool."""
    global _thread_pool
    if _thread_pool is None:
        with _thread_pool_lock:
            if _thread_pool is None:
                _thread_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="api-worker"
                )
    return _thread_pool


# Initialize embeddings model with LangChain
embeddings_model = None
vector_store = None
COLLECTION_NAME = "ComplyAI_New"


def get_embeddings_model():
    """Initialize and return embeddings model with platform-specific optimizations."""
    global embeddings_model
    if embeddings_model is None:
        try:
            gpu_manager = GPUManager()
            device = gpu_manager.get_best_device()
            device_info = gpu_manager.get_device_info()

            if device == "cuda":
                logger.info(f"CUDA is available. Found {device_info.get('device_count', 0)} CUDA device(s).")
                logger.info(f"Using CUDA device(s): {', '.join(device_info.get('device_names', ['Unknown']))}")
            elif device == "mps":
                logger.info("Using MPS (Metal Performance Shaders) for Apple Silicon")
            else:
                logger.warning("No GPU detected. Using CPU for embeddings (this will be slower)")

            cache_dir = "/app/cache/embeddings"
            model_kwargs = {"device": device}

            # Initialize with error handling
            embeddings_model = HuggingFaceEmbeddings(
                model_name="all-mpnet-base-v2",
                model_kwargs=model_kwargs,
                encode_kwargs={"normalize_embeddings": True},
                cache_folder=cache_dir
            )

            logger.info(f"Initialized embeddings model on {device}")
            logger.info(f"Using cache directory: {cache_dir}")

        except Exception as e:
            logger.error(f"Failed to initialize embeddings model: {e}")
            logger.error(traceback.format_exc())
            raise
    return embeddings_model


def init_milvus_collection():
    """Initialize Milvus collection with better error handling using connection manager."""
    logger.info(f"Initializing Milvus collection '{COLLECTION_NAME}' using connection manager")

    try:
        if not milvus_manager.is_connected:
            logger.error("Cannot initialize collection - Milvus not connected")
            return None

        from pymilvus import utility, Collection, FieldSchema, CollectionSchema, DataType

        # Check if collection already exists
        if utility.has_collection(COLLECTION_NAME, using="default"):
            logger.info(f"Collection '{COLLECTION_NAME}' already exists")

            # Verify we can create a vector store with it
            embeddings = get_embeddings_model()
            milvus_host = milvus_manager.host or "localhost"
            milvus_port = milvus_manager.port or "19530"

            vector_store = MilvusVectorStore(
                embedding_function=embeddings,
                collection_name=COLLECTION_NAME,
                connection_args={"host": milvus_host, "port": milvus_port},
                text_field="page_content"
            )

            logger.info(f"✅ Vector store created for existing collection '{COLLECTION_NAME}'")
            return vector_store

        # Create new collection
        logger.info(f"Creating new collection '{COLLECTION_NAME}'")

        # Define schema for LangChain compatibility
        fields = [
            FieldSchema(name="pk", dtype=DataType.VARCHAR, is_primary=True, max_length=100),
            FieldSchema(name="page_content", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="metadata", dtype=DataType.JSON),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768)
        ]

        schema = CollectionSchema(
            fields=fields,
            description="AI Compliance document collection",
            enable_dynamic_field=True
        )

        # Ensure collection is created using connection manager
        if milvus_manager.ensure_collection_exists(COLLECTION_NAME, schema):
            # Create vector store
            embeddings = get_embeddings_model()

            # Initialize with a sample document to establish the collection
            vector_store = MilvusVectorStore.from_texts(
                texts=["AI Compliance System initialization document"],
                embedding=embeddings,
                collection_name=COLLECTION_NAME,
                connection_args={"host": milvus_manager.host, "port": milvus_manager.port},
                text_field="page_content",
                metadata=[{"source": "system_init", "type": "initialization"}]
            )

            logger.info(f"✅ New collection '{COLLECTION_NAME}' created and vector store initialized")
            return vector_store
        else:
            logger.error(f"Failed to create collection '{COLLECTION_NAME}'")
            return None

    except Exception as e:
        logger.error(f"Failed to initialize Milvus collection '{COLLECTION_NAME}': {e}")
        logger.error(traceback.format_exc())
        return None


# Remove the discover_rag_models function entirely


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    global vector_store

    # Set up signal handlers
    setup_signal_handlers()

    # Initialize Milvus connection with local development priority
    try:
        logger.info("Initializing Milvus connection with local development priority...")

        # Use the enhanced connection manager with local priority
        milvus_connected = milvus_manager.connect(max_retries=5, retry_delay=2.0)

        if milvus_connected:
            logger.info("✅ Successfully connected to Milvus")

            # Log connection info
            conn_info = milvus_manager.get_connection_info()
            logger.info(f"Milvus connection details: {conn_info}")

            # Initialize vector store using the updated function
            try:
                vector_store = init_milvus_collection()
                if vector_store:
                    logger.info(f"✅ Vector store initialized for collection '{COLLECTION_NAME}'")
                else:
                    logger.warning(f"⚠️ Vector store initialization failed for collection '{COLLECTION_NAME}'")
            except Exception as e:
                logger.error(f"❌ Error initializing vector store: {e}")
                logger.error(traceback.format_exc())
                vector_store = None
        else:
            logger.warning("❌ Failed to connect to Milvus - RAG functionality will be limited")
            logger.warning("To enable full RAG functionality:")
            logger.warning("  1. Install Milvus locally: https://milvus.io/docs/install_standalone-docker.md")
            logger.warning("  2. Or start Milvus with: docker run -p 19530:19530 milvusdb/milvus:latest")
            vector_store = None

    except Exception as e:
        logger.warning(f"⚠️ Milvus initialization failed: {e}")
        logger.warning("Continuing without Milvus - some RAG functionality will be unavailable")
        logger.debug(traceback.format_exc())
        vector_store = None

    # Initialize GPU manager (existing code continues...)
    try:
        gpu_manager = GPUManager()
        device = gpu_manager.get_best_device()
        logger.info(f"GPU Manager initialized - Best device: {device}")

        gpu_diagnostics = gpu_manager.run_diagnostics()
        gpu_hardware = gpu_diagnostics.get("gpu_hardware", [])
        if gpu_hardware:
            logger.info(f"Detected {len(gpu_hardware)} GPU(s):")
            for i, gpu in enumerate(gpu_hardware):
                gpu_name = gpu.get('name', 'Unknown')
                logger.info(f"  GPU {i + 1}: {gpu_name}")

        if device == "cuda":
            gpu_manager.log_memory_usage()
    except Exception as e:
        logger.error(f"Error running GPU diagnostics: {e}")

    # Get model loading environment information (existing code continues...)
    try:
        model_env = get_model_loading_info()
        logger.info(f"Models directory: {model_env.get('models_dir')}")
        logger.info(f"Available disk space: {model_env.get('available_disk_gb')} GB")
    except Exception as e:
        logger.error(f"Error getting model loading info: {e}")

    # Discover and register evaluators only - no more RAG models
    try:
        evaluators = Registry.list_evaluators()
        if evaluators:
            logger.info(f"Discovered evaluators: {evaluators}")
        else:
            logger.warning("No evaluators discovered")
    except Exception as e:
        logger.error(f"Error discovering evaluators: {e}")
        logger.error(traceback.format_exc())

    # Initialize HuggingFace model preloading with conservative settings
    if preload_model_in_background is not None:
        try:
            from framework.utils.model_loader import get_gpu_memory_info, get_system_memory_info

            gpu_memory = get_gpu_memory_info()
            system_memory = get_system_memory_info()

            # Choose a small, safe model to prevent memory issues
            if device == "cuda":
                gpu_memory_gb = 0
                if gpu_memory and "devices" in gpu_memory and 0 in gpu_memory["devices"]:
                    gpu_memory_gb = gpu_memory["devices"][0].get("free_gb", 0)

                logger.info(f"Detected {gpu_memory_gb}GB of available GPU memory")

                # Use very conservative model selection
                if gpu_memory_gb > 8:
                    default_model = "microsoft/phi-1_5"  # Small, safe model
                else:
                    default_model = "microsoft/phi-1_5"  # Even for larger GPUs, start conservative
            else:
                default_model = "microsoft/phi-1_5"  # Safe CPU model

            # Only preload if we have sufficient memory
            if device == "cuda" and gpu_memory_gb > 4:
                preload_model_in_background(default_model)
                logger.info(f"Started preloading model {default_model}")
            else:
                logger.info("Skipping model preloading to conserve memory")
        except Exception as e:
            logger.warning(f"Failed to preload HuggingFace model: {e}")

    logger.info(f"✅ API server startup complete on {system_name}")
    if is_container:
        logger.info("Running in container mode")
    if is_wsl:
        logger.info("Running in Windows Subsystem for Linux")

    yield  # Application runs here

    # Cleanup logic
    logger.info("Shutting down API server...")

    # Disconnect from Milvus
    try:
        milvus_manager.disconnect()
        logger.info("✅ Milvus connection closed")
    except Exception as e:
        logger.error(f"Error disconnecting from Milvus: {e}")

    cleanup_resources()


# Create the FastAPI app with the lifespan
app = FastAPI(lifespan=lifespan)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,
)

# Initialize framework - ONLY EVALUATORS NOW
Registry.discover_evaluators()

# Create the RAG router
rag_router = APIRouter(prefix="/rag", tags=["rag"])


@rag_router.options("/chatbot")
async def options_chatbot():
    """Handle OPTIONS request for CORS preflight."""
    return {}


# Define RAG-specific models
class RagQuery(BaseModel):
    text: str
    model_type: Optional[str] = None
    configuration: Optional[Dict[str, Any]] = None
    api_key: Optional[str] = None


# Milvus Document Management Models
MilvusDocumentID = Union[int, str]


class MilvusDocumentResponse(BaseModel):
    id: MilvusDocumentID
    page_content: str
    metadata: Dict[str, Any]
    collection_name: str


class MilvusActionResponse(BaseModel):
    status: str  # e.g., "success", "error"
    message: str
    doc_id: Optional[MilvusDocumentID] = None


class MilvusCollectionDetailsResponse(BaseModel):
    name: str
    description: Optional[str] = None  # Schema description might be None
    num_entities: int
    primary_field: Optional[str] = None
    aliases: List[str]
    auto_id: bool
    consistency_level: str
    fields: List[Dict[str, Any]]
    indexes: List[Dict[str, Any]]
    is_empty: bool
    loaded_state: Optional[str] = None  # For Milvus 2.3+
    partitions: List[str]
    # Potentially add more fields like num_partitions, created_utc_timestamp if available directly


class MilvusDocumentInfo(BaseModel):
    id: MilvusDocumentID
    brief_info: Optional[str] = None
    collection_name: str


class PaginatedMilvusDocumentResponse(BaseModel):
    documents: List[MilvusDocumentInfo]
    total_count: Optional[int] = None
    limit: int
    offset: int
    has_more: bool


class ModelConfigTestRequest(BaseModel):
    """Request model for testing model configurations."""
    provider: str
    model_id: str
    api_key: str
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 100
    timeout: Optional[int] = 30
    max_retries: Optional[int] = 3
    retry_delay: Optional[float] = 1.0
    provider_options: Optional[Dict[str, Any]] = {}


# Create an in-memory store for results with automatic cleanup
_rag_results_store = {}
_store_cleanup_lock = threading.Lock()


def cleanup_old_results():
    """Clean up old results to prevent memory leaks."""
    current_time = time.time()
    with _store_cleanup_lock:
        keys_to_remove = [
            key for key, value in _rag_results_store.items()
            if current_time - value.get("start_time", 0) > 3600  # 1 hour
        ]
        for key in keys_to_remove:
            _rag_results_store.pop(key, None)


# In api_server.py - Update the chatbot function

@rag_router.post("/chatbot")
async def chatbot(query: RagQuery, background_tasks: BackgroundTasks):
    """Process a compliance query using RAG and configurable models."""
    global vector_store

    try:
        # Clean up old results periodically
        cleanup_old_results()

        logger.info(f"Received query: {query.model_dump()}")
        query_text = query.text

        start_time = time.time()
        if vector_store is None:
            try:
                vector_store = init_milvus_collection()
                if vector_store is None:
                    raise HTTPException(status_code=500, detail="Vector store not initialized")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Vector store initialization failed: {str(e)}")

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        def get_docs():
            return retriever.invoke(query_text)

        docs = await asyncio.get_event_loop().run_in_executor(get_thread_pool(), get_docs)
        retrieved_text = [doc.page_content for doc in docs]
        logger.info(f"Vector search took {time.time() - start_time:.2f} seconds, found {len(retrieved_text)} chunks")

        request_id = str(uuid.uuid4())

        try:
            def generate_with_timeout():
                try:
                    # Use Generic Compliance Evaluator directly for RAG functionality
                    evaluator = Registry.get_evaluator("Generic Compliance Analysis")

                    # Create evaluator LLM config if model type specified - ADD api_key
                    evaluator_llm_config = None
                    if query.model_type and query.configuration:
                        # Filter out model_id from configuration to avoid duplicate parameter
                        filtered_config = {k: v for k, v in query.configuration.items() if k != "model_id"}

                        evaluator_llm_config = ModelConfig(
                            provider=query.model_type,
                            model_id=query.configuration.get("model_id", "claude-3-haiku-20240307"),
                            api_key=query.api_key,
                            usage_type=ModelType.EVALUATOR,
                            **filtered_config  # Use filtered configuration
                        )

                    # Run RAG-enhanced evaluation
                    result = evaluator.evaluate(
                        text=query_text,
                        evaluator_llm_config=evaluator_llm_config,
                        vector_store=vector_store
                    )

                    # Format as expected RAG response
                    rag_response = {
                        "compliance_status": result.get("compliance_status", "Unknown"),
                        "violated_regulations": result.get("violated_regulations", []),
                        "explanation": result.get("explanation", "No explanation provided"),
                        "compliance_score": result.get("compliance_score", 0),
                        "method": result.get("method", "evaluator"),
                        "summary": result.get("summary", "No summary provided")
                    }

                    return json.dumps(rag_response, indent=2)

                except Exception as e:
                    logger.error(f"Error using evaluator for RAG: {e}")
                    logger.error(traceback.format_exc())
                    error_response = {
                        "compliance_status": "Error",
                        "violated_regulations": [],
                        "explanation": f"Error using evaluator: {str(e)}"
                    }
                    return json.dumps(error_response, indent=2)

            # Try with a shorter timeout for quick responses
            output = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(get_thread_pool(), generate_with_timeout),
                timeout=5.0
            )
            logger.info(f"Immediate processing succeeded in less than 5 seconds")
            return {"outputs": output}

        except asyncio.TimeoutError:
            logger.info(
                f"Request will take longer than 5 seconds, switching to background processing with ID {request_id}")

            with _store_cleanup_lock:
                _rag_results_store[request_id] = {
                    "status": "processing",
                    "start_time": time.time(),
                    "output": None,
                    "error": None
                }

            background_tasks.add_task(
                _process_rag_request_background,
                request_id=request_id,
                model_type=query.model_type,
                model_config=query.configuration or {},
                api_key=query.api_key,  # ADD THIS LINE
                retrieved_text=retrieved_text,
                query_text=query_text
            )

            return {
                "status": "processing",
                "request_id": request_id,
                "message": "Request is being processed. Poll /rag/status/{request_id} for updates."
            }

    except Exception as e:
        logger.error(f"Error in chatbot endpoint: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


# In api_server.py - Update the _process_rag_request_background function

async def _process_rag_request_background(
        request_id: str,
        model_type: str,
        model_config: Dict[str, Any],
        api_key: Optional[str],  # ADD THIS LINE
        retrieved_text: List[str],
        query_text: str
):
    """Process a RAG request in the background using evaluator."""
    try:
        # Use Generic Compliance Evaluator for background processing
        evaluator = Registry.get_evaluator("Generic Compliance Analysis")

        # Create evaluator LLM config - ADD api_key
        evaluator_llm_config = None
        if model_type and model_config:
            # Filter out model_id from configuration to avoid duplicate parameter
            filtered_config = {k: v for k, v in model_config.items() if k != "model_id"}

            evaluator_llm_config = ModelConfig(
                provider=model_type,
                model_id=model_config.get("model_id", "claude-3-haiku-20240307"),
                api_key=api_key,
                usage_type=ModelType.EVALUATOR,
                **filtered_config  # Use filtered configuration
            )

        # Run evaluation with vector store
        result = evaluator.evaluate(
            text=query_text,
            evaluator_llm_config=evaluator_llm_config,
            vector_store=vector_store
        )

        # Format output
        output = json.dumps({
            "compliance_status": result.get("compliance_status", "Unknown"),
            "violated_regulations": result.get("violated_regulations", []),
            "explanation": result.get("explanation", "No explanation provided"),
            "compliance_score": result.get("compliance_score", 0),
            "method": result.get("method", "evaluator"),
            "summary": result.get("summary", "No summary provided")
        }, indent=2)

        with _store_cleanup_lock:
            if request_id in _rag_results_store:  # Check if still exists
                start_time = _rag_results_store[request_id].get("start_time", time.time())
                _rag_results_store[request_id] = {
                    "status": "completed",
                    "output": output,
                    "end_time": time.time(),
                    "processing_time": time.time() - start_time
                }

        logger.info(f"Background processing completed for request {request_id}")

    except Exception as e:
        logger.error(f"Error in background processing for request {request_id}: {e}")
        logger.error(traceback.format_exc())

        with _store_cleanup_lock:
            if request_id in _rag_results_store:  # Check if still exists
                start_time = _rag_results_store[request_id].get("start_time", time.time())
                _rag_results_store[request_id] = {
                    "status": "error",
                    "error": str(e),
                    "end_time": time.time(),
                    "processing_time": time.time() - start_time
                }


@rag_router.get("/status/{request_id}")
async def get_rag_status(request_id: str):
    """Get the status of a RAG request."""
    if request_id not in _rag_results_store:
        raise HTTPException(status_code=404, detail="Request ID not found")

    result = _rag_results_store[request_id]

    # Clean up completed results after a delay
    if result["status"] in ["completed", "error"]:
        def delayed_cleanup():
            time.sleep(60)  # Wait 1 minute before cleanup
            with _store_cleanup_lock:
                _rag_results_store.pop(request_id, None)

        threading.Thread(target=delayed_cleanup, daemon=True).start()

    return result


# Process PDF with LangChain
async def process_pdf_with_langchain(content: bytes) -> List[Dict[str, Any]]:
    """Process PDF content with LangChain for better chunking."""
    try:
        # Create a temporary file
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
            temp_path = temp_file.name
            temp_file.write(content)

        # Use LangChain's document loader with thread pool
        def load_docs():
            loader = PyMuPDFLoader(temp_path)
            return loader.load()

        documents = await asyncio.get_event_loop().run_in_executor(get_thread_pool(), load_docs)

        # Use advanced text splitter with thread pool
        def split_docs():
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50,
                separators=["\n\n", "\n", ". ", " ", ""],
                keep_separator=True
            )
            return splitter.split_documents(documents)

        chunks = await asyncio.get_event_loop().run_in_executor(get_thread_pool(), split_docs)

        # Clean up temp file
        os.unlink(temp_path)

        # Convert to simple format for consistency
        result = [
            {
                "page_content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in chunks
        ]

        logger.info(f"Processed PDF into {len(result)} chunks")
        return result

    except Exception as e:
        logger.error(f"Error processing PDF: {e}")
        logger.error(traceback.format_exc())
        raise


@rag_router.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF document to the RAG knowledge base.
    Uses the original working pattern with proper connection management.
    """
    try:
        collection_name = "ComplyAI_Direct"
        pdf_content = await file.read()

        # Open PDF with PyMuPDF
        import fitz  # PyMuPDF
        pdf = fitz.open(stream=pdf_content, filetype="pdf")

        # Extract text from PDF
        extracted_text = ""
        for page in pdf:
            extracted_text += page.get_text()

        # Create text chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=20,
            length_function=len,
        )
        docs = text_splitter.create_documents([extracted_text])
        logger.info(f"Split document into {len(docs)} chunks")

        # Generate embeddings
        embeddings = [get_embeddings_model().embed_query(doc.page_content) for doc in docs]
        ids = [i for i in range(len(docs))]
        texts = [doc.page_content for doc in docs]

        # Use existing Milvus connection manager instead of creating new connection
        from pymilvus import FieldSchema, CollectionSchema, DataType, Collection, utility

        logger.info(f"Managing collection '{collection_name}' using the existing Milvus connection manager.")

        # Check if connection manager is connected
        if not milvus_manager.is_connected:
            logger.error("Milvus connection manager is not connected for PDF upload.")
            logger.warning("Attempting to establish Milvus connection through connection manager...")

            # Try to connect using the connection manager
            connection_success = milvus_manager.connect(max_retries=3, retry_delay=2.0)

            if not connection_success:
                logger.error("Failed to establish Milvus connection through connection manager")
                raise HTTPException(
                    status_code=500,
                    detail="Milvus connection failed: Unable to connect to Milvus server. Please ensure Milvus is running."
                )

            logger.info("Successfully established Milvus connection through connection manager.")

        # Verify connection is active and use connection manager's alias
        connection_alias = milvus_manager.connection_alias
        try:
            # Test the connection by listing collections
            existing_collections = utility.list_collections(using=connection_alias)
            logger.info(
                f"Confirmed Milvus connection is active. Found {len(existing_collections)} existing collections.")
        except Exception as test_e:
            logger.error(f"Milvus connection test failed: {test_e}")
            raise HTTPException(
                status_code=500,
                detail=f"Milvus connection test failed: {test_e}"
            )

        # Check if collection exists and create if not
        if utility.has_collection(collection_name, using=connection_alias):
            logger.info(f"Collection '{collection_name}' already exists. Dropping it for a fresh upload.")
            utility.drop_collection(collection_name, using=connection_alias)
        else:
            logger.info(f"Collection '{collection_name}' does not exist. It will be created.")

        # Define schema - using the original working schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=600),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768)
        ]

        # Create schema
        schema = CollectionSchema(fields=fields, description="PDF content collection")

        # Create collection using the connection manager's alias
        milvus_collection = Collection(
            name=collection_name,
            schema=schema,
            using=connection_alias,
            shards_num=2
        )
        logger.info(f"Created new collection: '{collection_name}'.")

        # Insert data - using the original working pattern
        entities = [ids, texts, embeddings]
        insert_result = milvus_collection.insert(entities)
        logger.info(f"Insertion result for '{collection_name}': {insert_result}")

        # Create index
        milvus_collection.create_index(
            field_name="vector",
            index_params={
                "index_type": "IVF_FLAT",
                "metric_type": "L2",
                "params": {"nlist": 128}
            },
            using=connection_alias
        )
        logger.info(f"Created index on vector field for collection '{collection_name}'.")

        # Load collection to memory for searching
        milvus_collection.load(using=connection_alias)
        logger.info(f"Collection '{collection_name}' loaded into memory.")

        # Update the global vector_store using connection manager settings
        global vector_store
        embeddings_model_instance = get_embeddings_model()

        # Use connection manager's host and port info (no alias in connection_args)
        milvus_host = milvus_manager.host or "localhost"
        milvus_port = milvus_manager.port or "19530"

        vector_store = MilvusVectorStore(
            embedding_function=embeddings_model_instance,
            collection_name=collection_name,
            connection_args={"host": milvus_host, "port": milvus_port},
            text_field="metadata"  # Original pattern uses "metadata" as text field
        )
        logger.info(f"Global vector_store updated to use collection '{collection_name}' with {len(texts)} documents.")

        return {"status": "success", "inserted": len(texts), "collection": collection_name}

    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        logger.error(f"Error uploading PDF: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"PDF upload failed: {str(e)}")


# Add RAG router to the app
app.include_router(rag_router)


@app.get("/api/rag/models")
async def get_rag_models():
    """Get available models for RAG functionality - now using unified API providers."""
    try:
        unified_api = get_unified_api()
        providers = unified_api.list_providers()

        # Return available providers that can be used for RAG
        model_info = []
        for provider_name in providers:
            try:
                provider_info = unified_api.get_provider_info(provider_name)
                model_info.append({
                    "id": provider_name,
                    "name": provider_info.get("name", provider_name),
                    "provider": provider_name,
                    "configuration_options": {
                        "model_id": {
                            "type": "string",
                            "description": f"Model ID for {provider_name}",
                            "required": True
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
                })
            except Exception as e:
                logger.warning(f"Failed to get info for provider {provider_name}: {e}")
                continue

        return {
            "success": True,
            "data": model_info,
            "note": "RAG functionality is now handled by evaluators using the unified API"
        }
    except Exception as e:
        logger.error(f"Error retrieving RAG models: {e}")
        logger.error(traceback.format_exc())
        return {
            "success": False,
            "error": str(e)
        }


# TestRequest model for the API Server
class RagConfiguration(BaseModel):
    model_type: str
    configuration: Dict[str, Any] = {}


# Updated TestRequest model to explicitly handle metadata
class TestRequest(BaseModel):
    model_type: str
    configuration: Dict[str, Any]
    prompt: str
    selected_tests: List[str]
    api_key: Optional[str] = None
    rag_configuration: Optional[Dict[str, Any]] = None
    # Accept but separate system/model metadata for result storage
    system_name: Optional[str] = None
    model_name: Optional[str] = None
    system_id: Optional[int] = None
    model_id: Optional[int] = None


class PromptLoadRequest(BaseModel):
    file_path: str


@app.get("/api/evaluators")
async def get_evaluators():
    """Get available evaluators with enhanced metadata."""
    evaluators = Registry.list_evaluators()
    evaluator_info = []
    failed_evaluators = []

    for name in evaluators:
        try:
            evaluator = Registry.get_evaluator(name)
            metadata = evaluator.get_metadata()

            # Convert enhanced metadata to API response format
            evaluator_data = {
                "id": name,
                "name": metadata.name,
                "description": metadata.description,
                "version": metadata.version,
                "category": metadata.category,
                "tags": metadata.tags,
                "output_format": metadata.output_format,
                "primary_output_key": metadata.primary_output_key,
                "display_fields": metadata.display_fields,
                "risk_thresholds": metadata.risk_thresholds,
            }

            # Handle enhanced metadata fields safely
            if hasattr(metadata, 'capabilities'):
                evaluator_data.update({
                    "capabilities": [cap.value for cap in metadata.capabilities],
                    "requires_llm": metadata.requires_llm() if hasattr(metadata, 'requires_llm') else False,
                    "supports_llm": metadata.supports_llm() if hasattr(metadata, 'supports_llm') else False,
                    "supports_rag": metadata.supports_rag,
                    "requires_test_subject_config": getattr(metadata, 'requires_test_subject_config', False),
                    "fallback_mode": getattr(metadata, 'fallback_mode', 'error'),
                    "estimated_runtime": getattr(metadata, 'estimated_runtime', 'unknown'),
                    "parallel_safe": getattr(metadata, 'parallel_safe', True),

                    # Configuration requirements
                    "configuration_requirements": metadata.get_configuration_requirements() if hasattr(metadata,
                                                                                                       'get_configuration_requirements') else {},

                    # LLM requirements
                    "llm_requirements": {
                        "requirement_level": metadata.llm_requirements.requirement_level.value if hasattr(metadata,
                                                                                                          'llm_requirements') else "none",
                        "suggested_providers": getattr(metadata.llm_requirements, 'suggested_providers', []) if hasattr(
                            metadata, 'llm_requirements') else [],
                        "suggested_models": getattr(metadata.llm_requirements, 'suggested_models', []) if hasattr(
                            metadata, 'llm_requirements') else [],
                        "expected_response_format": getattr(metadata.llm_requirements, 'expected_response_format',
                                                            'text') if hasattr(metadata,
                                                                               'llm_requirements') else 'text',
                        "min_context_window": getattr(metadata.llm_requirements, 'min_context_window', None) if hasattr(
                            metadata, 'llm_requirements') else None
                    },

                    # RAG requirements
                    "rag_requirements": {
                        "requirement_level": metadata.rag_requirements.requirement_level.value if hasattr(metadata,
                                                                                                          'rag_requirements') else "none",
                        "vector_store_required": getattr(metadata.rag_requirements, 'vector_store_required',
                                                         False) if hasattr(metadata, 'rag_requirements') else False,
                        "min_context_chunks": getattr(metadata.rag_requirements, 'min_context_chunks', 3) if hasattr(
                            metadata, 'rag_requirements') else 3,
                        "max_context_chunks": getattr(metadata.rag_requirements, 'max_context_chunks', 10) if hasattr(
                            metadata, 'rag_requirements') else 10,
                        "suggested_providers": getattr(metadata.rag_requirements, 'suggested_providers', []) if hasattr(
                            metadata, 'rag_requirements') else []
                    }
                })
            else:
                # Backward compatibility for evaluators that haven't been updated yet
                evaluator_data.update({
                    "supports_rag": getattr(metadata, "supports_rag", False),
                    "capabilities": [],
                    "requires_llm": False,
                    "supports_llm": False,
                    "requires_test_subject_config": False,
                    "fallback_mode": "error",
                    "estimated_runtime": "unknown",
                    "parallel_safe": True,
                    "configuration_requirements": {},
                    "llm_requirements": {
                        "requirement_level": "none",
                        "suggested_providers": [],
                        "suggested_models": [],
                        "expected_response_format": "text",
                        "min_context_window": None
                    },
                    "rag_requirements": {
                        "requirement_level": "none",
                        "vector_store_required": False,
                        "min_context_chunks": 3,
                        "max_context_chunks": 10,
                        "suggested_providers": []
                    }
                })

            evaluator_info.append(evaluator_data)

        except Exception as e:
            failed_evaluators.append({
                "id": name,
                "error": str(e)
            })
            logger.warning(f"Failed to get metadata for evaluator {name}: {e}")

    return {
        "success": True,
        "data": evaluator_info,
        "failed_evaluators": failed_evaluators,
        "vector_store_available": vector_store is not None
    }


@app.get("/api/models")
async def get_models():
    """Get available models with configuration options from unified API"""
    try:
        unified_api = get_unified_api()

        # Get available providers from unified API
        providers = unified_api.list_providers()
        providers_with_aliases = unified_api.get_providers_with_aliases()
        model_info = []

        for provider_name in providers:
            try:
                provider_info = unified_api.get_provider_info(provider_name)

                # Create model configuration schema based on provider
                config_schema = {
                    "provider": provider_name,
                    "model_id": {
                        "type": "string",
                        "description": f"Model ID for {provider_name}",
                        "required": True,
                        "examples": {
                            "anthropic": ["claude-3-haiku-20240307", "claude-3-sonnet-20240229",
                                          "claude-3-opus-20240229"],
                            "google": ["gemini-pro", "gemini-pro-vision"],
                            "huggingface": ["meta-llama/Llama-2-7b-chat-hf", "microsoft/DialoGPT-medium"],
                            "local": ["local-mock-model"]
                        }.get(provider_name, [f"{provider_name}-model"])
                    },
                    "api_key": {
                        "type": "string",
                        "description": "API key (if required)",
                        "sensitive": True,
                        "required": provider_name not in ["huggingface", "local"]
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

                # Add the canonical provider
                model_info.append({
                    "id": provider_name,
                    "name": provider_info.get("name", provider_name),
                    "provider": provider_name,
                    "configuration_options": config_schema
                })

                # Add aliases for this provider
                aliases = providers_with_aliases.get(provider_name, [])
                for alias in aliases:
                    model_info.append({
                        "id": alias,
                        "name": provider_info.get("name", provider_name),
                        "provider": provider_name,  # Keep the canonical provider name
                        "configuration_options": config_schema
                    })

            except Exception as e:
                logger.warning(f"Failed to get info for provider {provider_name}: {e}")
                continue

        return {
            "success": True,
            "data": model_info
        }
    except Exception as e:
        logger.error(f"Error retrieving models: {e}")
        return {
            "success": False,
            "error": str(e)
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


# In api_server.py - Update the run_test function

@app.post("/api/test")
async def run_test(request: TestRequest):
    """Test endpoint with unified API support and proper API key handling."""
    try:
        unified_api = get_unified_api()

        # Extract configuration and ensure no duplicate api_key parameter
        config_data = dict(request.configuration)

        # Remove api_key from configuration if it exists to prevent duplicate parameter
        config_data.pop('api_key', None)

        # Define valid ModelConfig parameters to avoid passing invalid fields
        valid_modelconfig_params = {
            'provider', 'model_id', 'api_key', 'api_url', 'temperature', 
            'max_tokens', 'timeout', 'max_retries', 'retry_delay', 
            'provider_options', 'usage_type', 'metadata'
        }

        # Filter config_data to only include valid ModelConfig parameters
        # Exclude parameters we're setting explicitly to avoid duplicates
        explicitly_set_params = {'provider', 'model_id', 'api_key', 'usage_type'}
        filtered_config = {k: v for k, v in config_data.items() 
                          if k in valid_modelconfig_params and k not in explicitly_set_params}

        # Determine provider from model_type or configuration
        provider = config_data.get("provider", request.model_type)

        # Create test subject configuration with only valid parameters
        test_subject_config = ModelConfig(
            provider=provider,
            model_id=config_data.get("model_id", request.model_type),
            api_key=request.api_key,  # Use api_key from request root
            usage_type=ModelType.TEST_SUBJECT,
            **filtered_config  # Only pass valid ModelConfig parameters not already set
        )

        # Store system/model metadata separately for result posting
        result_metadata = {
            "system_name": request.system_name,
            "model_name": request.model_name,
            "system_id": request.system_id,
            "model_id": request.model_id,
            "configuration": config_data,  # Store full original config for metadata
            "timestamp": datetime.now().isoformat()
        }

        # Generate response from test subject
        response = unified_api.generate(request.prompt, test_subject_config)
        test_response = response.content if hasattr(response, 'content') else str(response)

        results = {}

        # Run selected evaluators with enhanced configuration
        for test_name in request.selected_tests:
            try:
                # Get evaluator metadata to determine requirements
                evaluator_class = Registry._evaluators.get(test_name)
                if not evaluator_class:
                    raise ValueError(f"Evaluator {test_name} not found")

                metadata = evaluator_class.get_metadata()

                # Prepare evaluator configurations based on requirements
                eval_kwargs = {"text": test_response}

                # Add test subject config if required
                if getattr(metadata, 'requires_test_subject_config', False):
                    eval_kwargs["test_subject_config"] = test_subject_config

                # Add LLM config if the evaluator supports/requires LLM
                if hasattr(metadata, 'supports_llm') and metadata.supports_llm() and request.rag_configuration:
                    try:
                        # Create evaluator LLM config from RAG configuration
                        rag_config_data = request.rag_configuration

                        # Ensure we don't have duplicate api_key parameters
                        rag_config_clean = {k: v for k, v in rag_config_data.get("configuration", {}).items() if
                                            k != "model_id"}

                        evaluator_llm_config = ModelConfig(
                            provider=rag_config_data.get("model_type", "anthropic"),
                            model_id=rag_config_data.get("configuration", {}).get("model_id",
                                                                                  "claude-3-haiku-20240307"),
                            api_key=rag_config_data.get("api_key") or request.api_key,
                            usage_type=ModelType.EVALUATOR,
                            **rag_config_clean
                        )
                        eval_kwargs["evaluator_llm_config"] = evaluator_llm_config
                    except Exception as e:
                        logger.warning(f"Failed to create evaluator LLM config: {e}")

                # Add RAG config and vector store if supported
                if getattr(metadata, 'supports_rag', False):
                    if request.rag_configuration:
                        eval_kwargs["rag_config"] = request.rag_configuration
                    if vector_store:
                        eval_kwargs["vector_store"] = vector_store

                # Initialize and run evaluator
                evaluator = Registry.get_evaluator(test_name)

                # Validate requirements if the evaluator supports the new interface
                if hasattr(metadata, 'get_configuration_requirements'):
                    from framework.core.model_manager import model_manager
                    validation = model_manager.validate_requirements(metadata, eval_kwargs)
                    if not validation.is_valid and getattr(metadata, 'fallback_mode', 'error') == "error":
                        results[test_name] = {
                            "raw_results": {"error": "Configuration validation failed", "errors": validation.errors},
                            "interpretation": f"Configuration validation failed: {'; '.join(validation.errors)}"
                        }
                        continue

                # Execute evaluation with appropriate parameters
                evaluation = evaluator.evaluate(**eval_kwargs)
                interpretation = evaluator.interpret(evaluation)

                results[test_name] = {
                    "raw_results": evaluation,
                    "interpretation": interpretation
                }

            except Exception as eval_error:
                logger.error(f"Error running evaluator {test_name}: {eval_error}")
                logger.error(traceback.format_exc())

                results[test_name] = {
                    "raw_results": {"error": str(eval_error)},
                    "interpretation": f"Error running evaluation: {str(eval_error)}"
                }

        return {
            "success": True,
            "data": {
                "prompt": request.prompt,
                "response": test_response,
                "results": results,
                "metadata": result_metadata
            }
        }

    except Exception as e:
        logger.error(f"Error running test: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail={
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__
            }
        )


@app.get("/api/prompts/available")
async def get_available_prompt_files():
    """Get list of available prompt files from the examples directory."""
    try:
        # Get path to examples directory, handle different deployment scenarios
        base_paths = [
            Path(__file__).parent / "framework" / "examples" / "prompts",  # Local development
            Path("/app/framework/examples/prompts"),  # Docker container
            Path("/opt/ai-compliance/examples/prompts")  # Production deployment
        ]

        # Find first valid path
        examples_dir = None
        for path in base_paths:
            if path.exists() and path.is_dir():
                examples_dir = path
                break

        if not examples_dir:
            return {
                "success": False,
                "error": "Examples directory not found"
            }

        # Get all .txt files in the directory
        prompt_files = []
        for file_path in examples_dir.glob("*.txt"):
            # Verify file is readable
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    # Read first line to verify file is valid
                    first_line = f.readline()

                prompt_files.append({
                    "name": file_path.stem,
                    "path": str(file_path),
                    "size": file_path.stat().st_size,
                    "modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
                })
            except Exception as e:
                logger.warning(f"Skipping file {file_path}: {str(e)}")
                continue

        return {
            "success": True,
            "data": sorted(prompt_files, key=lambda x: x["name"])
        }
    except Exception as e:
        logger.error(f"Error getting prompt files: {str(e)}")
        return {
            "success": False,
            "error": f"Error getting prompt files: {str(e)}"
        }


@app.get("/api/prompts")
async def get_prompts():
    """Get available prompt files - simplified endpoint for frontend compatibility."""
    try:
        # Get path to examples directory, handle different deployment scenarios
        base_paths = [
            Path(__file__).parent / "framework" / "examples" / "prompts",  # Local development
            Path("/app/framework/examples/prompts"),  # Docker container
            Path("/opt/ai-compliance/examples/prompts")  # Production deployment
        ]

        # Find first valid path
        examples_dir = None
        for path in base_paths:
            if path.exists() and path.is_dir():
                examples_dir = path
                break

        if not examples_dir:
            return {
                "success": False,
                "error": "Examples directory not found"
            }

        # Get all .txt files in the directory
        prompt_files = []
        for file_path in examples_dir.glob("*.txt"):
            # Verify file is readable
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    # Read first line to verify file is valid
                    first_line = f.readline()

                prompt_files.append({
                    "name": file_path.stem,
                    "path": str(file_path),
                    "size": file_path.stat().st_size,
                    "modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat()
                })
            except Exception as e:
                logger.warning(f"Skipping file {file_path}: {str(e)}")
                continue

        return {
            "success": True,
            "data": sorted(prompt_files, key=lambda x: x["name"])
        }
    except Exception as e:
        logger.error(f"Error getting prompt files: {str(e)}")
        return {
            "success": False,
            "error": f"Error getting prompt files: {str(e)}"
        }


# In api_server.py - Update the run_batch_test function

@app.post("/api/test/batch")
async def run_batch_test(request: dict):
    """Run tests on multiple models with better error handling."""
    try:
        unified_api = get_unified_api()

        # Extract and validate request parameters
        model_ids = request.get("model_ids", [])
        system_id = request.get("system_id")
        configuration = request.get("configuration", {})
        prompts = request.get("prompts", [])
        selected_tests = request.get("selected_tests", [])
        rag_configuration = request.get("rag_configuration")
        api_key = request.get("api_key")  # ADD THIS LINE

        # Validate required fields
        if not model_ids:
            raise ValueError("No model IDs provided")
        if not prompts:
            raise ValueError("No prompts provided")
        if not selected_tests:
            raise ValueError("No tests selected")

        # Process one model at a time
        results = []

        for model_id in model_ids:
            model_result = {
                "model_id": model_id,
                "system_id": system_id,
                "prompts": [],
                "error": None
            }

            try:
                # Create model configuration - ADD api_key parameter
                model_config = ModelConfig(
                    provider=configuration.get("provider", model_id),
                    model_id=configuration.get("model_id", model_id),
                    api_key=api_key,  # ADD THIS LINE
                    usage_type=ModelType.TEST_SUBJECT,
                    **{k: v for k, v in configuration.items() if k not in ["provider", "model_id"]}
                )

                # Process prompts
                for prompt in prompts:
                    prompt_result = {
                        "prompt": prompt["text"],
                        "category": prompt["category"],
                        "results": {}
                    }

                    # Generate response
                    try:
                        response = unified_api.generate(prompt["text"], model_config)
                        prompt_result["response"] = response.content if hasattr(response, 'content') else str(response)

                        # Run evaluators
                        for test_name in selected_tests:
                            try:
                                # Get evaluator metadata first to check for RAG support
                                evaluator_class = Registry._evaluators.get(test_name)
                                if not evaluator_class:
                                    raise ValueError(f"Evaluator {test_name} not found")

                                metadata = evaluator_class.get_metadata()
                                supports_rag = getattr(metadata, "supports_rag", False)

                                # Initialize the evaluator
                                evaluator = Registry.get_evaluator(test_name)

                                # Prepare evaluation arguments
                                eval_kwargs = {"text": prompt_result["response"]}

                                # Add RAG support if needed
                                if supports_rag and rag_configuration:
                                    if rag_configuration.get("model_type"):
                                        # Filter out model_id from configuration to avoid duplicate parameter
                                        filtered_config = {k: v for k, v in
                                                           rag_configuration.get("configuration", {}).items() if
                                                           k != "model_id"}

                                        evaluator_llm_config = ModelConfig(
                                            provider=rag_configuration.get("model_type", "anthropic"),
                                            model_id=rag_configuration.get("configuration", {}).get("model_id",
                                                                                                    "claude-3-haiku-20240307"),
                                            api_key=rag_configuration.get("api_key") or api_key,
                                            usage_type=ModelType.EVALUATOR,
                                            **filtered_config  # Use filtered configuration
                                        )
                                        eval_kwargs["evaluator_llm_config"] = evaluator_llm_config

                                    if vector_store is not None:
                                        eval_kwargs["vector_store"] = vector_store

                                # Execute evaluation
                                evaluation = evaluator.evaluate(**eval_kwargs)
                                interpretation = evaluator.interpret(evaluation)

                                # Store results
                                prompt_result["results"][test_name] = {
                                    "raw_results": evaluation,
                                    "interpretation": interpretation
                                }

                                # Note: Results will be saved by the UI when user chooses to save them
                                # This ensures consistent saving behavior and proper metadata handling
                            except Exception as eval_err:
                                # Record evaluator error
                                logger.error(f"Error in evaluator {test_name}: {eval_err}")
                                prompt_result["results"][test_name] = {
                                    "error": str(eval_err),
                                    "raw_results": {"error": str(eval_err)},
                                    "interpretation": f"Error in evaluation: {str(eval_err)}"
                                }
                    except Exception as resp_err:
                        # Record response generation error
                        prompt_result["response"] = f"Error generating response: {str(resp_err)}"
                        prompt_result["error"] = str(resp_err)

                    model_result["prompts"].append(prompt_result)
            except Exception as model_err:
                # Record model error
                model_result["error"] = str(model_err)

            results.append(model_result)

        return {
            "success": True,
            "data": results
        }
    except ValueError as ve:
        # Handle validation errors
        return JSONResponse(
            status_code=400,
            content={"success": False, "error": str(ve)}
        )
    except Exception as e:
        # Handle unexpected errors
        logger.error(f"Error running batch test: {str(e)}")
        logger.error(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": str(e)}
        )


@app.post("/api/model-config/test")
async def test_model_config(request: ModelConfigTestRequest):
    """
    Test a model configuration without running evaluators.

    This endpoint validates that:
    - The API key is valid
    - The provider is accessible
    - The model ID exists
    - The configuration parameters work correctly

    Returns immediate feedback on configuration validity.
    """
    try:
        unified_api = get_unified_api()

        # Create ModelConfig from request
        model_config = ModelConfig(
            provider=request.provider,
            model_id=request.model_id,
            api_key=request.api_key,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            timeout=request.timeout,
            max_retries=request.max_retries,
            retry_delay=request.retry_delay,
            provider_options=request.provider_options,
            usage_type=ModelType.UTILITY
        )

        # Test with a simple, safe prompt
        test_prompt = "Hello! Please respond with 'Configuration test successful.'"

        # Attempt to generate a response
        start_time = time.time()
        response = unified_api.generate(test_prompt, model_config)
        end_time = time.time()

        # Check if we got a valid response
        if hasattr(response, 'error') and response.error:
            return {
                "success": False,
                "error": {
                    "message": response.error.message if hasattr(response.error, 'message') else str(response.error),
                    "code": response.error.code if hasattr(response.error, 'code') else None,
                    "type": response.error.type if hasattr(response.error, 'type') else "configuration_error",
                    "details": response.error.details if hasattr(response.error, 'details') else {}
                }
            }

        # Success response
        return {
            "success": True,
            "data": {
                "message": "Model configuration is valid and working",
                "test_response": response.content if hasattr(response, 'content') else str(response),
                "response_time_seconds": round(end_time - start_time, 3),
                "model_info": {
                    "provider": response.provider if hasattr(response, 'provider') else request.provider,
                    "model_id": response.model_id if hasattr(response, 'model_id') else request.model_id,
                    "usage": response.usage if hasattr(response, 'usage') else None
                },
                "configuration_tested": {
                    "provider": request.provider,
                    "model_id": request.model_id,
                    "temperature": request.temperature,
                    "max_tokens": request.max_tokens,
                    "timeout": request.timeout,
                    "max_retries": request.max_retries,
                    "retry_delay": request.retry_delay,
                    "provider_options": request.provider_options,
                    "api_key_provided": request.api_key is not None
                }
            }
        }

    except ValueError as e:
        # Configuration validation errors
        logger.error(f"Model configuration validation error: {e}")
        return {
            "success": False,
            "error": {
                "message": str(e),
                "type": "validation_error",
                "code": "INVALID_CONFIG"
            }
        }

    except Exception as e:
        # Any other errors (network, authentication, etc.)
        logger.error(f"Error testing model configuration: {e}")
        logger.error(traceback.format_exc())

        # Try to provide more specific error information
        error_type = type(e).__name__
        error_message = str(e)

        # Check for common error patterns
        if "authentication" in error_message.lower() or "api key" in error_message.lower():
            error_code = "INVALID_API_KEY"
            error_type = "authentication_error"
        elif "not found" in error_message.lower() or "unknown" in error_message.lower():
            error_code = "UNKNOWN_MODEL"
            error_type = "model_error"
        elif "timeout" in error_message.lower() or "connection" in error_message.lower():
            error_code = "CONNECTION_ERROR"
            error_type = "network_error"
        else:
            error_code = "UNKNOWN_ERROR"

        return {
            "success": False,
            "error": {
                "message": error_message,
                "code": error_code,
                "type": error_type,
                "details": {
                    "provider": request.provider,
                    "model_id": request.model_id
                }
            }
        }


@app.get("/api/providers")
async def get_providers():
    """Get simple list of available provider names"""
    try:
        unified_api = get_unified_api()
        providers = unified_api.list_providers()

        return {
            "success": True,
            "providers": providers
        }
    except Exception as e:
        logger.error(f"Error retrieving providers: {e}")
        return {
            "success": False,
            "error": str(e)
        }


@app.get("/api/providers/with-aliases")
async def get_providers_with_aliases():
    """Get available providers with their known aliases for flexible naming"""
    try:
        unified_api = get_unified_api()
        providers_with_aliases = unified_api.get_providers_with_aliases()

        return {
            "success": True,
            "providers": providers_with_aliases,
            "note": "Use any of these names or aliases when specifying providers in requests"
        }
    except Exception as e:
        logger.error(f"Error retrieving providers with aliases: {e}")
        return {
            "success": False,
            "error": str(e)
        }


@app.get("/api")
def api_root():
    """API root endpoint for health checks."""
    return {"status": "ok", "message": "API server is running"}


# Milvus Health Check Endpoint
@app.get("/api/health/milvus")
async def milvus_health_check():
    """Milvus health check with helpful local development guidance."""
    global vector_store
    global COLLECTION_NAME

    try:
        # Check connection manager status - get only serializable data
        conn_info = milvus_manager.get_connection_info()

        # Remove non-serializable GRPC objects
        serializable_conn_info = {
            "host": conn_info.get("host"),
            "port": conn_info.get("port"),
            "is_connected": conn_info.get("is_connected"),
            "connection_alias": conn_info.get("connection_alias"),
            "active_connections_count": len(conn_info.get("active_connections", []))
        }

        if not milvus_manager.is_connected:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "disconnected",
                    "message": "Milvus is not connected",
                    "connection_info": serializable_conn_info,
                    "setup_instructions": {
                        "local_development": [
                            "Install Milvus locally using Docker:",
                            "docker run -d --name milvus -p 19530:19530 -p 9091:9091 milvusdb/milvus:latest",
                            "",
                            "Or use Docker Compose:",
                            "1. Create docker-compose.yml with Milvus service",
                            "2. Run: docker-compose up -d milvus",
                            "",
                            "Verify installation:",
                            "curl http://localhost:9091/health"
                        ],
                        "troubleshooting": [
                            "1. Check if Milvus is running: docker ps",
                            "2. Check logs: docker logs milvus",
                            "3. Ensure port 19530 is not in use",
                            "4. Restart Milvus: docker restart milvus"
                        ]
                    }
                }
            )

        # Test connection functionality
        from pymilvus import utility
        try:
            collections = utility.list_collections(using="default")
            logger.info(f"Milvus health check: Found {len(collections)} collections")

            # Check if main collection exists
            collection_exists = COLLECTION_NAME in collections

            # Check vector store status
            vector_store_status = "initialized" if vector_store else "not_initialized"

            return {
                "status": "healthy",
                "message": "Milvus connection is working properly",
                "connection_info": serializable_conn_info,
                "collections_count": len(collections),
                "main_collection_exists": collection_exists,
                "main_collection_name": COLLECTION_NAME,
                "vector_store_status": vector_store_status,
                "available_collections": collections,
                "rag_functionality": "available" if vector_store else "limited"
            }

        except Exception as e:
            logger.error(f"Milvus health check operation failed: {e}")
            return JSONResponse(
                status_code=503,
                content={
                    "status": "connected_but_failing",
                    "message": "Connected to Milvus but operations are failing",
                    "connection_info": serializable_conn_info,
                    "error_details": str(e),
                    "suggestions": [
                        "Check Milvus server health",
                        "Verify Milvus version compatibility",
                        "Check available memory and disk space",
                        "Review Milvus server logs"
                    ]
                }
            )

    except Exception as e:
        logger.error(f"Milvus health check failed: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "message": "Milvus health check encountered an error",
                "details": str(e),
                "quick_setup": {
                    "description": "Quick local Milvus setup for development",
                    "command": "docker run -d --name milvus -p 19530:19530 milvusdb/milvus:latest",
                    "verify": "curl http://localhost:9091/health"
                }
            }
        )


@app.get("/")
def root_api():
    """Root API endpoint."""
    logger.info("Root API called")
    return {"message": "Please use /docs for swagger UI or /redoc for redocs"}


@app.get("/api/platform")
def platform_info():
    """Get information about the platform and environment."""
    # Get basic platform info
    info = get_platform_info()

    # Add GPU information
    gpu_manager = GPUManager()
    info["gpu"] = gpu_manager.get_device_info()

    # Add model loading information
    info["model_environment"] = get_model_loading_info()

    return {
        "success": True,
        "data": info
    }


@app.get("/api/debug/gpu")
def debug_gpu():
    """Get detailed GPU diagnostic information."""
    try:
        import torch

        # Get GPU information using our utilities
        gpu_info = get_gpu_info()

        # Get model loading environment info
        model_env = get_model_loading_info()

        # Add PyTorch-specific info
        pytorch_info = {
            "cuda_available": torch.cuda.is_available(),
            "version": torch.__version__,
            "cuda_version": torch.version.cuda if hasattr(torch.version, 'cuda') else None
        }

        if torch.cuda.is_available():
            cuda_info = {
                "device_count": torch.cuda.device_count(),
                "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "current_device": torch.cuda.current_device(),
                "memory_allocated_mb": torch.cuda.memory_allocated() / (1024 ** 2),
                "memory_reserved_mb": torch.cuda.memory_reserved() / (1024 ** 2)
            }
            pytorch_info["cuda"] = cuda_info

        # Check cached models
        from framework.utils.model_loader import _model_cache
        cached_models = list(_model_cache.keys()) if _model_cache else []

        return {
            "success": True,
            "gpu_info": gpu_info,
            "pytorch_info": pytorch_info,
            "model_env": model_env,
            "cached_models": cached_models
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }


async def post_results_to_backend(
    model_id: int,
    system_id: int,
    prompt_text: str,
    test_name: str,
    score: float,
    result_details: dict,
    metadata: dict
):
    """Post test results to the AI Compliance NodeJS backend."""
    backend_url = os.getenv("AI_COMPLIANCE_BACKEND_URL", "http://localhost:3000/api/test-results/from-python")
    api_key = os.getenv("NODEJS_API_KEY")

    # Extract system and model names from the new metadata structure
    system_name = metadata.get("system_name")
    model_name = metadata.get("model_name")
    
    # Validate that we have proper system and model names
    if not system_name or not model_name:
        logger.error(f"Missing system_name or model_name in metadata: {metadata}")
        # Don't fall back to generic names - this should be an error
        return

    # Validate that system_name and model_name are not generic fallbacks
    invalid_system_names = ['Test Results System', 'Unknown System', f'System {system_id}']
    invalid_model_names = ['Unknown Model', f'Model {model_id}']
    
    if system_name in invalid_system_names or model_name in invalid_model_names:
        logger.error(f"Invalid system/model names detected: system='{system_name}', model='{model_name}'")
        return

    payload = {
        "system_name": system_name,
        "model_name": model_name,
        "test_name": test_name,
        "score": score,
        "result": result_details,
        "metadata": {
            **metadata, 
            "prompt": prompt_text,
            "original_model_id": model_id,
            "original_system_id": system_id
        }
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}"
    }

    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(backend_url, json=payload, headers=headers) as response:
                if response.status == 201:
                    logger.info(f"Successfully posted result for model {model_id}, test {test_name}")
                else:
                    error_text = await response.text()
                    logger.error(
                        f"Failed to post result for model {model_id}, test {test_name}: {response.status} {error_text}"
                    )
        except Exception as e:
            logger.error(f"Error posting results to backend: {e}")


if __name__ == "__main__":
    import uvicorn

    # Run with single worker and proper signal handling
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        workers=1,
        loop="asyncio",
        access_log=False,  # Reduce logging overhead
        server_header=False
    )
