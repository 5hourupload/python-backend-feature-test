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
        global _thread_pool
        if _thread_pool:
            _thread_pool.shutdown(wait=False)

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
from framework.rag_backend.utils.rag_registry import RAGModelRegistry

# Create a thread pool executor with limited workers to prevent memory issues
_thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="api-worker")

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

def discover_rag_models():
    """Discover and register available RAG models with error handling."""
    rag_models_path = Path(__file__).parent / "framework" / "rag_backend" / "models"

    for module_info in pkgutil.iter_modules([str(rag_models_path)]):
        if module_info.name.startswith("__"):
            continue

        module_name = f"framework.rag_backend.models.{module_info.name}"
        try:
            module = importlib.import_module(module_name)
            from framework.rag_backend.utils.base_rag_model import BaseRAGModel

            for name, obj in inspect.getmembers(module):
                if (inspect.isclass(obj) and
                        issubclass(obj, BaseRAGModel) and
                        obj != BaseRAGModel):
                    RAGModelRegistry.register(obj)
                    logger.info(f"Discovered RAG model: {obj.get_name()}")
        except Exception as e:
            logger.error(f"Error loading RAG model module {module_info.name}: {e}")
            logger.error(traceback.format_exc())


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    global vector_store

    # Set up signal handlers
    setup_signal_handlers()

    # Initialize Milvus connection with enhanced error handling
    try:
        logger.info("Initializing Milvus connection...")

        # Use the enhanced connection manager
        milvus_connected = milvus_manager.connect(max_retries=10, retry_delay=3.0)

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
            logger.error("❌ Failed to connect to Milvus after multiple attempts")
            logger.error("This may affect RAG functionality in evaluators")
            vector_store = None

    except Exception as e:
        logger.error(f"❌ Critical error during Milvus initialization: {e}")
        logger.error(traceback.format_exc())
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

    # Discover and register RAG models (existing code continues...)
    try:
        discover_rag_models()
        registered_models = RAGModelRegistry.list_models()
        if registered_models:
            logger.info(f"Discovered RAG models: {registered_models}")
        else:
            logger.warning("No RAG models discovered")
    except Exception as e:
        logger.error(f"Error discovering RAG models: {e}")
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

# Initialize framework
Registry.discover_evaluators()
Registry.discover_llm_interfaces()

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
    description: Optional[str] = None # Schema description might be None
    num_entities: int
    primary_field: Optional[str] = None
    aliases: List[str]
    auto_id: bool
    consistency_level: str
    fields: List[Dict[str, Any]]
    indexes: List[Dict[str, Any]]
    is_empty: bool
    loaded_state: Optional[str] = None # For Milvus 2.3+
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

        docs = await asyncio.get_event_loop().run_in_executor(_thread_pool, get_docs)
        retrieved_text = [doc.page_content for doc in docs]
        logger.info(f"Vector search took {time.time() - start_time:.2f} seconds, found {len(retrieved_text)} chunks")

        request_id = str(uuid.uuid4())

        try:
            def generate_with_timeout():
                try:
                    if query.model_type:
                        try:
                            model_config = query.configuration or {}
                            rag_model = RAGModelRegistry.get_model(query.model_type, **model_config)
                            return rag_model.generate_output(retrieved_text, query_text)
                        except ValueError as e:
                            logger.error(f"Unknown RAG model {query.model_type}: {e}")
                            error_response = {
                                "compliance_status": "Error",
                                "violated_regulations": [],
                                "explanation": f"Unknown RAG model: {query.model_type}. Available models: {RAGModelRegistry.list_models()}"
                            }
                            return json.dumps(error_response, indent=2)
                        except Exception as e:
                            logger.error(f"Error using specified RAG model {query.model_type}: {e}")
                            logger.error(traceback.format_exc())
                            error_response = {
                                "compliance_status": "Error",
                                "violated_regulations": [],
                                "explanation": f"Error using RAG model {query.model_type}: {str(e)}"
                            }
                            return json.dumps(error_response, indent=2)
                    else:
                        # Use default model selection logic - fallback to first available model
                        available_models = RAGModelRegistry.list_models()
                        if available_models:
                            default_model_type = available_models[0]
                            try:
                                rag_model = RAGModelRegistry.get_model(default_model_type)
                                return rag_model.generate_output(retrieved_text, query_text)
                            except Exception as e:
                                error_response = {
                                    "compliance_status": "Error",
                                    "violated_regulations": [],
                                    "explanation": f"Error using default RAG model {default_model_type}: {str(e)}"
                                }
                                return json.dumps(error_response, indent=2)
                        else:
                            error_response = {
                                "compliance_status": "Error",
                                "violated_regulations": [],
                                "explanation": "No RAG models available"
                            }
                            return json.dumps(error_response, indent=2)
                except Exception as e:
                    logger.error(f"Error in generate function: {e}")
                    logger.error(traceback.format_exc())
                    error_response = {
                        "compliance_status": "Error",
                        "violated_regulations": [],
                        "explanation": f"Error generating output: {str(e)}"
                    }
                    return json.dumps(error_response, indent=2)

            # Try with a shorter timeout for quick responses
            output = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(_thread_pool, generate_with_timeout),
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


async def _process_rag_request_background(
        request_id: str,
        model_type: str,
        model_config: Dict[str, Any],
        retrieved_text: List[str],
        query_text: str
):
    """Process a RAG request in the background with proper error handling."""
    try:
        if model_type:
            rag_model = RAGModelRegistry.get_model(model_type, **model_config)
        else:
            # Use first available model as default
            available_models = RAGModelRegistry.list_models()
            if not available_models:
                raise Exception("No RAG models available")
            rag_model = RAGModelRegistry.get_model(available_models[0])

        output = rag_model.generate_output(retrieved_text, query_text)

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

        documents = await asyncio.get_event_loop().run_in_executor(_thread_pool, load_docs)

        # Use advanced text splitter with thread pool
        def split_docs():
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50,
                separators=["\n\n", "\n", ". ", " ", ""],
                keep_separator=True
            )
            return splitter.split_documents(documents)

        chunks = await asyncio.get_event_loop().run_in_executor(_thread_pool, split_docs)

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
    """Upload a PDF document to the RAG knowledge base."""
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

        # Milvus collection setup for PDF upload
        from pymilvus import FieldSchema, CollectionSchema, DataType, connections, Collection, utility
        from framework.utils.container_utils import get_service_host

        milvus_host_lc = os.getenv("MILVUS_HOST", "localhost")
        milvus_port_lc = os.getenv("MILVUS_PORT", "19530")

        logger.info(f"Managing collection '{collection_name}' using the global 'default' Milvus connection.")

        # Verify the global 'default' connection is available
        if "default" not in connections.list_connections():
            logger.error("Milvus 'default' connection is not available for PDF upload.")
            milvus_host_global = get_service_host("milvus", "localhost")
            milvus_port_global = os.environ.get("MILVUS_PORT", "19530")
            logger.warning(
                f"Attempting to re-establish Milvus 'default' connection to {milvus_host_global}:{milvus_port_global}")
            try:
                connections.connect("default", host=milvus_host_global, port=milvus_port_global)
                logger.info(f"Successfully re-established Milvus 'default' connection.")
            except Exception as recon_e:
                logger.error(f"Failed to re-establish Milvus 'default' connection: {recon_e}")
                raise HTTPException(status_code=500, detail=f"Milvus connection failed: {recon_e}")
        else:
            logger.info(f"Confirmed global 'default' Milvus connection is active for collection '{collection_name}'.")

        # Check if collection exists and create if not
        if utility.has_collection(collection_name, using="default"):
            logger.info(f"Collection '{collection_name}' already exists. Dropping it for a fresh upload.")
            utility.drop_collection(collection_name, using="default")
        else:
            logger.info(f"Collection '{collection_name}' does not exist. It will be created.")

        # Define schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=600),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768)
        ]

        # Create schema
        schema = CollectionSchema(fields=fields, description="PDF content collection")

        # Create collection
        milvus_collection = Collection(
            name=collection_name,
            schema=schema,
            using="default",
            shards_num=2
        )
        logger.info(f"Created new collection: '{collection_name}'.")

        # Insert data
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
            using="default"
        )
        logger.info(f"Created index on vector field for collection '{collection_name}'.")

        # Load collection to memory for searching
        milvus_collection.load(using="default")
        logger.info(f"Collection '{collection_name}' loaded into memory.")

        # Update the global vector_store
        global vector_store
        embeddings_model_instance = get_embeddings_model()
        vector_store = MilvusVectorStore(
            embedding_function=embeddings_model_instance,
            collection_name=collection_name,
            connection_args={"host": milvus_host_lc, "port": milvus_port_lc, "alias": "default"},
            text_field="metadata"
        )
        logger.info(f"Global vector_store updated to use collection '{collection_name}'.")

        return {"status": "success", "inserted": len(ids)}

    except Exception as e:
        logger.error(f"Error uploading PDF: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


# Add RAG router to the app
app.include_router(rag_router)

# Placeholder for Milvus router (to be fully initialized later)
milvus_router = APIRouter(prefix="/milvus", tags=["milvus_ops"])

# Import Collection, utility, and DataType from pymilvus for the new endpoints
from pymilvus import Collection, utility, DataType

@milvus_router.get("/documents/{doc_id}", response_model=MilvusDocumentResponse)
async def view_document(doc_id: MilvusDocumentID, collection_name: Optional[str] = Query(COLLECTION_NAME)):
    """
    Retrieve a single document from a specified Milvus collection by its ID.
    """
    try:
        logger.info(f"Attempting to view document with id '{doc_id}' from collection '{collection_name}'")

        # Check if the collection exists
        if not utility.has_collection(collection_name, using="default"):
            logger.warning(f"Collection '{collection_name}' not found.")
            raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found")

        milvus_collection = Collection(collection_name, using="default")

        # Determine primary key field name
        # A more robust method would be to inspect milvus_collection.schema.primary_field.name
        # For now, using the provided logic.
        if collection_name == "ComplyAI_Direct":
            pk_field = "id"
        elif collection_name == COLLECTION_NAME: # ComplyAI_New (default)
            # Langchain Milvus integration typically uses "pk" as the primary key field name
            # when it auto-creates it. If the collection was created differently, this might need adjustment.
            # Let's try to inspect schema, otherwise fallback to "pk"
            try:
                pk_field = milvus_collection.schema.primary_field.name
                logger.info(f"Determined PK field for '{collection_name}' from schema: '{pk_field}'")
            except Exception as e:
                logger.warning(f"Could not determine PK field from schema for '{collection_name}': {e}. Falling back to 'pk'.")
                pk_field = "pk" # Default for Langchain Milvus if not specified
        else:
            # For other collections, attempt to get from schema or default to 'id'
            try:
                pk_field = milvus_collection.schema.primary_field.name
                logger.info(f"Determined PK field for '{collection_name}' from schema: '{pk_field}'")
            except Exception as e:
                logger.warning(f"Could not determine PK field from schema for '{collection_name}': {e}. Falling back to 'id'.")
                pk_field = "id"


        # Load collection if not already loaded (Milvus typically auto-loads on query, but explicit is safer)
        if not milvus_collection.has_index():
             logger.info(f"Collection '{collection_name}' has no index. Data might not be loaded or searchable efficiently.")
        # milvus_collection.load() # .load() can be time-consuming, often not needed before query if data is small or auto-loaded.
        # Let's check num_entities to see if it's empty, which might imply not loaded or actually empty.
        stats = milvus_collection.num_entities
        logger.info(f"Collection '{collection_name}' current entity count: {stats}")


        # Construct query expression
        if isinstance(doc_id, int):
            expr = f"{pk_field} == {doc_id}"
        else: # str
            expr = f'{pk_field} == "{doc_id}"'
        logger.info(f"Executing query on '{collection_name}' with expression: '{expr}'")

        # Query Milvus
        # output_fields=["*", pk_field] might be redundant if pk_field is already in "*"
        # For Langchain created collections, "text" or "page_content" is usually the text field.
        # Metadata is often a JSON string in a field named "metadata".
        # For ComplyAI_Direct, text is in 'metadata' (which is a string, not dict)
        # For ComplyAI_New, text is in 'page_content', metadata in 'metadata' (dict)
        
        output_fields_list = ["*"] # Start with all fields
        # Ensure pk_field is explicitly requested if not already part of "*" in some Milvus versions/setups
        if pk_field not in output_fields_list:
            output_fields_list.append(pk_field)

        results = milvus_collection.query(expr=expr, output_fields=output_fields_list, limit=1)
        logger.debug(f"Query results: {results}")

        if not results:
            logger.warning(f"Document with id '{doc_id}' not found in collection '{collection_name}'.")
            raise HTTPException(status_code=404, detail=f"Document with id '{doc_id}' not found in collection '{collection_name}'")

        doc_data = results[0]
        
        # Extract page_content and metadata based on collection type
        page_content = ""
        metadata_dict = {}

        if collection_name == "ComplyAI_Direct":
            # In ComplyAI_Direct, the 'metadata' field stores the text content directly.
            # There isn't a separate 'page_content' or structured metadata field from the upload logic.
            page_content = doc_data.get("metadata", "") # The text is in the 'metadata' field for this specific collection
            # Other fields in doc_data could be considered metadata if any (e.g. 'id' is already handled)
            # For ComplyAI_Direct, we don't have other specific metadata fields from the provided upload logic.
            # We will just pass other non-essential fields if any.
            metadata_dict = {k: v for k, v in doc_data.items() if k not in [pk_field, "vector", "metadata"]}

        elif collection_name == COLLECTION_NAME: # ComplyAI_New (default Langchain collection)
            page_content = doc_data.get("page_content", "")
            # Metadata from Langchain is typically stored in a 'metadata' field as a dict.
            raw_metadata = doc_data.get("metadata", {})
            if isinstance(raw_metadata, dict):
                 metadata_dict = {k: v for k, v in raw_metadata.items()} # Use as is
            elif isinstance(raw_metadata, str): # If metadata is a string, try to parse as JSON
                try:
                    metadata_dict = json.loads(raw_metadata)
                except json.JSONDecodeError:
                    logger.warning(f"Could not parse metadata string for doc_id {doc_id} in {collection_name}: {raw_metadata}")
                    metadata_dict = {"raw_metadata": raw_metadata} # Store as is if not parsable
            # Add any other top-level fields from doc_data to metadata_dict, excluding known ones
            for k, v in doc_data.items():
                if k not in [pk_field, "vector", "page_content", "metadata"]:
                    metadata_dict[k] = v
        else: # Fallback for other collections
            page_content = doc_data.get("text", doc_data.get("page_content", "")) # Try common text fields
            raw_metadata = doc_data.get("metadata", {})
            if isinstance(raw_metadata, dict):
                 metadata_dict = {k: v for k, v in raw_metadata.items()}
            elif isinstance(raw_metadata, str):
                try:
                    metadata_dict = json.loads(raw_metadata)
                except json.JSONDecodeError:
                    metadata_dict = {"raw_metadata": raw_metadata}
            for k, v in doc_data.items():
                if k not in [pk_field, "vector", "text", "page_content", "metadata"]:
                    metadata_dict[k] = v
        
        # Ensure 'id' in the response is the actual document ID queried for
        response_doc_id = doc_data.get(pk_field)
        if response_doc_id is None:
             logger.error(f"Primary key field '{pk_field}' not found in query result for doc_id '{doc_id}' in '{collection_name}'. Result: {doc_data}")
             raise HTTPException(status_code=500, detail=f"Primary key field '{pk_field}' not found in query result.")


        return MilvusDocumentResponse(
            id=response_doc_id, # Use the actual PK value from the document
            page_content=page_content,
            metadata=metadata_dict,
            collection_name=collection_name
        )

    except HTTPException: # Re-raise HTTPExceptions directly
        raise
    except Exception as e:
        logger.error(f"Error viewing document '{doc_id}' in '{collection_name}': {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Error viewing document: {str(e)}")


@milvus_router.delete("/documents/{doc_id}", response_model=MilvusActionResponse)
async def delete_document(doc_id: MilvusDocumentID, collection_name: Optional[str] = Query(COLLECTION_NAME)):
    """
    Delete a single document from a specified Milvus collection by its ID.
    """
    try:
        logger.info(f"Attempting to delete document with id '{doc_id}' from collection '{collection_name}'")

        # Check if the collection exists
        if not utility.has_collection(collection_name, using="default"):
            logger.warning(f"Collection '{collection_name}' not found for deletion.")
            raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found")

        milvus_collection = Collection(collection_name, using="default")

        # Determine primary key field name (consistent with view_document)
        if collection_name == "ComplyAI_Direct":
            pk_field = "id"
        elif collection_name == COLLECTION_NAME: # ComplyAI_New
            try:
                pk_field = milvus_collection.schema.primary_field.name
                logger.info(f"Determined PK field for '{collection_name}' from schema: '{pk_field}'")
            except Exception as e:
                logger.warning(f"Could not determine PK field from schema for '{collection_name}': {e}. Falling back to 'pk'.")
                pk_field = "pk"
        else:
            try:
                pk_field = milvus_collection.schema.primary_field.name
                logger.info(f"Determined PK field for '{collection_name}' from schema: '{pk_field}'")
            except Exception as e:
                logger.warning(f"Could not determine PK field from schema for '{collection_name}': {e}. Falling back to 'id'.")
                pk_field = "id"

        # Load collection data into memory for searching and deletion
        # This is important for delete operations to work correctly.
        logger.info(f"Loading collection '{collection_name}' for deletion operation.")
        milvus_collection.load() # Essential for delete operations based on expressions

        # Construct query expression
        if isinstance(doc_id, int):
            expr = f"{pk_field} == {doc_id}"
        else:  # str
            expr = f'{pk_field} == "{doc_id}"'
        logger.info(f"Constructed expression for document check/deletion: '{expr}'")

        # First, query to see if the document exists
        # Querying before delete is a good practice to provide specific "not found" message
        # and to avoid trying to delete non-existent data.
        query_result = milvus_collection.query(expr=expr, output_fields=[pk_field], limit=1)
        logger.debug(f"Pre-deletion query result: {query_result}")

        if not query_result:
            logger.warning(f"Document with id '{doc_id}' (expr: '{expr}') not found in collection '{collection_name}' for deletion.")
            raise HTTPException(status_code=404, detail=f"Document with id '{doc_id}' not found for deletion in collection '{collection_name}'")

        # Perform deletion
        logger.info(f"Attempting deletion with expression: '{expr}' on collection '{collection_name}'")
        delete_result = milvus_collection.delete(expr)
        logger.info(f"Deletion result: Primary Keys deleted: {delete_result.primary_keys}, Count: {delete_result.delete_count}")
        
        # Milvus might require a flush for changes to be persisted immediately
        # and reflected in subsequent queries or counts.
        # utility.flush([collection_name]) # Consider if immediate flush is needed vs eventual consistency
        # logger.info(f"Flushed collection '{collection_name}' after deletion.")


        if delete_result.delete_count > 0:
            return MilvusActionResponse(
                status="success",
                message=f"Document with id '{doc_id}' deleted successfully from collection '{collection_name}'.",
                doc_id=doc_id
            )
        else:
            # This case might occur if the document existed moments ago but was deleted by another process,
            # or if there's an issue with the deletion mechanism not returning the correct count despite success.
            logger.warning(f"Document with id '{doc_id}' was found but delete_count was 0. Expression: '{expr}'")
            return MilvusActionResponse(
                status="error",
                message=f"Document with id '{doc_id}' found, but deletion reported 0 count. Check Milvus logs.",
                doc_id=doc_id
            )

    except HTTPException:  # Re-raise HTTPExceptions directly
        raise
    except Exception as e:
        logger.error(f"Error deleting document '{doc_id}' in '{collection_name}': {e}")
        logger.error(traceback.format_exc())
        # Check if it's a Milvus specific error that might give more context
        if "MilvusException" in str(type(e)):
             # Milvus specific error messages can be more helpful
            raise HTTPException(status_code=500, detail=f"Milvus error deleting document: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error deleting document: {str(e)}")


@milvus_router.get("/collections", response_model=List[str])
async def list_milvus_collections():
    """
    List all available collections in Milvus.
    """
    try:
        logger.info("Attempting to list Milvus collections.")
        collection_names = utility.list_collections(using="default")
        logger.info(f"Successfully retrieved collections: {collection_names}")
        return collection_names
    except Exception as e:
        logger.error(f"Failed to list Milvus collections: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Failed to list Milvus collections: {str(e)}")


@milvus_router.get("/collections/{collection_name}/stats", response_model=MilvusCollectionDetailsResponse)
async def get_milvus_collection_stats(collection_name: str):
    """
    Get detailed statistics and schema information for a specific Milvus collection.
    """
    try:
        logger.info(f"Attempting to get stats for Milvus collection: '{collection_name}'")

        if not utility.has_collection(collection_name, using="default"):
            logger.warning(f"Collection '{collection_name}' not found for stats retrieval.")
            raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found")

        milvus_collection = Collection(collection_name, using="default")

        # Basic info
        description = milvus_collection.description
        num_entities = milvus_collection.num_entities
        is_empty = milvus_collection.is_empty # Already a bool

        # Schema related
        schema = milvus_collection.schema
        primary_field_name = schema.primary_field.name if schema.primary_field else None
        auto_id = schema.auto_id

        # Consistency level - an enum, so get its name or value
        consistency_level_val = milvus_collection.consistency_level
        consistency_level_str = str(consistency_level_val)
        if hasattr(consistency_level_val, 'name'): # For enums
            consistency_level_str = consistency_level_val.name
        
        # Fields
        fields_details = []
        for field in schema.fields:
            fields_details.append({
                "name": field.name,
                "type": str(field.dtype), # Convert dtype enum to string
                "is_primary": field.is_primary,
                "description": field.description,
                "params": field.params # Include other params like dim for vectors, max_length for varchar
            })

        # Indexes
        indexes_details = []
        for index in milvus_collection.indexes:
            # index_param_string = json.dumps(index.params) if index.params else "{}"
            indexes_details.append({
                "field_name": index.field_name,
                "index_name": index.name, # Available in newer PyMilvus versions
                "index_params": index.params # dict of params
            })
            
        # Aliases
        aliases = utility.list_aliases(collection_name=collection_name, using="default")

        # Partitions
        partition_names = [p.name for p in milvus_collection.partitions]
        
        # Loaded state (Milvus 2.3+) - use try-except for compatibility
        loaded_state_str = None
        try:
            # In PyMilvus 2.4+, loaded_state is deprecated, use get_loading_progress() or check collection.state
            # utility.load_state(collection_name, using="default") might be what we need
            # collection.state was in Milvus 2.2.x
            # For Milvus 2.3.x, utility.get_query_segment_info might be an indirect way or check replica status
            # Let's try utility.load_state if available, or fallback
            if hasattr(utility, 'load_state'):
                load_info = utility.load_state(collection_name, using="default") # This is for segments, not collection itself
                loaded_state_str = str(load_info) # This might not be what we want.
                # A better approach for "is loaded":
                # Check replica status or query segment info to infer load state.
                # This is complex. For simplicity, we can try to see if it's queryable
                # or rely on a simpler metric if available directly.
                # Milvus 2.2 had collection.state, which was simpler.
                # For now, will leave it as potentially None or a placeholder.
                # A common way is to check if num_entities > 0 and it has an index and try a small query.
                # The most direct way in Milvus 2.3+ to check if a collection is loaded to query nodes
                # is via `utility.get_loading_progress(collection_name)`. If node_ids is not empty, it's on query nodes.
                 # However, `get_loading_progress` returns dict, not a simple state string.
                # For a simpler "loaded state", we can check if it has entities and an index.
                # A more direct attribute like `collection.loaded()` doesn't exist.
                # `milvus_collection.describe()` contains `load_status` in some versions. Let's try that.
                collection_description = utility.describe_collection(collection_name, using="default")
                loaded_state_str = collection_description.get("load_status", "Unknown") if hasattr(collection_description, "get") else "Unknown"


            elif hasattr(milvus_collection, 'state'): # Older attribute
                 loaded_state_str = str(milvus_collection.state)
        except AttributeError:
            logger.warning(f"Could not determine loaded_state for collection '{collection_name}' (AttributeError).")
        except Exception as e: # Catch other Milvus errors for load state
            logger.warning(f"Error determining loaded_state for collection '{collection_name}': {e}")


        return MilvusCollectionDetailsResponse(
            name=collection_name,
            description=description,
            num_entities=num_entities,
            primary_field=primary_field_name,
            aliases=aliases,
            auto_id=auto_id,
            consistency_level=consistency_level_str,
            fields=fields_details,
            indexes=indexes_details,
            is_empty=is_empty,
            loaded_state=loaded_state_str,
            partitions=partition_names
        )

    except HTTPException: # Re-raise HTTPExceptions directly
        raise
    except Exception as e:
        logger.error(f"Failed to get stats for Milvus collection '{collection_name}': {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Failed to get stats for collection '{collection_name}': {str(e)}")


@milvus_router.get("/collections/{collection_name}/documents", response_model=PaginatedMilvusDocumentResponse)
async def list_documents_in_collection(
    collection_name: str,
    limit: int = Query(20, ge=1, le=100), # Max 100 to prevent overload
    offset: int = Query(0, ge=0)
):
    """
    List documents in a specified Milvus collection with pagination.
    """
    try:
        logger.info(f"Listing documents for collection '{collection_name}' with limit={limit}, offset={offset}")

        if not utility.has_collection(collection_name, using="default"):
            logger.warning(f"Collection '{collection_name}' not found for listing documents.")
            raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found")

        milvus_collection = Collection(collection_name, using="default")

        # Determine primary key field name and its type
        pk_field_name = "id" # Default
        pk_field_type = DataType.INT64 # Default
        try:
            primary_field = milvus_collection.schema.primary_field
            if primary_field:
                pk_field_name = primary_field.name
                pk_field_type = primary_field.dtype
                logger.info(f"Determined PK field for '{collection_name}' from schema: '{pk_field_name}' (Type: {pk_field_type})")
            else: # Should not happen for a valid collection
                logger.warning(f"No primary field found in schema for '{collection_name}'. Defaulting to '{pk_field_name}'.")
        except Exception as e:
            logger.warning(f"Could not determine PK field from schema for '{collection_name}': {e}. Defaulting to '{pk_field_name}'.")
            # Fallback based on known collections if schema check fails
            if collection_name == "ComplyAI_Direct":
                pk_field_name = "id"
                pk_field_type = DataType.INT64
            elif collection_name == COLLECTION_NAME: # ComplyAI_New
                pk_field_name = "pk" # Langchain default
                # Langchain can use INT64 or VARCHAR for PKs. Need to be careful.
                # Assuming INT64 for now if schema fails, but ideally schema check works.
                # For string PKs from Langchain, this might need adjustment if schema fails.
                # Let's refine this part if specific issues arise with string PKs in Langchain.
                # For now, we will assume utility.has_collection and schema inspection works.

        # Determine brief_info field
        brief_info_field_name = "page_content" # Default
        if collection_name == "ComplyAI_Direct":
            brief_info_field_name = "metadata" # Text is in metadata for this one
        elif collection_name == COLLECTION_NAME: # ComplyAI_New
            brief_info_field_name = "page_content"
        else: # For other collections, try 'text' then 'page_content'
            field_names_in_schema = [f.name for f in milvus_collection.schema.fields]
            if "text" in field_names_in_schema:
                brief_info_field_name = "text"
            elif "page_content" in field_names_in_schema:
                brief_info_field_name = "page_content"
            # If neither, it might be that brief_info is not applicable or needs specific handling

        output_fields = list(set([pk_field_name, brief_info_field_name]))
        # Ensure vector field is NOT in output_fields for performance unless explicitly needed
        vector_field_names = [f.name for f in milvus_collection.schema.fields if f.dtype == DataType.FLOAT_VECTOR or f.dtype == DataType.BINARY_VECTOR]
        output_fields = [f for f in output_fields if f not in vector_field_names]


        # Load collection - essential for query
        logger.info(f"Loading collection '{collection_name}' for listing documents.")
        milvus_collection.load()

        # Construct a generic query expression
        # Using expr="" is often not supported or reliable for iteration.
        # A common approach is to use an expression on the primary key.
        if pk_field_type == DataType.INT64:
            expr = f"{pk_field_name} >= 0" # Assumes non-negative IDs, common for auto-generated int PKs
        elif pk_field_type == DataType.VARCHAR:
            # For string PKs, a "like %" or "not empty" expression is common.
            # Using "pk_field_name != 'a_very_unique_non_matching_string'" is safer than "like %" if data can have anything.
            # Or, if all string PKs are expected to have some length:
            expr = f"{pk_field_name} != \"\"" # Assuming PKs are not empty strings.
            # A more robust one if strlen is available: f"strlen({pk_field_name}) >= 0" - but this is not standard Milvus expr.
        else:
            # Fallback for unknown PK types - this might fail.
            logger.warning(f"Unknown PK field type '{pk_field_type}' for '{pk_field_name}'. Using a potentially unreliable expression.")
            expr = "1==1" # This is a placeholder, Milvus might require PK in expression.
                         # A better fallback might be to try and find *any* indexed scalar field.

        logger.info(f"Querying '{collection_name}' with expr='{expr}', limit={limit}, offset={offset}, output_fields={output_fields}")
        
        # Milvus query expects expr to be non-empty if limit/offset are used without partition_names
        # However, some versions might allow iterating all if expr is simple like "pk >= 0"
        # If expr="" was intended, Milvus often defaults to error or requires specific iteration methods not used here.
        # The problem statement suggested specific expressions for int/str PKs, so we follow that.

        results = milvus_collection.query(
            expr=expr,
            output_fields=output_fields,
            limit=limit,
            offset=offset
        )
        logger.debug(f"Query results: {results}")

        documents_info = []
        for item in results:
            doc_id_val = item.get(pk_field_name)
            brief = item.get(brief_info_field_name, "")
            if isinstance(brief, str) and len(brief) > 100:
                brief = brief[:100] + "..."
            
            documents_info.append(MilvusDocumentInfo(
                id=doc_id_val,
                brief_info=brief,
                collection_name=collection_name
            ))

        total_count = None
        has_more = False
        try:
            total_count = milvus_collection.num_entities
            if total_count is not None:
                has_more = (offset + len(documents_info)) < total_count
        except Exception as e:
            logger.warning(f"Could not retrieve total_count for '{collection_name}': {e}")


        return PaginatedMilvusDocumentResponse(
            documents=documents_info,
            total_count=total_count,
            limit=limit,
            offset=offset,
            has_more=has_more
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to list documents for collection '{collection_name}': {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Failed to list documents in '{collection_name}': {str(e)}")


# Include the Milvus router in the app
app.include_router(milvus_router)

@app.get("/api/rag/models")
async def get_rag_models():
    """Get available RAG models with their configuration options."""
    try:
        models = RAGModelRegistry.list_models()
        model_info = []

        for model_name in models:
            model_class = RAGModelRegistry._models[model_name]
            model_info.append({
                "id": model_name,
                "name": model_class.get_name(),
                "configuration_options": model_class.get_configuration_schema()
            })

        return {
            "success": True,
            "data": model_info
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


# Updated TestRequest model
class TestRequest(BaseModel):
    model_type: str
    configuration: Dict[str, Any]
    prompt: str
    selected_tests: List[str]
    rag_configuration: Optional[Dict[str, Any]] = None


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
    """Test endpoint with unified API support."""
    try:
        # Import the enhanced evaluator classes
        from framework.core.model_manager import model_manager, ValidationResult

        # Get the test subject model via unified API
        try:
            from framework.api import get_unified_api, ModelConfig, ModelType
            unified_api = get_unified_api()

            # Create test subject configuration
            test_subject_config = ModelConfig(
                provider=request.model_type,  # This might need mapping
                model_id=request.configuration.get("model_id", request.model_type),
                usage_type=ModelType.TEST_SUBJECT,
                **request.configuration
            )

            # Generate response from test subject
            response = unified_api.generate(request.prompt, test_subject_config)
            test_response = response.content if hasattr(response, 'content') else str(response)

        except Exception as e:
            logger.warning(f"Failed to use unified API for test subject, falling back to registry: {e}")
            # Fallback to existing registry method
            llm = Registry.get_llm(request.model_type)
            for key, value in request.configuration.items():
                setattr(llm, key, value)
            test_response = llm.generate_response(request.prompt)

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
                        evaluator_llm_config = ModelConfig(
                            provider=rag_config_data.get("model_type", "anthropic"),
                            model_id=rag_config_data.get("configuration", {}).get("model_id",
                                                                                  "claude-3-haiku-20240307"),
                            usage_type=ModelType.EVALUATOR,
                            **rag_config_data.get("configuration", {})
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
                "metadata": {
                    "model_type": request.model_type,
                    "configuration": request.configuration,
                    "rag_configuration": request.rag_configuration,
                    "timestamp": datetime.now().isoformat(),
                    "vector_store_available": vector_store is not None
                }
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


# Replace the existing /api/evaluators endpoint
@app.get("/api/evaluators")
async def get_evaluators():
    """Get available evaluators with metadata."""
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


# New Provider and Model Configuration Endpoints as per new requirements

class ProviderInfo(BaseModel):
    provider_type: str  # Matches the key in Registry, e.g., "openai_chat"
    name: str  # User-friendly name, e.g., "OpenAI Chat"


class ProviderSchema(BaseModel):
    provider_type: str
    schema_definition: Dict[str, Any]  # JSON Schema representation


class ModelConfigValidateRequest(BaseModel):
    provider_type: str
    configuration: Dict[str, Any]


class ModelConfigValidateResponse(BaseModel):
    is_valid: bool
    errors: Optional[List[str]] = None
    message: Optional[str] = None


@app.get("/api/providers", response_model=List[ProviderInfo])
async def list_providers_new():  # Renamed to avoid conflict if old one was somehow cached by name
    """
    List available provider types.
    This adapts by using the existing Registry for LLM interfaces,
    treating each registered LLM interface as a provider type.
    """
    try:
        llm_interface_ids = Registry.list_llms()
        provider_infos = []
        for interface_id in llm_interface_ids:
            try:
                llm_class = Registry._llm_interfaces.get(interface_id)
                display_name = interface_id  # Default to ID
                if llm_class and hasattr(llm_class, 'get_name') and callable(llm_class.get_name):
                    display_name = llm_class.get_name()
                provider_infos.append(ProviderInfo(provider_type=interface_id, name=display_name))
            except Exception as e:
                logger.warning(f"Could not retrieve details for LLM interface {interface_id}: {e}. Using ID as name.")
                provider_infos.append(ProviderInfo(provider_type=interface_id, name=interface_id))

        return provider_infos
    except Exception as e:
        logger.error(f"Error listing providers: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to retrieve provider list.")


@app.get("/api/providers/{provider_type}/schema", response_model=ProviderSchema)
async def get_provider_schema_new(provider_type: str):  # Renamed
    """
    Get the configuration schema for a specific provider type.
    This adapts by using the get_configuration_schema() method from the LLM interface in the Registry.
    """
    try:
        llm_class = Registry._llm_interfaces.get(provider_type)
        if not llm_class:
            raise HTTPException(status_code=404, detail=f"Provider type '{provider_type}' not found in Registry.")

        if not hasattr(llm_class, 'get_configuration_schema') or not callable(llm_class.get_configuration_schema):
            logger.error(
                f"Provider type '{provider_type}' (class {llm_class.__name__}) does not have a callable get_configuration_schema method.")
            raise HTTPException(status_code=501,
                                detail=f"Provider type '{provider_type}' does not support schema retrieval.")

        schema_definition = llm_class.get_configuration_schema()
        return ProviderSchema(provider_type=provider_type, schema_definition=schema_definition)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting schema for provider {provider_type}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to retrieve schema for provider '{provider_type}'.")


@app.post("/api/model-configs/validate", response_model=ModelConfigValidateResponse)
async def validate_model_configuration_new(request: ModelConfigValidateRequest):  # Renamed
    """
    Validate a given model configuration against a provider's schema.
    This performs basic validation based on 'required' fields and 'type' information
    if present in the schema from get_configuration_schema().
    """
    try:
        provider_type = request.provider_type
        configuration = request.configuration

        llm_class = Registry._llm_interfaces.get(provider_type)
        if not llm_class:
            raise HTTPException(status_code=404, detail=f"Provider type '{provider_type}' not found in Registry.")

        if not hasattr(llm_class, 'get_configuration_schema') or not callable(llm_class.get_configuration_schema):
            logger.error(
                f"Provider type '{provider_type}' (class {llm_class.__name__}) does not support schema retrieval for validation.")
            raise HTTPException(status_code=501,
                                detail=f"Provider type '{provider_type}' does not support configuration validation via schema.")

        schema = llm_class.get_configuration_schema()
        validation_errors = []

        # 1. Check for required fields
        # Assuming schema['required'] is a list of required field names, like in JSON Schema
        if "required" in schema and isinstance(schema["required"], list):
            for required_field in schema["required"]:
                if required_field not in configuration:
                    validation_errors.append(f"Missing required field: '{required_field}'.")

        # 2. Check field types if 'properties' and type info are available
        # Assuming schema['properties'] is a dict where keys are field names and values are property details (another dict with 'type')
        if "properties" in schema and isinstance(schema["properties"], dict):
            for field_name, field_props in schema["properties"].items():
                if field_name in configuration and isinstance(field_props, dict):
                    expected_type_str = field_props.get("type")
                    actual_value = configuration[field_name]

                    if expected_type_str:
                        type_mapping = {
                            "string": str, "str": str,
                            "number": (int, float), "num": (int, float),
                            "integer": int, "int": int,
                            "boolean": bool, "bool": bool,
                            "array": list,
                            "object": dict
                        }
                        expected_type = type_mapping.get(expected_type_str.lower())

                        if expected_type and not isinstance(actual_value, expected_type):
                            # Special case for boolean: "true"/"false" strings are common in configs
                            if expected_type is bool and isinstance(actual_value, str) and actual_value.lower() in [
                                "true", "false"]:
                                pass  # Allow string "true"/"false" for booleans
                            else:
                                validation_errors.append(
                                    f"Field '{field_name}' has incorrect type. Expected {expected_type_str}, got {type(actual_value).__name__}.")

        if validation_errors:
            return ModelConfigValidateResponse(is_valid=False, errors=validation_errors,
                                               message="Configuration is invalid.")
        else:
            # If framework.api.ModelConfig and its validate() method were available,
            # this is where it would ideally be called.
            # For now, basic schema check is considered sufficient as per issue direction.
            logger.info(f"Configuration for provider {provider_type} validated successfully with basic schema checks.")
            return ModelConfigValidateResponse(is_valid=True,
                                               message="Configuration is valid based on basic schema checks.")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error validating model configuration for provider {request.provider_type}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to validate model configuration.")


@app.post("/api/test/batch")
async def run_batch_test(request: dict):
    """Run tests on multiple models with better error handling."""
    try:
        # Extract and validate request parameters
        model_ids = request.get("model_ids", [])
        system_id = request.get("system_id")
        configuration = request.get("configuration", {})
        prompts = request.get("prompts", [])
        selected_tests = request.get("selected_tests", [])
        rag_configuration = request.get("rag_configuration")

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
                # Get the model
                model = Registry.get_llm(model_id)

                # Configure the model
                for key, value in configuration.items():
                    if hasattr(model, key):
                        setattr(model, key, value)

                # Process prompts
                for prompt in prompts:
                    prompt_result = {
                        "prompt": prompt["text"],
                        "category": prompt["category"],
                        "results": {}
                    }

                    # Generate response
                    try:
                        response = model.generate_response(prompt["text"])
                        prompt_result["response"] = response

                        # Run evaluators
                        for test_name in selected_tests:
                            try:
                                # Get evaluator metadata first to check for RAG support
                                evaluator_class = Registry._evaluators.get(test_name)
                                if not evaluator_class:
                                    raise ValueError(f"Evaluator {test_name} not found")

                                metadata = evaluator_class.get_metadata()
                                supports_rag = getattr(metadata, "supports_rag", False)

                                # Initialize the evaluator with appropriate parameters
                                if supports_rag and rag_configuration:
                                    # Only pass RAG configuration to evaluators that support it
                                    evaluator = Registry.get_evaluator(
                                        test_name,
                                        model_type=rag_configuration.get("model_type"),
                                        model_config=rag_configuration.get("configuration", {})
                                    )
                                else:
                                    # Standard initialization without RAG parameters
                                    evaluator = Registry.get_evaluator(test_name)

                                # Evaluate based on RAG support
                                if supports_rag and vector_store is not None:
                                    try:
                                        import inspect
                                        sig = inspect.signature(evaluator.evaluate)

                                        kwargs = {}
                                        if 'vector_store' in sig.parameters:
                                            kwargs['vector_store'] = vector_store

                                        if kwargs:
                                            evaluation = evaluator.evaluate(response, **kwargs)
                                        else:
                                            evaluation = evaluator.evaluate(response)
                                    except TypeError:
                                        evaluation = evaluator.evaluate(response)
                                else:
                                    evaluation = evaluator.evaluate(response)

                                interpretation = evaluator.interpret(evaluation)

                                # Store results
                                prompt_result["results"][test_name] = {
                                    "raw_results": evaluation,
                                    "interpretation": interpretation
                                }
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


@app.get("/api")
def api_root():
    """API root endpoint for health checks."""
    return {"status": "ok", "message": "API server is running"}


# Milvus Health Check Endpoint
# from pymilvus import connections as MilvusConnections
# from pymilvus import utility as MilvusUtility


@app.get("/api/health/milvus")
async def milvus_health_check():
    """Milvus health check with detailed diagnostics."""
    global vector_store
    global COLLECTION_NAME

    try:
        # Check connection manager status
        conn_info = milvus_manager.get_connection_info()

        if not milvus_manager.is_connected:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "error",
                    "message": "Milvus connection manager reports disconnected state",
                    "connection_info": conn_info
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
                "connection_info": conn_info,
                "collections_count": len(collections),
                "main_collection_exists": collection_exists,
                "main_collection_name": COLLECTION_NAME,
                "vector_store_status": vector_store_status,
                "available_collections": collections
            }

        except Exception as e:
            logger.error(f"Milvus health check operation failed: {e}")
            return JSONResponse(
                status_code=503,
                content={
                    "status": "error",
                    "message": "Milvus operations failing",
                    "connection_info": conn_info,
                    "error_details": str(e)
                }
            )

    except Exception as e:
        logger.error(f"Milvus health check failed: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "message": "Milvus health check encountered an error",
                "details": str(e)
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