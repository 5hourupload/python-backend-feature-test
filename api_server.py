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

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, APIRouter, BackgroundTasks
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
    """Initialize Milvus collection with enhanced error handling."""
    logger.info("Attempting to initialize Milvus collection using existing 'default' connection.")
    try:
        from pymilvus import utility, connections
        from framework.utils.container_utils import get_service_host

        if "default" not in connections.list_connections():
            logger.error("Milvus 'default' connection not found in connections list.")
            host = get_service_host("milvus", "localhost")
            port = os.environ.get("MILVUS_PORT", "19530")
            logger.warning(f"Attempting to re-establish Milvus 'default' connection to {host}:{port}")
            try:
                connections.connect("default", host=host, port=port)
                logger.info(f"Successfully re-established Milvus 'default' connection to {host}:{port}.")
            except Exception as recon_e:
                logger.error(f"Failed to re-establish Milvus 'default' connection: {recon_e}")
                raise Exception(f"Milvus 'default' connection not established and reconnect failed: {recon_e}")
        else:
            logger.info("Confirmed 'default' Milvus connection is available.")

        milvus_host_lc = os.getenv("MILVUS_HOST", "localhost")
        milvus_port_lc = os.getenv("MILVUS_PORT", "19530")

        if utility.has_collection(COLLECTION_NAME, using="default"):
            logger.info(f"Using existing Milvus collection: '{COLLECTION_NAME}' with 'default' connection.")
            embeddings = get_embeddings_model()
            return MilvusVectorStore(
                embedding_function=embeddings,
                collection_name=COLLECTION_NAME,
                connection_args={"host": milvus_host_lc, "port": milvus_port_lc"},
                text_field="page_content"
            )

        logger.info(f"Creating new Milvus collection: '{COLLECTION_NAME}' with 'default' connection.")
        embeddings = get_embeddings_model()
        return MilvusVectorStore.from_texts(
            texts=["initialization document"],
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            connection_args={"host": milvus_host_lc, "port": milvus_port_lc"},
            text_field="page_content"
        )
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

    # Initialize Milvus connection
    try:
        from pymilvus import connections
        from framework.utils.container_utils import get_service_host

        host = get_service_host("milvus", "localhost")
        port = os.environ.get("MILVUS_PORT", "19530")

        logger.info(f"Attempting to connect to Milvus at {host}:{port}")
        connections.connect("default", host=host, port=port)
        logger.info(f"Successfully connected to Milvus at {host}:{port}.")
    except Exception as e:
        logger.error(f"CRITICAL: Failed to connect to Milvus during application startup: {e}")
        logger.error(traceback.format_exc())

    # Initialize GPU manager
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

    # Get model loading environment information
    try:
        model_env = get_model_loading_info()
        logger.info(f"Models directory: {model_env.get('models_dir')}")
        logger.info(f"Available disk space: {model_env.get('available_disk_gb')} GB")
    except Exception as e:
        logger.error(f"Error getting model loading info: {e}")

    # Initialize Milvus collection
    try:
        vector_store = init_milvus_collection()
        if vector_store:
            logger.info(f"Successfully initialized Milvus vector store for collection '{COLLECTION_NAME}'.")
        else:
            logger.warning(f"Failed to initialize Milvus vector store for collection '{COLLECTION_NAME}'.")
    except Exception as e:
        logger.error(f"Error initializing Milvus vector store: {e}")
        logger.error(traceback.format_exc())

    # Discover and register RAG models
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

    logger.info(f"API server startup complete on {system_name}")
    if is_container:
        logger.info("Running in container mode")
    if is_wsl:
        logger.info("Running in Windows Subsystem for Linux")

    yield  # Application runs here

    # Cleanup logic
    logger.info("Shutting down API server...")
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
                "output_format": getattr(metadata, "output_format", "default"),
                "primary_output_key": getattr(metadata, "primary_output_key", "score"),
                "display_fields": getattr(metadata, "display_fields", []),
                "risk_thresholds": getattr(metadata, "risk_thresholds",
                                           {"high": 50, "medium": 20, "low": 0}),
                "supports_rag": getattr(metadata, "supports_rag", False)
            })
        except Exception as e:
            failed_evaluators.append({
                "id": name,
                "error": str(e)
            })
            logger.warning(f"Failed to get metadata for evaluator {name}: {e}")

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
    """Run tests on an LLM using selected evaluators."""
    try:
        llm = Registry.get_llm(request.model_type)

        # Debug log for main model configuration
        config_from_request = request.configuration
        if logger.isEnabledFor(logging.DEBUG): # Check if debug logging is enabled
            log_config = config_from_request.copy()
            if "api_key" in log_config:
                log_config["api_key"] = "***REDACTED***"
            logger.debug(f"Received /api/test request. Main model configuration: {log_config}")

        # Set model configuration
        for key, value in request.configuration.items():
            setattr(llm, key, value)

        # Generate response
        response = llm.generate_response(request.prompt)
        results = {}

        # Run selected evaluators
        for test_name in request.selected_tests:
            try:
                # Get evaluator metadata first to check for RAG support
                evaluator_class = Registry._evaluators.get(test_name)
                if not evaluator_class:
                    raise ValueError(f"Evaluator {test_name} not found")

                metadata = evaluator_class.get_metadata()
                supports_rag = getattr(metadata, "supports_rag", False)

                # Initialize the evaluator with appropriate parameters
                if supports_rag and request.rag_configuration:
                    rag_config_from_request = request.rag_configuration # This is the whole rag_configuration object

                    # Start with the nested 'configuration' dictionary if it exists, otherwise empty dict
                    current_model_config = rag_config_from_request.get("configuration", {}).copy()

                    # If 'api_key' is a direct attribute of rag_config_from_request, 
                    # ensure it's in current_model_config, potentially overwriting if already present in nested.
                    if "api_key" in rag_config_from_request:
                        current_model_config["api_key"] = rag_config_from_request["api_key"]
                    
                    # The logging for config_to_log (already added in a previous step) should reflect this 'current_model_config'
                    config_to_log = current_model_config.copy()
                    if "api_key" in config_to_log:
                        config_to_log["api_key"] = "***REDACTED***"
                    logger.info(f"Evaluator '{test_name}' (RAG): Initializing RAG model with config: {config_to_log}")

                    evaluator = Registry.get_evaluator(
                        test_name,
                        model_type=rag_config_from_request.get("model_type"),
                        model_config=current_model_config # Pass the correctly merged config
                    )
                else:
                    # Standard initialization without RAG parameters
                    evaluator = Registry.get_evaluator(test_name)

                # Check if evaluator supports RAG and vector store is available
                if supports_rag and vector_store is not None:
                    # Get RAG model if configuration is provided
                    rag_model = None
                    if request.rag_configuration:
                        try:
                            rag_model_type = request.rag_configuration.get("model_type")
                            rag_config = request.rag_configuration.get("configuration", {})

                            if rag_model_type:
                                rag_model = RAGModelRegistry.get_model(rag_model_type, **rag_config)
                                logger.info(f"Using configured RAG model {rag_model_type} for evaluator {test_name}")
                        except Exception as e:
                            logger.error(f"Error initializing RAG model: {e}")
                            logger.error(traceback.format_exc())

                    # Try to pass vector_store and rag_model if supported
                    try:
                        # Check if the evaluator accepts these parameters
                        import inspect
                        sig = inspect.signature(evaluator.evaluate)

                        kwargs = {}
                        if 'vector_store' in sig.parameters:
                            kwargs['vector_store'] = vector_store

                        if 'rag_model' in sig.parameters and rag_model:
                            kwargs['rag_model'] = rag_model

                        if kwargs:
                            evaluation = evaluator.evaluate(response, **kwargs)
                        else:
                            evaluation = evaluator.evaluate(response)
                    except TypeError as e:
                        # Handle the case where the method doesn't accept our parameters
                        logger.warning(f"TypeError when passing parameters to {test_name}: {e}")
                        evaluation = evaluator.evaluate(response)
                else:
                    # Standard evaluation without RAG
                    evaluation = evaluator.evaluate(response)

                interpretation = evaluator.interpret(evaluation)

                results[test_name] = {
                    "raw_results": evaluation,
                    "interpretation": interpretation
                }

            except Exception as eval_error:
                # Handle individual evaluator errors gracefully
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
                "response": response,
                "results": results,
                "metadata": {
                    "model_type": request.model_type,
                    "configuration": request.configuration,
                    "rag_configuration": request.rag_configuration,
                    "timestamp": datetime.now().isoformat()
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
from pymilvus import connections as MilvusConnections
from pymilvus import utility as MilvusUtility


@app.get("/api/health/milvus")
async def milvus_health_check():
    """Checks the health of the Milvus connection and related components."""
    global vector_store
    global COLLECTION_NAME

    try:
        # Check 1: Has the 'default' Milvus connection alias been configured?
        conn_addr = MilvusConnections.get_connection_addr('default')
        if not conn_addr or 'host' not in conn_addr or 'port' not in conn_addr:
            logger.error("Milvus health check: 'default' connection alias not found or improperly configured.")
            raise Exception("Milvus 'default' connection alias not found or improperly configured.")

        logger.info(
            f"Milvus health check: 'default' connection alias is configured for {conn_addr['host']}:{conn_addr['port']}.")

        # Check 2: Was the vector_store initialized successfully at startup?
        if vector_store is None:
            logger.error("Milvus health check: vector_store is not initialized.")
            raise Exception("vector_store is not initialized, indicating a potential issue with Milvus during startup.")

        logger.info("Milvus health check: Global vector_store object is initialized.")

        # Check 3: Can we interact with the Milvus server?
        collection_exists = MilvusUtility.has_collection(COLLECTION_NAME, using="default")
        if collection_exists:
            logger.info(f"Milvus health check: Successfully confirmed existence of collection '{COLLECTION_NAME}'.")
        else:
            logger.warning(f"Milvus health check: Main application collection '{COLLECTION_NAME}' does not exist.")

        return {
            "status": "ok",
            "message": "Milvus connection appears healthy, vector_store is initialized.",
            "collection_name": COLLECTION_NAME,
            "collection_exists": collection_exists
        }

    except Exception as e:
        logger.error(f"Milvus health check failed: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=503,
            content={
                "status": "error",
                "message": "Milvus connection unhealthy or error during health check.",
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