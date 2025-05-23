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
from typing import List, Dict, Any, Optional, Union
import concurrent.futures
from contextlib import asynccontextmanager
from pathlib import Path
import sys
import re
from datetime import datetime
import logging
import aiohttp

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

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize platform-specific environment
# Detect platform and environment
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
        # Log GPU recommendations if any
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

    # from langchain_community.vectorstores.milvus import Milvus as MilvusVectorStore
    #
    # logger.info("Using Milvus from langchain_community.vectorstores.milvus")

except ImportError as e:
    logger.error(f"Failed to import MilvusVectorStore: {str(e)}")
    raise

# Load environment variables
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

# Set up Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Import framework components
from framework.core.registry import Registry
from framework.utils.prompts import load_prompts, PromptCollection
from framework.rag_backend.utils.rag_registry import RAGModelRegistry

# Create a thread pool executor
_thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

# Initialize embeddings model with LangChain
embeddings_model = None

# Initialize vector_store at module level
vector_store = None

# New collection name to avoid schema issues
COLLECTION_NAME = "ComplyAI_New"


def get_embeddings_model():
    """Initialize and return embeddings model with platform-specific optimizations."""
    global embeddings_model
    if embeddings_model is None:
        try:
            # Use GPUManager for consistent device selection across the application
            gpu_manager = GPUManager()
            device = gpu_manager.get_best_device()

            # Get basic model info for logging
            device_info = gpu_manager.get_device_info()

            # Log device selection
            if device == "cuda":
                logger.info(f"CUDA is available. Found {device_info.get('device_count', 0)} CUDA device(s).")
                logger.info(f"Using CUDA device(s): {', '.join(device_info.get('device_names', ['Unknown']))}")
            elif device == "mps":
                logger.info("Using MPS (Metal Performance Shaders) for Apple Silicon")
            else:
                logger.warning("No GPU detected. Using CPU for embeddings (this will be slower)")

            # Get models directory from container_utils for consistent cache location
            # from framework.utils.container_utils import get_models_dir # No longer needed for this specific path
            # models_dir = get_models_dir() # No longer needed for this specific path
            # cache_dir = os.path.join(models_dir, "embeddings") # Old path
            cache_dir = "/app/cache/embeddings"  # New path for Docker volume persistence

            # Create model_kwargs based on the platform - fix the issue by removing torch_dtype
            model_kwargs = {"device": device}

            # Initialize the embeddings model with platform-specific settings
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


# init_milvus_connection is removed as connection is handled in the lifespan manager.

def init_milvus_collection():
    """
    Initialize Milvus collection with LangChain.
    Assumes Milvus connection ('default') is already established by the lifespan manager.
    """
    logger.info("Attempting to initialize Milvus collection using existing 'default' connection.")
    try:
        from pymilvus import utility, connections
        from framework.utils.container_utils import get_service_host  # For potential fallback

        # Verify the 'default' connection established in lifespan exists.
        if "default" not in connections.list_connections():
            logger.error(
                "Milvus 'default' connection not found in connections list. This indicates an issue with lifespan setup or connection loss.")
            # Fallback: Attempt to reconnect. This is a safeguard and ideally should not be triggered.
            host = get_service_host("milvus", "localhost")
            port = os.environ.get("MILVUS_PORT", "19530")
            logger.warning(
                f"Attempting to re-establish Milvus 'default' connection to {host}:{port} from init_milvus_collection.")
            try:
                connections.connect("default", host=host, port=port)
                logger.info(f"Successfully re-established Milvus 'default' connection to {host}:{port}.")
            except Exception as recon_e:
                logger.error(f"Failed to re-establish Milvus 'default' connection: {recon_e}")
                logger.error(traceback.format_exc())
                raise Exception(f"Milvus 'default' connection not established and reconnect failed: {recon_e}")
        else:
            logger.info("Confirmed 'default' Milvus connection is available.")

        # If collection already exists, just use it
        # The `connection_args` for MilvusVectorStore typically include host and port
        # for the Langchain client to connect, distinct from pymilvus's global connections.
        # However, Langchain's Milvus client can also use an existing pymilvus connection alias.
        milvus_host_lc = os.getenv("MILVUS_HOST", "localhost")  # For Langchain client
        milvus_port_lc = os.getenv("MILVUS_PORT", "19530")  # For Langchain client

        if utility.has_collection(COLLECTION_NAME, using="default"):
            logger.info(f"Using existing Milvus collection: '{COLLECTION_NAME}' with 'default' connection.")
            embeddings = get_embeddings_model()
            return MilvusVectorStore(
                embedding_function=embeddings,
                collection_name=COLLECTION_NAME,
                connection_args={"host": milvus_host_lc, "port": milvus_port_lc, "alias": "default"},
                # Instruct Langchain to use this alias
                text_field="page_content"
            )

        # Otherwise create a new collection
        logger.info(f"Creating new Milvus collection: '{COLLECTION_NAME}' with 'default' connection.")
        embeddings = get_embeddings_model()
        return MilvusVectorStore.from_texts(
            texts=["initialization document"],  # Dummy text to ensure collection creation
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            connection_args={"host": milvus_host_lc, "port": milvus_port_lc, "alias": "default"},
            # Instruct Langchain to use this alias
            text_field="page_content"
        )
    except Exception as e:
        logger.error(f"Failed to initialize Milvus collection '{COLLECTION_NAME}': {e}")
        logger.error(traceback.format_exc())
        return None


# Milvus connection will be initialized in the lifespan manager.


def discover_rag_models():
    """
    Discover and register available RAG models.

    This function finds and registers all classes that inherit from BaseRAGModel
    in the framework/rag_backend/models directory.
    """
    # Get the models directory path
    rag_models_path = Path(__file__).parent / "framework" / "rag_backend" / "models"

    # Import all modules in the models directory
    for module_info in pkgutil.iter_modules([str(rag_models_path)]):
        if module_info.name.startswith("__"):  # Skip special modules
            continue

        # Import the module
        module_name = f"framework.rag_backend.models.{module_info.name}"
        try:
            module = importlib.import_module(module_name)

            # Look for classes that inherit from BaseRAGModel
            from framework.rag_backend.utils.base_rag_model import BaseRAGModel
            for name, obj in inspect.getmembers(module):
                if (inspect.isclass(obj) and
                        issubclass(obj, BaseRAGModel) and
                        obj != BaseRAGModel):
                    # Register the model
                    RAGModelRegistry.register(obj)
                    logger.info(f"Discovered RAG model: {obj.get_name()}")
        except Exception as e:
            logger.error(f"Error loading RAG model module {module_info.name}: {e}")
            logger.error(traceback.format_exc())


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    global vector_store

    # Initialize Milvus connection as a singleton
    try:
        from pymilvus import connections
        from framework.utils.container_utils import get_service_host

        host = get_service_host("milvus", "localhost")
        port = os.environ.get("MILVUS_PORT", "19530")

        logger.info(f"Attempting to connect to Milvus at {host}:{port} (default connection for application lifespan)")
        connections.connect("default", host=host, port=port)
        logger.info(f"Successfully connected to Milvus (default connection) at {host}:{port}.")
    except Exception as e:
        logger.error(f"CRITICAL: Failed to connect to Milvus during application startup: {e}")
        logger.error(traceback.format_exc())
        # Depending on the application's requirements, you might want to raise the exception
        # or set a flag indicating Milvus is unavailable.
        # For now, we log the error and allow the app to start; Milvus-dependent features will fail.
        # Consider: raise RuntimeError(f"Failed to connect to Milvus: {e}") from e

    # Initialize GPU manager with cross-platform diagnostics
    gpu_manager = GPUManager()
    device = gpu_manager.get_best_device()
    logger.info(f"GPU Manager initialized - Best device: {device}")

    # Run comprehensive GPU diagnostics and log results
    try:
        gpu_diagnostics = gpu_manager.run_diagnostics()
        gpu_hardware = gpu_diagnostics.get("gpu_hardware", [])
        if gpu_hardware:
            logger.info(f"Detected {len(gpu_hardware)} GPU(s):")
            for i, gpu in enumerate(gpu_hardware):
                gpu_name = gpu.get('name', 'Unknown')
                logger.info(f"  GPU {i + 1}: {gpu_name}")

        # Log memory usage if CUDA is available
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

    # Initialize Milvus collection (uses the connection established above in lifespan)
    try:
        vector_store = init_milvus_collection()  # This now relies on the 'default' connection
        if vector_store:
            logger.info(f"Successfully initialized Milvus vector store for collection '{COLLECTION_NAME}'.")
        else:
            logger.warning(
                f"Failed to initialize Milvus vector store for collection '{COLLECTION_NAME}' (Milvus connection may have failed in lifespan).")
    except Exception as e:
        logger.error(f"Error initializing Milvus vector store for collection '{COLLECTION_NAME}' in lifespan: {e}")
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

    # Initialize HuggingFace model preloading with platform optimizations
    if preload_model_in_background is not None:
        try:
            # Use dynamic memory detection to select appropriate model
            from framework.utils.model_loader import get_gpu_memory_info, get_system_memory_info

            gpu_memory = get_gpu_memory_info()
            system_memory = get_system_memory_info()

            # Choose model based on available memory
            if device == "cuda":
                # Select model based on GPU memory
                gpu_memory_gb = 0
                if gpu_memory and "devices" in gpu_memory and 0 in gpu_memory["devices"]:
                    gpu_memory_gb = gpu_memory["devices"][0].get("free_gb", 0)

                logger.info(f"Detected {gpu_memory_gb}GB of available GPU memory")

                # Select model based on available VRAM
                if gpu_memory_gb > 24:
                    default_model = "meta-llama/Llama-2-13b-chat-hf"  # Larger model for high-end GPUs
                elif gpu_memory_gb > 10:
                    default_model = "mistralai/Mistral-7B-Instruct-v0.2"  # Medium model for mid-range GPUs
                elif gpu_memory_gb > 5:
                    default_model = "microsoft/phi-2"  # Smaller model for 6-8GB cards
                else:
                    default_model = "microsoft/phi-1_5"  # Very small model for 4GB or less

                logger.info(f"Selected model {default_model} based on {gpu_memory_gb}GB GPU memory")
            elif device == "mps":
                # Apple Silicon typically has shared memory, so we're conservative
                default_model = "microsoft/phi-2"  # Lightweight model better for MPS
            else:
                # CPU selection based on system memory
                sys_memory_gb = system_memory.get("available_gb", 8)

                if sys_memory_gb > 32:
                    default_model = "microsoft/phi-2"  # Can use larger model on high-memory systems
                else:
                    default_model = "microsoft/phi-1_5"  # Very small model for low-memory systems

                logger.info(f"Selected model {default_model} based on {sys_memory_gb}GB system memory")

            preload_model_in_background(default_model)
            logger.info(f"Started preloading model {default_model}")
        except Exception as e:
            logger.warning(f"Failed to preload HuggingFace model: {e}")

    # Print startup complete message with platform info
    logger.info(f"API server startup complete on {system_name}")
    if is_container:
        logger.info("Running in container mode")
    if is_wsl:
        logger.info("Running in Windows Subsystem for Linux")

    yield  # Application runs here

    # Cleanup logic
    logger.info("Shutting down API server...")

    # Clean GPU memory before shutdown if using CUDA
    if device == "cuda":
        try:
            gpu_manager.clean_gpu_memory()
            logger.info("GPU memory cleaned")
        except Exception as e:
            logger.error(f"Error cleaning GPU memory: {e}")


# Create the FastAPI app with the lifespan
app = FastAPI(lifespan=lifespan)

# CORS configuration
# Place this CORS middleware configuration BEFORE any routers are added
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite's default port
    allow_credentials=True,  # Change to True
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],  # Explicitly include OPTIONS
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,  # Cache preflight requests for 10 minutes
)

# Initialize framework
Registry.discover_evaluators()
Registry.discover_llm_interfaces()

# Create the RAG router with OPTIONS support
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


# Add imports for background tasks
import uuid
import time
from starlette.concurrency import run_in_threadpool

# Create an in-memory store for results
_rag_results_store = {}


@rag_router.post("/chatbot")
async def chatbot(query: RagQuery, background_tasks: BackgroundTasks):
    """
    Process a compliance query using RAG and configurable models.
    For long-running requests, returns a request ID that can be used to poll for results.
    """
    global vector_store

    try:
        # Use model_dump() instead of dict() for Pydantic v2 compatibility
        logger.info(f"Received query: {query.model_dump()}")
        query_text = query.text

        # Search for relevant documents - this part stays mostly the same
        start_time = time.time()
        if vector_store is None:
            # Try to initialize vector store if it wasn't done at startup
            try:
                vector_store = init_milvus_collection()
                if vector_store is None:
                    raise HTTPException(status_code=500, detail="Vector store not initialized")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Vector store initialization failed: {str(e)}")

        # Create retriever with updated API
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        # Run retrieval in thread pool
        def get_docs():
            return retriever.invoke(query_text)

        docs = await asyncio.get_event_loop().run_in_executor(_thread_pool, get_docs)
        retrieved_text = [doc.page_content for doc in docs]
        logger.info(f"Vector search took {time.time() - start_time:.2f} seconds, found {len(retrieved_text)} chunks")

        # Generate a request ID for this RAG request
        request_id = str(uuid.uuid4())

        # For quick responses, try to process immediately with a short timeout
        try:
            # Define the generation function
            def generate_with_timeout():
                try:
                    # If model_type is provided, use the specified RAG model
                    if query.model_type:
                        try:
                            # Get model config or use empty dict
                            model_config = query.configuration or {}
                            # Get the RAG model instance
                            rag_model = RAGModelRegistry.get_model(query.model_type, **model_config)
                            # Generate output using the model
                            return rag_model.generate_output(retrieved_text, query_text)
                        except ValueError as e:
                            # Handle unknown model error
                            logger.error(f"Unknown RAG model {query.model_type}: {e}")
                            error_response = {
                                "compliance_status": "Error",
                                "violated_regulations": [],
                                "explanation": f"Unknown RAG model: {query.model_type}. Available models: {RAGModelRegistry.list_models()}"
                            }
                            return json.dumps(error_response, indent=2)
                        except Exception as e:
                            # Handle other errors
                            logger.error(f"Error using specified RAG model {query.model_type}: {e}")
                            logger.error(traceback.format_exc())
                            error_response = {
                                "compliance_status": "Error",
                                "violated_regulations": [],
                                "explanation": f"Error using RAG model {query.model_type}: {str(e)}"
                            }
                            return json.dumps(error_response, indent=2)
                    else:
                        # Use default model selection logic
                        # [This code stays the same]
                        pass
                except Exception as e:
                    logger.error(f"Error in generate function: {e}")
                    logger.error(traceback.format_exc())
                    # Return error message
                    error_response = {
                        "compliance_status": "Error",
                        "violated_regulations": [],
                        "explanation": f"Error generating output: {str(e)}"
                    }
                    return json.dumps(error_response, indent=2)

            # Try to run with a short timeout first
            output = await asyncio.wait_for(
                run_in_threadpool(generate_with_timeout),
                timeout=5.0  # Quick check to see if it completes fast
            )
            logger.info(f"Immediate processing succeeded in less than 5 seconds")
            return {"outputs": output}

        except asyncio.TimeoutError:
            # If it takes longer than our quick timeout, switch to background processing
            logger.info(
                f"Request will take longer than 5 seconds, switching to background processing with ID {request_id}")

            # Store initial state
            _rag_results_store[request_id] = {
                "status": "processing",
                "start_time": time.time(),
                "output": None,
                "error": None
            }

            # Add the task to background processing
            background_tasks.add_task(
                _process_rag_request_background,
                request_id=request_id,
                model_type=query.model_type,
                model_config=query.configuration or {},
                retrieved_text=retrieved_text,
                query_text=query_text
            )

            # Return the request ID for polling
            return {
                "status": "processing",
                "request_id": request_id,
                "message": "Request is being processed. Poll /rag/status/{request_id} for updates."
            }

    except Exception as e:
        logger.error(f"Error in chatbot endpoint: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


# Add a new background processing function
async def _process_rag_request_background(
        request_id: str,
        model_type: str,
        model_config: Dict[str, Any],
        retrieved_text: List[str],
        query_text: str
):
    """Process a RAG request in the background."""
    try:
        # Get the RAG model
        rag_model = RAGModelRegistry.get_model(model_type, **model_config)

        # Generate output
        output = rag_model.generate_output(retrieved_text, query_text)

        # Store the result
        _rag_results_store[request_id] = {
            "status": "completed",
            "output": output,
            "end_time": time.time(),
            "processing_time": time.time() - _rag_results_store[request_id]["start_time"]
        }

        logger.info(f"Background processing completed for request {request_id} in "
                    f"{_rag_results_store[request_id]['processing_time']:.2f} seconds")

    except Exception as e:
        logger.error(f"Error in background processing for request {request_id}: {e}")
        logger.error(traceback.format_exc())

        # Store the error
        _rag_results_store[request_id] = {
            "status": "error",
            "error": str(e),
            "end_time": time.time(),
            "processing_time": time.time() - _rag_results_store[request_id]["start_time"]
        }


# Add a status endpoint for polling
@rag_router.get("/status/{request_id}")
async def get_rag_status(request_id: str):
    """Get the status of a RAG request."""
    if request_id not in _rag_results_store:
        raise HTTPException(status_code=404, detail="Request ID not found")

    result = _rag_results_store[request_id]

    # Clean up old results after returning (if complete or error)
    if result["status"] in ["completed", "error"]:
        # Schedule cleanup after response is sent
        background_tasks = BackgroundTasks()
        background_tasks.add_task(lambda: _rag_results_store.pop(request_id, None))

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
    """
    Upload a PDF document to the RAG knowledge base.

    Args:
        file: The PDF file to upload

    Returns:
        JSON response with upload status
    """
    try:
        # Use a new collection name to avoid conflicts
        collection_name = "ComplyAI_Direct"

        # Read the file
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
        ids = [i for i in range(len(docs))]  # Using sequential integer IDs
        texts = [doc.page_content for doc in docs]  # Text content

        # Milvus collection setup for PDF upload.
        # This will use the global 'default' Milvus connection established during application startup.
        from pymilvus import FieldSchema, CollectionSchema, DataType, connections, Collection, utility

        # Connection parameters for Langchain's MilvusVectorStore client.
        # The actual pymilvus connection is the global 'default' one.
        milvus_host_lc = os.getenv("MILVUS_HOST", "localhost")
        milvus_port_lc = os.getenv("MILVUS_PORT", "19530")

        logger.info(f"Managing collection '{collection_name}' using the global 'default' Milvus connection.")

        # Verify the global 'default' connection is available.
        if "default" not in connections.list_connections():
            logger.error(
                f"Milvus 'default' connection is not available for PDF upload. This indicates a problem with the initial connection in lifespan.")
            # Attempt to re-establish the connection as a last resort.
            # This should ideally not be necessary if lifespan connection is robust.
            milvus_host_global = get_service_host("milvus", "localhost")  # Using get_service_host for consistency
            milvus_port_global = os.environ.get("MILVUS_PORT", "19530")
            logger.warning(
                f"Attempting to re-establish Milvus 'default' connection to {milvus_host_global}:{milvus_port_global} from /rag/upload-pdf.")
            try:
                connections.connect("default", host=milvus_host_global, port=milvus_port_global)
                logger.info(f"Successfully re-established Milvus 'default' connection from /rag/upload-pdf.")
            except Exception as recon_e:
                logger.error(f"Failed to re-establish Milvus 'default' connection from /rag/upload-pdf: {recon_e}")
                raise HTTPException(status_code=500, detail=f"Milvus connection failed: {recon_e}")
        else:
            logger.info(f"Confirmed global 'default' Milvus connection is active for collection '{collection_name}'.")

        # Check if collection exists and create if not, explicitly using the 'default' connection alias
        if utility.has_collection(collection_name, using="default"):
            logger.info(
                f"Collection '{collection_name}' already exists. Dropping it for a fresh upload using 'default' connection.")
            utility.drop_collection(collection_name, using="default")
        else:
            logger.info(
                f"Collection '{collection_name}' does not exist. It will be created using 'default' connection.")

        # Define schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=600),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768)
        ]

        # Create schema
        schema = CollectionSchema(fields=fields, description="PDF content collection")

        # Create collection, explicitly using the 'default' connection alias
        milvus_collection = Collection(
            name=collection_name,
            schema=schema,
            using="default",  # Use the global 'default' connection
            shards_num=2
        )
        logger.info(f"Created new collection: '{collection_name}' using 'default' connection.")

        # Insert data
        entities = [ids, texts, embeddings]  # 'texts' should be List[str]
        insert_result = milvus_collection.insert(entities)  # This will use the collection's default alias ('default')
        logger.info(f"Insertion result for '{collection_name}': {insert_result}")

        # Create index, explicitly using the 'default' connection alias
        milvus_collection.create_index(
            field_name="vector",
            index_params={
                "index_type": "IVF_FLAT",
                "metric_type": "L2",
                "params": {"nlist": 128}
            },
            using="default"  # Explicitly use the 'default' connection alias
        )
        logger.info(f"Created index on vector field for collection '{collection_name}' using 'default' connection.")

        # Load collection to memory for searching, explicitly using the 'default' connection alias
        milvus_collection.load(using="default")  # Explicitly use the 'default' connection alias
        logger.info(f"Collection '{collection_name}' loaded into memory using 'default' connection.")

        # Update the global vector_store.
        # This means that after an upload, the global vector_store points to `ComplyAI_Direct`.
        # This behavior is preserved as per the original code logic.
        global vector_store
        embeddings_model_instance = get_embeddings_model()
        vector_store = MilvusVectorStore(
            embedding_function=embeddings_model_instance,
            collection_name=collection_name,  # Now ComplyAI_Direct
            connection_args={"host": milvus_host_lc, "port": milvus_port_lc, "alias": "default"},
            # Instruct Langchain to use the 'default' alias
            text_field="metadata"
        )
        logger.info(
            f"Global vector_store updated to use collection '{collection_name}' via 'default' connection alias.")

        return {"status": "success", "inserted": len(ids)}

    except Exception as e:
        logger.error(f"Error uploading PDF: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


# Add RAG router to the app
app.include_router(rag_router)


@app.get("/api/rag/models")
async def get_rag_models():
    """
    Get available RAG models with their configuration options.

    Returns:
        JSON response with available models and their configuration schemas
    """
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
    rag_configuration: Optional[Dict[str, Any]] = None  # Accept dict instead of model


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
                                           {"high": 50, "medium": 20, "low": 0}),
                # Add the missing supports_rag property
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
    """
    Run tests on an LLM using selected evaluators.

    Args:
        request: The test request containing model, prompt, and evaluator selection

    Returns:
        Test results with metrics and interpretations
    """
    try:
        llm = Registry.get_llm(request.model_type)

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
                    # Only pass RAG configuration to evaluators that support it
                    rag_config = request.rag_configuration
                    evaluator = Registry.get_evaluator(
                        test_name,
                        model_type=rag_config.get("model_type"),
                        model_config=rag_config.get("configuration", {})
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


# Get available prompt files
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


# New route to support system-aware batch testing
@app.post("/api/test/batch")
async def run_batch_test(request: dict):
    """Run tests on multiple models with better error handling."""
    try:
        # Extract and validate request parameters
        model_ids = request.get("model_ids", [])
        system_id = request.get("system_id")  # New system_id parameter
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
                "system_id": system_id,  # Include system_id in results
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
from pymilvus import connections as MilvusConnections  # Explicit import for clarity in this function
from pymilvus import utility as MilvusUtility  # Explicit import


@app.get("/api/health/milvus")
async def milvus_health_check():
    """
    Checks the health of the Milvus connection and related components.
    """
    global vector_store  # To check its initialization status
    global COLLECTION_NAME  # To check if the main collection exists

    try:
        # Check 1: Has the 'default' Milvus connection alias been configured?
        conn_addr = MilvusConnections.get_connection_addr('default')
        if not conn_addr or 'host' not in conn_addr or 'port' not in conn_addr:
            # This case should ideally not happen if lifespan connection setup was attempted
            logger.error(
                "Milvus health check: 'default' connection alias not found or improperly configured in pymilvus.")
            raise Exception("Milvus 'default' connection alias not found or improperly configured.")

        logger.info(
            f"Milvus health check: 'default' connection alias is configured for {conn_addr['host']}:{conn_addr['port']}.")

        # Check 2: Was the vector_store (which uses Milvus) initialized successfully at startup?
        if vector_store is None:
            logger.error(
                "Milvus health check: vector_store is not initialized. This indicates a potential issue with Milvus service during application startup or collection initialization.")
            raise Exception("vector_store is not initialized, indicating a potential issue with Milvus during startup.")

        logger.info("Milvus health check: Global vector_store object is initialized.")

        # Check 3: Can we interact with the Milvus server? Check if the main collection exists.
        # This is a more direct check of server responsiveness.
        # This assumes that COLLECTION_NAME should exist if the system is healthy post-initialization.
        collection_exists = MilvusUtility.has_collection(COLLECTION_NAME, using="default")
        if collection_exists:
            logger.info(f"Milvus health check: Successfully confirmed existence of collection '{COLLECTION_NAME}'.")
        else:
            # Depending on application logic, this might be a warning or an error.
            # If the collection is dynamically created and might not exist at times, this is a warning.
            # If it's expected to always exist after startup, this could be an error.
            # For a health check, if vector_store is initialized but the collection is gone, it's a degraded state.
            logger.warning(
                f"Milvus health check: Main application collection '{COLLECTION_NAME}' does not exist. This might be an issue if it's expected to be present.")
            # For now, let's consider this a soft failure or warning, as long as vector_store was init.
            # If this is critical, an exception should be raised here.
            # raise Exception(f"Main collection '{COLLECTION_NAME}' not found, though vector_store was initialized.")

        # If all checks pass to this point, consider it healthy.
        return {"status": "ok", "message": "Milvus connection appears healthy, vector_store is initialized.",
                "collection_name": COLLECTION_NAME, "collection_exists": collection_exists}

    except Exception as e:
        logger.error(f"Milvus health check failed: {str(e)}", exc_info=True)  # Log with stack trace
        return JSONResponse(
            status_code=503,  # Service Unavailable
            content={"status": "error", "message": "Milvus connection unhealthy or error during health check.",
                     "details": str(e)}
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

    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)  # Reduced workers to 1 for simplicity
