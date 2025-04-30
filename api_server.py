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
from typing import List, Dict, Any, Optional, Union
import concurrent.futures
from contextlib import asynccontextmanager
from pathlib import Path
import sys
import re
from datetime import datetime
import logging
import aiohttp


from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, APIRouter, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

# Updated LangChain imports for community components and Milvus
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from framework.rag_backend.models.llm_models import preload_model_in_background

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
    """Initialize and return embeddings model."""
    global embeddings_model
    if embeddings_model is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

            embeddings_model = HuggingFaceEmbeddings(
                model_name="all-mpnet-base-v2",
                model_kwargs={"device": device},
                encode_kwargs={"normalize_embeddings": True}
            )
            logger.info(f"Initialized embeddings model on {device}")
        except Exception as e:
            logger.error(f"Failed to initialize embeddings model: {e}")
            raise
    return embeddings_model


# Connect to Milvus with LangChain
def init_milvus_connection():
    """Initialize connection to Milvus."""
    try:
        from pymilvus import connections
        # Explicitly connect to avoid ConnectionNotExistException
        connections.connect("default", host="localhost", port="19530")
        logger.info("Connected to Milvus server")
        return True
    except Exception as e:
        logger.error(f"Failed to connect to Milvus: {e}")
        return False


def init_milvus_collection():
    """Initialize Milvus collection with LangChain."""
    try:
        # First ensure connection is established
        if not init_milvus_connection():
            raise Exception("Failed to connect to Milvus server")

        from pymilvus import utility

        # If collection already exists, just use it
        if utility.has_collection(COLLECTION_NAME):
            logger.info(f"Using existing Milvus collection: {COLLECTION_NAME}")
            embeddings = get_embeddings_model()
            return MilvusVectorStore(
                embedding_function=embeddings,
                collection_name=COLLECTION_NAME,
                connection_args={"host": "localhost", "port": "19530"},
                text_field="page_content"  # Specify the correct text field
            )

        # Otherwise create a new collection
        logger.info(f"Creating new Milvus collection: {COLLECTION_NAME}")
        embeddings = get_embeddings_model()
        return MilvusVectorStore.from_texts(
            texts=["initialization document"],
            embedding=embeddings,
            collection_name=COLLECTION_NAME,
            connection_args={"host": "localhost", "port": "19530"},
            text_field="page_content"  # Specify the correct text field
        )
    except Exception as e:
        logger.error(f"Failed to initialize Milvus: {e}")
        logger.error(traceback.format_exc())
        return None


# Initialize Milvus - try to connect but don't fail if it doesn't work
try:
    # Just initialize the connection for now
    init_milvus_connection()
    # We'll initialize the collection later in the startup event
except Exception as e:
    logger.error(f"Failed to connect to Milvus: {e}")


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

    # Initialize Milvus collection
    try:
        vector_store = init_milvus_collection()
        if vector_store:
            logger.info("Successfully initialized Milvus collection")
        else:
            logger.warning("Failed to initialize Milvus collection")
    except Exception as e:
        logger.error(f"Error initializing Milvus collection: {e}")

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

    # Initialize HuggingFace model preloading if available
    if preload_model_in_background is not None:
        try:
            preload_model_in_background()
            logger.info("Started preloading HuggingFace model")
        except Exception as e:
            logger.warning(f"Failed to preload HuggingFace model: {e}")

    yield  # Application runs here

    # Cleanup logic (if needed)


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

        # Connect to Milvus and set up collection
        from pymilvus import FieldSchema, CollectionSchema, DataType, connections, Collection, utility

        # Make sure connection is established
        connections.connect("default", host="localhost", port="19530")

        # Check if collection exists and create if not
        if utility.has_collection(collection_name):
            logger.info(f"Collection {collection_name} already exists, dropping it")
            utility.drop_collection(collection_name)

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
        logger.info(f"Created new collection: {collection_name}")

        # Insert data
        entities = [ids, texts, embeddings]
        insert_result = milvus_collection.insert(entities)
        logger.info(f"Insertion result: {insert_result}")

        # Create index
        milvus_collection.create_index(
            field_name="vector",
            index_params={
                "index_type": "IVF_FLAT",
                "metric_type": "L2",
                "params": {"nlist": 128}
            }
        )
        logger.info(f"Created index on vector field")

        # Load collection to memory for searching
        milvus_collection.load()

        # Update the global vector_store
        global vector_store
        embeddings_model = get_embeddings_model()
        vector_store = MilvusVectorStore(
            embedding_function=embeddings_model,
            collection_name=collection_name,
            connection_args={"host": "localhost", "port": "19530"},
            text_field="metadata"  # Using 'metadata' as the text field to match original schema
        )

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


class TestRequest(BaseModel):
    model_type: str
    configuration: Dict[str, Any]
    prompt: str
    selected_tests: List[str]
    rag_configuration: Optional[RagConfiguration] = None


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
            if hasattr(request, 'rag_configuration') and request.rag_configuration:
                # Initialize with RAG configuration
                rag_config = request.rag_configuration
                evaluator = Registry.get_evaluator(
                    test_name,
                    model_type=rag_config.model_type,
                    model_config=rag_config.configuration
                )
            else:
                # Standard initialization
                evaluator = Registry.get_evaluator(test_name)
            metadata = evaluator.get_metadata()

            # Check if evaluator claims RAG support in metadata
            if metadata.supports_rag and vector_store is not None:
                # Check if RAG configuration is provided
                rag_model = None
                if hasattr(request, 'rag_configuration') and request.rag_configuration:
                    # Get RAG model from configuration
                    try:
                        rag_model_type = request.rag_configuration.model_type
                        rag_config = request.rag_configuration.configuration

                        if rag_model_type:
                            rag_model = RAGModelRegistry.get_model(rag_model_type, **rag_config)
                            logger.info(f"Using configured RAG model {rag_model_type} for evaluator {test_name}")
                    except Exception as e:
                        logger.error(f"Error initializing RAG model: {e}")
                        logger.error(traceback.format_exc())

                # Try to pass vector_store and rag_model if supported
                try:
                    # Check if the evaluator accepts rag_model parameter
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
                evaluation = evaluator.evaluate(response)

            interpretation = evaluator.interpret(evaluation)

            results[test_name] = {
                "raw_results": evaluation,
                "interpretation": interpretation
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
                    "rag_configuration": request.rag_configuration.model_dump() if request.rag_configuration else None,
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
                                # Initialize evaluator with RAG if supported
                                if (rag_configuration and
                                        any(e for e in Registry.list_evaluators()
                                            if e == test_name and
                                               hasattr(Registry.get_evaluator(e), "supports_rag") and
                                               Registry.get_evaluator(e).supports_rag)):
                                    evaluator = Registry.get_evaluator(
                                        test_name,
                                        model_type=rag_configuration.get("model_type"),
                                        model_config=rag_configuration.get("configuration", {})
                                    )
                                else:
                                    evaluator = Registry.get_evaluator(test_name)

                                # Run evaluation
                                evaluation = evaluator.evaluate(response)
                                interpretation = evaluator.interpret(evaluation)

                                # Store results
                                prompt_result["results"][test_name] = {
                                    "raw_results": evaluation,
                                    "interpretation": interpretation
                                }
                            except Exception as eval_err:
                                # Record evaluator error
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


@app.get("/")
def root_api():
    """Root API endpoint."""
    logger.info("Root API called")
    return {"message": "Please use /docs for swagger UI or /redoc for redocs"}




# Models for request/response
class SystemCreate(BaseModel):
    name: str
    description: Optional[str] = None
    version: Optional[str] = None


class SystemModel(BaseModel):
    system_id: int
    name: str
    description: Optional[str] = None
    version: Optional[str] = None
    created_at: str
    model_count: int = 0
    compliance_status: str = "Unknown"


class ModelData(BaseModel):
    model_id: int
    model_name: str
    model_version: Optional[str] = None
    model_type: Optional[str] = None
    description: Optional[str] = None
    capabilities: Optional[str] = None
    compliance_status: str = "Unknown"
    created_at: str


# Create a router for systems
systems_router = APIRouter(prefix="/api/systems", tags=["systems"])


@systems_router.get("/", response_model=Dict[str, Any])
async def get_systems():
    """Get all AI systems with model counts and status."""
    try:
        # This endpoint should retrieve systems from the Node.js backend
        # We'll proxy the request for now
        async with aiohttp.ClientSession() as session:
            async with session.get("http://localhost:5000/api/systems") as response:
                if response.status != 200:
                    return {
                        "success": False,
                        "error": "Failed to fetch systems from database"
                    }
                data = await response.json()
                return data
    except Exception as e:
        logger.error(f"Error fetching systems: {e}")
        return {
            "success": False,
            "error": str(e)
        }


@systems_router.get("/{system_id}", response_model=Dict[str, Any])
async def get_system(system_id: str):
    """Get a specific AI system by ID."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://localhost:5000/api/systems/{system_id}") as response:
                if response.status != 200:
                    return {
                        "success": False,
                        "error": "System not found"
                    }
                data = await response.json()
                return data
    except Exception as e:
        logger.error(f"Error fetching system: {e}")
        return {
            "success": False,
            "error": str(e)
        }


@systems_router.get("/{system_id}/models", response_model=Dict[str, Any])
async def get_system_models(system_id: str):
    """Get models for a specific system."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://localhost:5000/api/systems/{system_id}/models") as response:
                if response.status != 200:
                    return {
                        "success": False,
                        "error": "Failed to fetch models"
                    }
                data = await response.json()
                return data
    except Exception as e:
        logger.error(f"Error fetching models: {e}")
        return {
            "success": False,
            "error": str(e)
        }


@systems_router.post("/", response_model=Dict[str, Any])
async def create_system(system: SystemCreate):
    """Create a new AI system."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(
                    "http://localhost:5000/api/systems",
                    json=system.dict()
            ) as response:
                if response.status != 201:
                    return {
                        "success": False,
                        "error": "Failed to create system"
                    }
                data = await response.json()
                return data
    except Exception as e:
        logger.error(f"Error creating system: {e}")
        return {
            "success": False,
            "error": str(e)
        }


@systems_router.get("/models/batch", response_model=Dict[str, Any])
async def get_models_batch(ids: str):
    """Get batch of models by IDs (comma-separated)."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"http://localhost:5000/api/systems/models/batch?ids={ids}") as response:
                if response.status != 200:
                    return {
                        "success": False,
                        "error": "Failed to fetch models"
                    }
                data = await response.json()
                return data
    except Exception as e:
        logger.error(f"Error fetching models batch: {e}")
        return {
            "success": False,
            "error": str(e)
        }


# Add the router to the app
app.include_router(systems_router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)  # Reduced workers to 1 for simplicity
