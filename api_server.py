# api_server.py
import asyncio
import os
import time
import traceback
from typing import List, Dict, Any, Optional, Union
import concurrent.futures

# for updated lifespan function
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, APIRouter, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pathlib import Path
import sys
import re
from datetime import datetime
import logging

# Updated LangChain imports for community components and Milvus
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# working import path for the MilvusVectorStore
try:
    from langchain_community.vectorstores.milvus import Milvus as MilvusVectorStore

    logger.info("Using Milvus from langchain_community.vectorstores.milvus")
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

# Import RAG model components
USE_CLAUDE_MODEL = os.getenv("USE_CLAUDE_MODEL", "false").lower() == "true"
logger.info(f"Using Claude model: {USE_CLAUDE_MODEL}")

# Create a thread pool executor
_thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

# Conditional imports based on model choice
if USE_CLAUDE_MODEL:
    from framework.rag_backend.models.claude_models import generate_compliance_output as generate_output

    try:
        from framework.rag_backend.models.claude_models import initialize_claude_client
    except Exception as e:
        logger.error(f"Failed to import Claude client: {e}")
else:
    from framework.rag_backend.models.llm_models import encode_embeddings, generate_output

    try:
        from framework.rag_backend.models.llm_models import preload_model_in_background
    except Exception as e:
        logger.warning(f"Could not import preload_model_in_background: {e}")
        preload_model_in_background = None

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

    # Preload models if available
    if not USE_CLAUDE_MODEL and preload_model_in_background is not None:
        try:
            preload_model_in_background()
            logger.info("Started preloading HuggingFace model")
        except Exception as e:
            logger.warning(f"Failed to preload HuggingFace model: {e}")

    # Initialize Claude if needed
    if USE_CLAUDE_MODEL:
        try:
            from framework.rag_backend.models.claude_models import initialize_claude_client
            initialize_claude_client()
            logger.info("Initialized Claude client")
        except Exception as e:
            logger.error(f"Failed to initialize Claude client: {e}")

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
    return {}


# Define RAG-specific models
class Query(BaseModel):
    text: str


@rag_router.post("/chatbot")
async def chatbot(query: Query, background_tasks: BackgroundTasks):
    global vector_store

    try:
        # Use model_dump() instead of dict() for Pydantic v2 compatibility
        logger.info(f"Received query: {query.model_dump()}")
        query_text = query.text

        # Search for relevant documents
        start_time = time.time()

        if vector_store is None:
            # Try to initialize vector store if it wasn't done at startup
            try:
                vector_store = init_milvus_collection()
                if vector_store is None:
                    raise HTTPException(status_code=500, detail="Vector store not initialized")
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Vector store initialization failed: {str(e)}")

        # Create retriever with updated API and specify the search type
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        # Run retrieval in thread pool using invoke() instead of get_relevant_documents()
        def get_docs():
            return retriever.invoke(query_text)

        docs = await asyncio.get_event_loop().run_in_executor(_thread_pool, get_docs)

        # Extract text content from documents
        retrieved_text = [doc.page_content for doc in docs]
        logger.info(f"Vector search took {time.time() - start_time:.2f} seconds, found {len(retrieved_text)} chunks")

        # Generate output using retrieved text
        start_time = time.time()

        # Define the function to run in thread pool
        def generate():
            return generate_output(retrieved_text, query_text)

        output = await asyncio.get_event_loop().run_in_executor(_thread_pool, generate)
        logger.info(f"Text generation took {time.time() - start_time:.2f} seconds")

        return {"outputs": output}

    except Exception as e:
        logger.error(f"Error in chatbot endpoint: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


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
    global vector_store

    try:
        # Read the file
        pdf_content = await file.read()

        # Use LangChain for better document processing
        docs = await process_pdf_with_langchain(pdf_content)
        logger.info(f"Split document into {len(docs)} chunks")

        # Get embeddings model
        embeddings = get_embeddings_model()

        # Add documents to vector store
        texts = [doc["page_content"] for doc in docs]
        metadatas = [doc["metadata"] for doc in docs]

        if vector_store is None:
            # Try to initialize vector store if it wasn't done at startup
            try:
                vector_store = MilvusVectorStore.from_texts(
                    texts=texts,
                    embedding=embeddings,
                    metadatas=metadatas,
                    collection_name=COLLECTION_NAME,
                    connection_args={"host": "localhost", "port": "19530"},
                    text_field="page_content"  # Specify the correct text field
                )
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Vector store initialization failed: {str(e)}")
        else:
            # Add to existing vector store
            vector_store.add_texts(texts=texts, metadatas=metadatas)

        return {"status": "success", "inserted": len(docs)}

    except Exception as e:
        logger.error(f"Error uploading PDF: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))


# Add RAG router to the app
app.include_router(rag_router)


# TestRequest model
class TestRequest(BaseModel):
    model_type: str
    configuration: Dict[str, Any]
    prompt: str
    selected_tests: List[str]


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
    logger.info("Root API called")
    return {"message": "Please use /docs for swagger UI or /redoc for redocs"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)  # Reduced workers to 1 for simplicity
