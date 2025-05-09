# framework/utils/model_loader.py
import os
import logging
import threading
import traceback
import platform
import sys
import gc
import json
import shutil
from typing import Dict, Tuple, Any, Optional, List, Union

# Import our container and GPU utilities
from .container_utils import (
    is_in_container, 
    get_models_dir, 
    get_temp_dir, 
    get_platform_info,
    is_windows_subsystem_for_linux,
    set_environment_variables
)
from .gpu_manager import GPUManager

logger = logging.getLogger(__name__)

# Global cache for models
_model_cache = {}

# Check if GPU acceleration libraries are available
_HAS_ACCELERATE = False
_HAS_BITSANDBYTES = False
_HAS_TORCH = False
_HAS_TRANSFORMERS = False

try:
    import accelerate
    _HAS_ACCELERATE = True
    logger.info(f"Accelerate library found: {accelerate.__version__}")
except ImportError:
    logger.warning("Accelerate library not found. Some GPU optimizations will be disabled.")

try:
    import bitsandbytes as bnb
    _HAS_BITSANDBYTES = True
    logger.info(f"BitsAndBytes library found: {bnb.__version__}")
except ImportError:
    logger.warning("BitsAndBytes library not found. 4-bit and 8-bit quantization will be disabled.")

try:
    import torch
    _HAS_TORCH = True
    logger.info(f"PyTorch found: {torch.__version__}")
    
    if torch.cuda.is_available():
        logger.info(f"CUDA available: {torch.version.cuda}")
        logger.info(f"Found {torch.cuda.device_count()} CUDA devices")
        for i in range(torch.cuda.device_count()):
            logger.info(f"  Device {i}: {torch.cuda.get_device_name(i)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        logger.info("Apple Metal (MPS) acceleration available")
    else:
        logger.info("PyTorch running in CPU-only mode")
except ImportError:
    logger.warning("PyTorch not found. GPU acceleration will not be available.")

try:
    import transformers
    _HAS_TRANSFORMERS = True
    logger.info(f"Transformers library found: {transformers.__version__}")
except ImportError:
    logger.warning("Transformers library not found. Unable to load HuggingFace models.")


def _setup_environment() -> Dict[str, Any]:
    """
    Set up the proper environment for model loading based on platform and container status.
    
    Returns:
        Dict of environment information
    """
    # Get platform information
    platform_info = get_platform_info()
    
    # Set environment variables based on platform and container status
    set_environment_variables()
    
    # Create a new environment info object with details needed for model loading
    env_info = {
        "platform": platform_info["system"],
        "in_container": platform_info["in_container"],
        "in_wsl": platform_info["in_wsl"],
        "models_dir": get_models_dir(),
        "temp_dir": get_temp_dir(),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID"),
        "cache_set": True,
        "accelerate_available": _HAS_ACCELERATE,
        "bnb_available": _HAS_BITSANDBYTES,
        "transformers_available": _HAS_TRANSFORMERS
    }
    
    # Log environment setup
    logger.info(f"Model loader initialized for platform: {env_info['platform']}")
    logger.info(f"Using models directory: {env_info['models_dir']}")
    
    # Initialize GPU manager to ensure GPU settings are configured
    try:
        gpu_manager = GPUManager()
        gpu_info = gpu_manager.get_device_info()
        env_info["gpu_info"] = gpu_info
        
        # Log GPU information
        logger.info(f"GPU initialization complete - Best device: {gpu_info['best_device']}")
        if gpu_info["cuda_available"]:
            logger.info(f"CUDA acceleration available with {gpu_info['device_count']} device(s)")
        elif gpu_info["mps_available"]:
            logger.info("MPS acceleration available")
        else:
            logger.info("No GPU acceleration available - using CPU")
    except Exception as e:
        logger.warning(f"Error initializing GPU manager: {e}")
        env_info["gpu_info"] = {"best_device": "cpu"}
        
    return env_info


def get_quantization_config(bits: int = 8, device_map: str = "auto") -> Dict[str, Any]:
    """
    Get the appropriate quantization config based on available libraries.
    
    Args:
        bits: Quantization bits (4 or 8)
        device_map: Device mapping strategy
        
    Returns:
        Quantization configuration dictionary or empty dict if quantization not available
    """
    config = {}
    
    if not _HAS_BITSANDBYTES:
        logger.warning(f"BitsAndBytes not available, cannot use {bits}-bit quantization")
        return config
        
    if not _HAS_TORCH:
        logger.warning("PyTorch not available, cannot configure quantization")
        return config
    
    # Configure quantization based on bits
    if bits == 4:
        # 4-bit quantization
        if _HAS_TRANSFORMERS and hasattr(transformers, "BitsAndBytesConfig"):
            try:
                # Use the transformers BitsAndBytesConfig
                bnb_config = transformers.BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16
                )
                config["quantization_config"] = bnb_config
                config["device_map"] = device_map
                logger.info("4-bit quantization configured")
            except Exception as e:
                logger.warning(f"Failed to configure 4-bit quantization: {e}")
        else:
            # Manual configuration
            config.update({
                "load_in_4bit": True,
                "bnb_4bit_use_double_quant": True,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_compute_dtype": torch.float16,
                "device_map": device_map
            })
    elif bits == 8:
        # 8-bit quantization
        if _HAS_TRANSFORMERS and hasattr(transformers, "BitsAndBytesConfig"):
            try:
                # Use the transformers BitsAndBytesConfig
                bnb_config = transformers.BitsAndBytesConfig(
                    load_in_8bit=True,
                    llm_int8_threshold=6.0,
                    llm_int8_has_fp16_weight=False
                )
                config["quantization_config"] = bnb_config
                config["device_map"] = device_map
                logger.info("8-bit quantization configured")
            except Exception as e:
                logger.warning(f"Failed to configure 8-bit quantization: {e}")
        else:
            # Manual configuration
            config.update({
                "load_in_8bit": True,
                "device_map": device_map
            })
    
    return config


def preload_model_in_background(
    model_id: str = "google/gemma-2b-it", 
    quantization: Optional[int] = None
) -> None:
    """
    Preload a model in the background for faster first inference.
    Automatically handles platform-specific optimizations.

    Args:
        model_id: Hugging Face model identifier
        quantization: Optional quantization level (4 or 8 bits, None for no quantization)
    """
    def _preload():
        try:
            # Set up proper environment first
            env_info = _setup_environment()
            models_dir = env_info["models_dir"]
            in_container = env_info["in_container"]
            in_wsl = env_info["in_wsl"]

            logger.info(f"Preloading model {model_id} in background...")
            logger.info(f"Platform status: Container={in_container}, WSL={in_wsl}")
            logger.info(f"Using models directory: {models_dir}")

            # Import GPU manager for device selection
            gpu_manager = GPUManager()
            device = gpu_manager.get_best_device()
            dtype = gpu_manager.get_dtype_for_device(device)

            if not _HAS_TORCH or not _HAS_TRANSFORMERS:
                logger.error("PyTorch or Transformers not available, cannot load model")
                return

            # Log system information
            logger.info(f"PyTorch version: {torch.__version__}")
            if hasattr(torch.version, 'cuda'):
                logger.info(f"CUDA version: {torch.version.cuda}")

            # Clean GPU memory before loading
            gpu_manager.clean_gpu_memory()
            
            # Load tokenizer with platform-appropriate caching
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True,
                cache_dir=os.path.join(models_dir, "transformers")
            )

            # Set device map depending on available hardware
            if device == "cuda":
                # Set quantization if GPU available and requested
                if quantization in (4, 8) and _HAS_BITSANDBYTES:
                    device_map = "auto"
                    model_kwargs = get_quantization_config(bits=quantization, device_map=device_map)
                    logger.info(f"Using {quantization}-bit quantization for {model_id}")
                # Apply container/WSL-specific optimizations for CUDA
                elif in_container:
                    # Container optimizations for CUDA
                    device_map = "auto"
                    model_kwargs = {
                        "torch_dtype": dtype,
                        "low_cpu_mem_usage": True,
                        "device_map": device_map,
                        # Additional optimizations for containers
                        "offload_folder": os.path.join(env_info["temp_dir"], "offload"),
                    }
                elif in_wsl:
                    # WSL optimizations for CUDA
                    device_map = "auto"
                    model_kwargs = {
                        "torch_dtype": dtype,
                        "low_cpu_mem_usage": True,
                        "device_map": device_map,
                        # Conservative memory settings for WSL
                        "max_memory": {0: "8GiB"}
                    }
                else:
                    # Standard CUDA setup
                    device_map = "auto"
                    model_kwargs = {
                        "torch_dtype": dtype,
                        "low_cpu_mem_usage": True,
                        "device_map": device_map,
                    }
                # Explicit device ID for pipeline
                device_id = 0
            elif device == "mps":
                # Apple Silicon optimization
                device_map = None
                model_kwargs = {
                    "torch_dtype": dtype,
                    "low_cpu_mem_usage": True,
                }
                # MPS is device 0 in transformers pipeline on Apple Silicon
                device_id = "mps"
            else:
                # CPU fallback
                device_map = None
                model_kwargs = {
                    "torch_dtype": dtype,
                    "low_cpu_mem_usage": True,
                }
                # -1 means CPU in transformers pipeline
                device_id = -1

            logger.info(f"Using device: {device} (device_map: {device_map}, device_id: {device_id})")

            # Add platform-specific optimizations
            if platform.system() == "Windows":
                # Windows-specific: limit threads to avoid system slowdown
                if "OMP_NUM_THREADS" not in os.environ:
                    os.environ["OMP_NUM_THREADS"] = "4"
                    
            # Use Accelerate for efficient loading if available
            if _HAS_ACCELERATE and device == "cuda":
                try:
                    from accelerate import infer_auto_device_map, init_empty_weights
                    from transformers import AutoConfig, AutoModelForCausalLM
                    
                    logger.info("Using Accelerate for optimized model loading")
                    
                    # Get model configuration
                    config = AutoConfig.from_pretrained(model_id)
                    
                    # Initialize empty model to compute optimal device map
                    with init_empty_weights():
                        empty_model = AutoModelForCausalLM.from_config(config)
                        
                    # Compute optimal device map
                    memory_device_map = infer_auto_device_map(
                        empty_model, 
                        max_memory={0: "12GiB", "cpu": "24GiB"},
                        dtype=dtype
                    )
                    
                    # Override device map with optimized one
                    model_kwargs["device_map"] = memory_device_map
                    logger.info(f"Using optimized device map: {memory_device_map}")
                except Exception as e:
                    logger.warning(f"Error using Accelerate for device map: {e}")
                
            # Load model using pipeline with proper caching directory
            from transformers import pipeline
            model = pipeline(
                "text-generation",
                model=model_id,
                model_kwargs=model_kwargs,
                device=device_id,
                return_full_text=False,
                trust_remote_code=True,
                cache_dir=os.path.join(models_dir, "transformers")
            )

            # Log actual device
            if hasattr(model, "device"):
                device_str = str(model.device)
            elif hasattr(model, "model") and hasattr(model.model, "device"):
                device_str = str(model.model.device)
            else:
                device_str = f"Unknown (intended: {device})"

            logger.info(f"Model loaded on device: {device_str}")
            print(f"Device set to use {device_str}")

            # Cache the model
            _model_cache[model_id] = (tokenizer, model)

            logger.info(f"Successfully preloaded model {model_id}")

        except Exception as e:
            logger.error(f"Error preloading model: {e}")
            logger.error(traceback.format_exc())

    thread = threading.Thread(target=_preload, daemon=True)
    thread.start()


def get_cached_model(model_id: str) -> Tuple[Any, Any]:
    """
    Get a model from the cache if it exists.

    Args:
        model_id: Hugging Face model identifier

    Returns:
        Tuple of (tokenizer, model) or (None, None) if not cached
    """
    return _model_cache.get(model_id, (None, None))


def get_model_loading_info() -> Dict[str, Any]:
    """
    Get information about the model loading environment.
    Useful for diagnosing model loading issues.
    
    Returns:
        Dictionary with model loading environment details
    """
    env_info = _setup_environment()
    
    # Add HuggingFace and transformers version info
    if _HAS_TRANSFORMERS:
        env_info["transformers_version"] = transformers.__version__
    else:
        env_info["transformers_version"] = "Not installed"
    
    # Check for available models in cache
    env_info["cached_models"] = list(_model_cache.keys())
    
    # Check available disk space in model directory
    try:
        if platform.system() == "Windows":
            import ctypes
            free_bytes = ctypes.c_ulonglong(0)
            ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                ctypes.c_wchar_p(env_info["models_dir"]),
                None, None,
                ctypes.pointer(free_bytes)
            )
            free_space_gb = free_bytes.value / (1024 ** 3)
        else:
            # Unix-like systems
            disk_usage = shutil.disk_usage(env_info["models_dir"])
            free_space_gb = disk_usage.free / (1024 ** 3)
            
        env_info["available_disk_gb"] = round(free_space_gb, 2)
    except Exception as e:
        logger.warning(f"Could not check disk space: {e}")
        env_info["available_disk_gb"] = "Unknown"
        
    # Get GPU memory info if available
    if _HAS_TORCH and torch.cuda.is_available():
        try:
            total_memory = torch.cuda.get_device_properties(0).total_memory
            allocated_memory = torch.cuda.memory_allocated(0)
            free_memory = total_memory - allocated_memory
            
            env_info["gpu_memory"] = {
                "total_gb": round(total_memory / (1024**3), 2),
                "used_gb": round(allocated_memory / (1024**3), 2),
                "free_gb": round(free_memory / (1024**3), 2),
                "percent_used": round((allocated_memory / total_memory) * 100, 2)
            }
        except Exception as e:
            logger.warning(f"Could not get GPU memory info: {e}")
    
    return env_info


def load_model(
    model_id: str, 
    device: Optional[str] = None, 
    model_type: str = "text-generation",
    quantization: Optional[int] = None,
    **model_kwargs
) -> Tuple[Any, Any]:
    """
    Load a model with platform-specific optimizations.
    
    Args:
        model_id: HuggingFace model identifier
        device: Optional device override (otherwise uses best available)
        model_type: Model pipeline type
        quantization: Optional quantization level (4 or 8 bits)
        **model_kwargs: Additional arguments to pass to the model
        
    Returns:
        Tuple of (tokenizer, model)
    """
    # Check if dependencies are available
    if not _HAS_TORCH or not _HAS_TRANSFORMERS:
        logger.error("PyTorch or Transformers not available, cannot load model")
        return None, None
        
    # Check cache first
    cached = get_cached_model(model_id)
    if cached != (None, None):
        logger.info(f"Using cached model {model_id}")
        return cached
    
    # Setup environment
    env_info = _setup_environment()
    models_dir = env_info["models_dir"]
    
    # Get GPU information
    gpu_manager = GPUManager()
    if device is None:
        device = gpu_manager.get_best_device()
    dtype = gpu_manager.get_dtype_for_device(device)
    
    try:
        # Clean GPU memory
        gpu_manager.clean_gpu_memory()
        
        # Import transformers components
        from transformers import AutoTokenizer, AutoModel, pipeline
        
        # Load tokenizer with platform-appropriate caching
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            cache_dir=os.path.join(models_dir, "transformers")
        )
        
        # Configure model loading based on device and quantization
        if device == "cuda":
            # Apply quantization if requested
            if quantization in (4, 8) and _HAS_BITSANDBYTES:
                default_model_kwargs = get_quantization_config(bits=quantization)
                device_id = 0
                logger.info(f"Using {quantization}-bit quantization")
            else:
                device_id = 0
                default_model_kwargs = {
                    "torch_dtype": dtype,
                    "low_cpu_mem_usage": True,
                    "device_map": "auto"
                }
        elif device == "mps":
            device_id = "mps"
            default_model_kwargs = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True
            }
        else:
            device_id = -1  # CPU
            default_model_kwargs = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True
            }
            
        # Use Accelerate for efficient loading if available and on CUDA
        if _HAS_ACCELERATE and device == "cuda" and not quantization:
            try:
                from accelerate import infer_auto_device_map, init_empty_weights
                from transformers import AutoConfig, AutoModelForCausalLM
                
                logger.info("Using Accelerate for optimized model loading")
                
                # Get model configuration
                config = AutoConfig.from_pretrained(model_id)
                
                # Initialize empty model to compute optimal device map
                with init_empty_weights():
                    empty_model = AutoModelForCausalLM.from_config(config)
                    
                # Compute optimal device map
                memory_device_map = infer_auto_device_map(
                    empty_model, 
                    max_memory={0: "12GiB", "cpu": "24GiB"},
                    dtype=dtype
                )
                
                # Override device map with optimized one
                default_model_kwargs["device_map"] = memory_device_map
                logger.info(f"Using optimized device map: {memory_device_map}")
            except Exception as e:
                logger.warning(f"Error using Accelerate for device map: {e}")
            
        # Combine default kwargs with provided kwargs
        combined_kwargs = {**default_model_kwargs, **model_kwargs}
        
        # Load the model with optimized settings
        model = pipeline(
            model_type,
            model=model_id,
            model_kwargs=combined_kwargs,
            device=device_id,
            trust_remote_code=True,
            cache_dir=os.path.join(models_dir, "transformers")
        )
        
        # Cache the model
        _model_cache[model_id] = (tokenizer, model)
        
        # Log success
        logger.info(f"Successfully loaded model {model_id} on {device}")
        
        return tokenizer, model
        
    except Exception as e:
        logger.error(f"Error loading model {model_id}: {e}")
        logger.error(traceback.format_exc())
        return None, None


def clear_model_cache(model_id: Optional[str] = None) -> None:
    """
    Clear model(s) from the cache and free GPU memory.
    
    Args:
        model_id: Specific model to clear, or None to clear all models
    """
    global _model_cache
    
    if model_id is not None and model_id in _model_cache:
        # Clear specific model
        logger.info(f"Clearing model {model_id} from cache")
        _model_cache.pop(model_id)
    elif model_id is None:
        # Clear all models
        logger.info("Clearing all models from cache")
        _model_cache = {}
    else:
        logger.warning(f"Model {model_id} not found in cache")
        
    # Free up GPU memory
    if _HAS_TORCH and torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("CUDA cache cleared")
    
    # Run garbage collection
    gc.collect()
    
    logger.info("Memory cleanup completed")


def get_gpu_memory_usage() -> Dict[str, float]:
    """
    Get current GPU memory usage statistics.
    
    Returns:
        Dictionary with GPU memory statistics in GB
    """
    if not _HAS_TORCH or not torch.cuda.is_available():
        return {"error": "CUDA not available"}
    
    try:
        # Get memory statistics for all devices
        result = {}
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            total = props.total_memory / (1024**3)  # Convert to GB
            allocated = torch.cuda.memory_allocated(i) / (1024**3)
            reserved = torch.cuda.memory_reserved(i) / (1024**3)
            free = total - allocated
            
            result[f"device_{i}"] = {
                "name": torch.cuda.get_device_name(i),
                "total_gb": round(total, 2),
                "allocated_gb": round(allocated, 2),
                "reserved_gb": round(reserved, 2),
                "free_gb": round(free, 2),
                "utilization_percent": round((allocated / total) * 100, 2)
            }
        
        # Add overall statistics
        total_memory = sum(device["total_gb"] for device in result.values())
        total_allocated = sum(device["allocated_gb"] for device in result.values())
        
        result["summary"] = {
            "device_count": torch.cuda.device_count(),
            "total_memory_gb": round(total_memory, 2),
            "total_allocated_gb": round(total_allocated, 2),
            "total_utilization_percent": round((total_allocated / total_memory) * 100, 2) if total_memory > 0 else 0
        }
        
        return result
    except Exception as e:
        logger.error(f"Error getting GPU memory usage: {e}")
        return {"error": str(e)}