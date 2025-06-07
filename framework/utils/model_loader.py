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
import re
import time
import weakref
from typing import Dict, Tuple, Any, Optional, List, Union, Callable

# Import psutil for memory detection, with fallback if not available
try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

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

# Check if GPU acceleration libraries are available
_HAS_ACCELERATE = False
_HAS_BITSANDBYTES = False
_HAS_TORCH = False
_HAS_TRANSFORMERS = False

# Model size categories based on parameter counts (approximate sizes in billions)
MODEL_SIZES = {
    "tiny": 0.5,  # < 1B parameters (e.g., distilbert, TinyLlama)
    "small": 1.5,  # 1-2B parameters (e.g., phi-1.5, gemma-2b)
    "medium": 3.5,  # 2-5B parameters (e.g., phi-2, gemma-3-1b-it)
    "large": 8.0,  # 5-10B parameters (e.g., Llama-7b, Mistral-7B)
    "xlarge": 13.0,  # 10-20B parameters (e.g., Llama-13b)
    "xxlarge": 70.0  # >20B parameters (e.g., Llama-65B, GPT-3 175B)
}

# Enhanced global cache with expiration and size limits
_model_cache: Dict[str, Dict[str, Any]] = {}
_cache_lock = threading.RLock()
_max_cache_size = 3  # Maximum number of cached models
_cache_ttl = 3600  # Cache time-to-live in seconds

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


def _cleanup_expired_models():
    """Clean up expired models from cache."""
    current_time = time.time()
    with _cache_lock:
        expired_keys = []
        for key, cache_entry in _model_cache.items():
            if current_time - cache_entry.get("timestamp", 0) > _cache_ttl:
                expired_keys.append(key)

        for key in expired_keys:
            logger.info(f"Removing expired model from cache: {key}")
            _cleanup_model_entry(key)


def _cleanup_model_entry(cache_key: str):
    """Clean up a specific model cache entry."""
    if cache_key in _model_cache:
        cache_entry = _model_cache.pop(cache_key)

        # Clean up GPU memory if model was on GPU
        try:
            model = cache_entry.get("model")
            if model and hasattr(model, 'model') and hasattr(model.model, 'device'):
                device = str(model.model.device)
                if 'cuda' in device:
                    import torch
                    torch.cuda.empty_cache()
                    logger.debug(f"Cleared CUDA cache for model: {cache_key}")
        except Exception as e:
            logger.warning(f"Error cleaning up model {cache_key}: {e}")


def _enforce_cache_size_limit():
    """Enforce maximum cache size by removing oldest entries."""
    with _cache_lock:
        if len(_model_cache) <= _max_cache_size:
            return

        # Sort by timestamp and remove oldest
        sorted_items = sorted(
            _model_cache.items(),
            key=lambda x: x[1].get("timestamp", 0)
        )

        items_to_remove = len(_model_cache) - _max_cache_size
        for i in range(items_to_remove):
            key = sorted_items[i][0]
            logger.info(f"Removing old model from cache to enforce size limit: {key}")
            _cleanup_model_entry(key)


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

            # Flag to track if we're using device_map (Accelerate)
            using_accelerate = False

            # Set device map depending on available hardware
            if device == "cuda":
                # Set quantization if GPU available and requested
                if quantization in (4, 8) and _HAS_BITSANDBYTES:
                    device_map = "auto"
                    model_kwargs = get_quantization_config(bits=quantization, device_map=device_map)
                    logger.info(f"Using {quantization}-bit quantization for {model_id}")
                    using_accelerate = True
                else:
                    # Standard CUDA setup
                    model_kwargs = {
                        "torch_dtype": dtype,
                        "low_cpu_mem_usage": True,
                        "device_map": "auto",
                    }
                    using_accelerate = True
            elif device == "mps":
                # Apple Silicon optimization
                model_kwargs = {
                    "torch_dtype": dtype,
                    "low_cpu_mem_usage": True,
                }
                using_accelerate = False
            else:
                # CPU fallback
                model_kwargs = {
                    "torch_dtype": dtype,
                    "low_cpu_mem_usage": True,
                }
                using_accelerate = False

            # Add platform-specific optimizations
            if platform.system() == "Windows":
                # Windows-specific: limit threads to avoid system slowdown
                if "OMP_NUM_THREADS" not in os.environ:
                    os.environ["OMP_NUM_THREADS"] = "4"

            # Use Accelerate for efficient loading if available and on CUDA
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

                    # Use dynamic memory allocation based on model size and available hardware
                    memory_map = get_memory_requirements(model_id)
                    logger.info(f"Using dynamic memory allocation map: {memory_map}")

                    # Double-check that memory map is properly formatted (redundant but safer)
                    memory_map = validate_memory_map(memory_map)

                    try:
                        memory_device_map = infer_auto_device_map(
                            empty_model,
                            max_memory=memory_map,
                            dtype=dtype
                        )
                    except ValueError as e:
                        logger.error(f"Error in device map calculation: {e}")
                        logger.warning("Falling back to conservative default device map")
                        # Fallback to a very conservative default
                        memory_device_map = {"cpu": [module for module in empty_model.modules()]}
                    except Exception as e:
                        logger.error(f"Unexpected error in device map calculation: {e}")
                        logger.error(traceback.format_exc())
                        # Use a simple fallback
                        memory_device_map = {"cpu": [module for module in empty_model.modules()]}

                    # Override device map with optimized one
                    model_kwargs["device_map"] = memory_device_map
                    logger.info(f"Using optimized device map: {memory_device_map}")
                    using_accelerate = True
                except Exception as e:
                    logger.warning(f"Error using Accelerate for device map: {e}")
                    logger.warning(f"Memory map that caused the error: {memory_map}")
                    logger.warning(f"Exception type: {type(e).__name__}")
                    if hasattr(e, '__traceback__'):
                        logger.warning(f"Traceback: {traceback.format_tb(e.__traceback__)}")
                    using_accelerate = False

            # Import pipeline here to avoid circular imports
            from transformers import pipeline

            # Build pipeline kwargs
            pipeline_kwargs = {
                "model": model_id,
                "model_kwargs": model_kwargs,
                "return_full_text": False,
                "trust_remote_code": True,
                "cache_dir": os.path.join(models_dir, "transformers")
            }

            # CRITICAL: Only add device parameter if NOT using Accelerate
            if not using_accelerate:
                logger.info(f"Adding device={device} parameter to pipeline")
                if device == "cuda":
                    pipeline_kwargs["device"] = 0
                elif device == "mps":
                    pipeline_kwargs["device"] = "mps"
                else:
                    pipeline_kwargs["device"] = -1
            else:
                logger.info("Using Accelerate device_map - omitting device parameter")

            # Load model
            logger.info(f"Creating pipeline with kwargs: {pipeline_kwargs}")
            model = pipeline("text-generation", **pipeline_kwargs)

            # Log actual device
            if hasattr(model, "device"):
                device_str = str(model.device)
            elif hasattr(model, "model") and hasattr(model.model, "device"):
                device_str = str(model.model.device)
            else:
                device_str = f"Unknown (intended: {device})"

            logger.info(f"Model loaded on device: {device_str}")
            print(f"Model {model_id} successfully loaded on {device_str}")

            # Cache the model using enhanced cache system
            cache_model(model_id, tokenizer, model)

            logger.info(f"Successfully preloaded model {model_id}")

        except Exception as e:
            logger.error(f"Error preloading model: {e}")
            logger.error(traceback.format_exc())

    thread = threading.Thread(target=_preload, daemon=True)
    thread.start()


def get_cached_model(model_id: str) -> Tuple[Any, Any]:
    """Get a model from cache with expiration check."""
    with _cache_lock:
        if model_id not in _model_cache:
            return None, None

        cache_entry = _model_cache[model_id]
        current_time = time.time()

        # Check if expired
        if current_time - cache_entry.get("timestamp", 0) > _cache_ttl:
            logger.info(f"Model cache expired for: {model_id}")
            _cleanup_model_entry(model_id)
            return None, None

        # Update access time
        cache_entry["last_accessed"] = current_time
        cache_entry["access_count"] = cache_entry.get("access_count", 0) + 1

        tokenizer = cache_entry.get("tokenizer")
        model = cache_entry.get("model")

        logger.debug(f"Cache hit for model: {model_id}")
        return tokenizer, model


def cache_model(model_id: str, tokenizer: Any, model: Any):
    """Cache a model with metadata."""
    with _cache_lock:
        # Clean up expired models first
        _cleanup_expired_models()

        # Enforce size limit
        _enforce_cache_size_limit()

        current_time = time.time()
        _model_cache[model_id] = {
            "tokenizer": tokenizer,
            "model": model,
            "timestamp": current_time,
            "last_accessed": current_time,
            "access_count": 1
        }

        logger.info(f"Cached model: {model_id} (cache size: {len(_model_cache)})")


def get_model_size_category(model_id: str) -> str:
    """
    Determine the size category of a model based on its ID or name.

    Args:
        model_id: The model identifier (e.g., "google/gemma-2b", "microsoft/phi-2")

    Returns:
        A string representing the model's size category: tiny, small, medium, large, xlarge, xxlarge
    """
    # Extract parameter count from model ID if possible
    size_match = re.search(r'(\d+)b\b', model_id.lower())
    b_match = re.search(r'-(\d+\.?\d*)b', model_id.lower())

    size_in_billions = None

    # If we have a direct parameter size in the model name
    if size_match:
        try:
            size_in_billions = float(size_match.group(1))
            logger.debug(f"Extracted model size from model ID: {size_in_billions}B parameters")
        except ValueError:
            pass
    elif b_match:
        try:
            size_in_billions = float(b_match.group(1))
            logger.debug(f"Extracted model size from model ID: {size_in_billions}B parameters")
        except ValueError:
            pass

    # If we couldn't extract from the name, use a lookup for common models
    if size_in_billions is None:
        model_name_lower = model_id.lower()

        # Known model sizes lookup
        known_models = {
            # Tiny models
            "distilbert": "tiny",
            "mobilevit": "tiny",
            "tiny-llama": "tiny",
            "flan-t5-small": "tiny",

            # Small models
            "phi-1": "small",
            "phi-1.5": "small",
            "gemma-2b": "small",
            "cerebras-gpt-1.3b": "small",
            "stable-lm-1.6b": "small",

            # Medium models
            "phi-2": "medium",
            "flan-t5-base": "medium",
            "gemma-3-1b-it": "medium",
            "gemma-3-1b": "medium",

            # Large models
            "llama-7b": "large",
            "mistral-7b": "large",
            "mpt-7b": "large",
            "flan-t5-large": "large",

            # XLarge models
            "llama-13b": "xlarge",
            "flan-t5-xl": "xlarge",

            # XXLarge models
            "llama-70b": "xxlarge",
            "llama-65b": "xxlarge",
            "falcon-40b": "xxlarge",
            "flan-t5-xxl": "xxlarge"
        }

        for model_pattern, size in known_models.items():
            if model_pattern in model_name_lower:
                logger.debug(f"Matched model to known size category: {size}")
                return size

        # Default to medium if we can't determine the size
        logger.debug(f"Could not determine model size for {model_id}, defaulting to 'medium'")
        return "medium"

    # Determine category based on parameter count
    for category, threshold in sorted(MODEL_SIZES.items(), key=lambda x: x[1]):
        if size_in_billions <= threshold:
            logger.debug(f"Categorized model as {category} based on size {size_in_billions}B parameters")
            return category

    # If it's larger than all thresholds, it's xxlarge
    return "xxlarge"


def get_gpu_memory_info() -> Dict[str, Any]:
    """
    Get detailed information about GPU memory availability.

    Returns:
        Dictionary with GPU memory information or empty dict if not available
    """
    memory_info = {}

    if _HAS_TORCH and torch.cuda.is_available():
        try:
            device_count = torch.cuda.device_count()
            memory_info["device_count"] = device_count
            memory_info["devices"] = {}

            for i in range(device_count):
                device_props = torch.cuda.get_device_properties(i)
                total_memory = device_props.total_memory
                allocated_memory = torch.cuda.memory_allocated(i)
                reserved_memory = torch.cuda.memory_reserved(i)
                free_memory = total_memory - allocated_memory

                memory_info["devices"][i] = {
                    "name": device_props.name,
                    "total_bytes": total_memory,
                    "total_gb": round(total_memory / (1024 ** 3), 2),
                    "allocated_bytes": allocated_memory,
                    "allocated_gb": round(allocated_memory / (1024 ** 3), 2),
                    "reserved_bytes": reserved_memory,
                    "reserved_gb": round(reserved_memory / (1024 ** 3), 2),
                    "free_bytes": free_memory,
                    "free_gb": round(free_memory / (1024 ** 3), 2),
                    "compute_capability": f"{device_props.major}.{device_props.minor}"
                }
        except Exception as e:
            logger.warning(f"Error getting GPU memory info: {e}")

    return memory_info


def get_system_memory_info() -> Dict[str, Any]:
    """
    Get information about system memory (RAM) availability.

    Returns:
        Dictionary with system memory information or empty dict if not available
    """
    memory_info = {}

    # Try to get system memory info using psutil
    if HAS_PSUTIL:
        try:
            virtual_memory = psutil.virtual_memory()
            memory_info["total_bytes"] = virtual_memory.total
            memory_info["total_gb"] = round(virtual_memory.total / (1024 ** 3), 2)
            memory_info["available_bytes"] = virtual_memory.available
            memory_info["available_gb"] = round(virtual_memory.available / (1024 ** 3), 2)
            memory_info["used_bytes"] = virtual_memory.used
            memory_info["used_gb"] = round(virtual_memory.used / (1024 ** 3), 2)
            memory_info["percent_used"] = virtual_memory.percent
        except Exception as e:
            logger.warning(f"Error getting system memory info with psutil: {e}")

    # Fallback to platform-specific methods if psutil failed or isn't available
    if not memory_info:
        try:
            if platform.system() == "Windows":
                import ctypes
                kernel32 = ctypes.windll.kernel32
                c_ulonglong = ctypes.c_ulonglong

                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", c_ulonglong),
                        ("ullAvailPhys", c_ulonglong),
                        ("ullTotalPageFile", c_ulonglong),
                        ("ullAvailPageFile", c_ulonglong),
                        ("ullTotalVirtual", c_ulonglong),
                        ("ullAvailVirtual", c_ulonglong),
                        ("ullAvailExtendedVirtual", c_ulonglong),
                    ]

                memory_status = MEMORYSTATUSEX()
                memory_status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                kernel32.GlobalMemoryStatusEx(ctypes.byref(memory_status))

                memory_info["total_bytes"] = memory_status.ullTotalPhys
                memory_info["total_gb"] = round(memory_status.ullTotalPhys / (1024 ** 3), 2)
                memory_info["available_bytes"] = memory_status.ullAvailPhys
                memory_info["available_gb"] = round(memory_status.ullAvailPhys / (1024 ** 3), 2)
                memory_info["percent_used"] = memory_status.dwMemoryLoad

            elif platform.system() == "Linux":
                # Read from /proc/meminfo
                with open('/proc/meminfo', 'r') as f:
                    meminfo = f.readlines()

                mem_total = 0
                mem_available = 0

                for line in meminfo:
                    if line.startswith('MemTotal:'):
                        mem_total = int(line.split()[1]) * 1024  # Convert from KB to bytes
                    elif line.startswith('MemAvailable:'):
                        mem_available = int(line.split()[1]) * 1024  # Convert from KB to bytes

                if mem_total > 0:
                    memory_info["total_bytes"] = mem_total
                    memory_info["total_gb"] = round(mem_total / (1024 ** 3), 2)
                    memory_info["available_bytes"] = mem_available
                    memory_info["available_gb"] = round(mem_available / (1024 ** 3), 2)
                    memory_info["percent_used"] = round(100 * (1 - mem_available / mem_total), 2)

            elif platform.system() == "Darwin":  # macOS
                import subprocess

                # Use sysctl to get total memory
                total_output = subprocess.check_output(['sysctl', 'hw.memsize']).decode('utf-8')
                total_memory = int(total_output.split()[1])

                # Use vm_stat to get page info
                vm_stat = subprocess.check_output(['vm_stat']).decode('utf-8')

                # Parse vm_stat output
                page_size = 4096  # Default page size for macOS
                pages_free = 0
                pages_active = 0
                pages_inactive = 0
                pages_speculative = 0

                for line in vm_stat.splitlines():
                    if 'page size of' in line:
                        page_size = int(line.split()[-2])
                    elif 'Pages free:' in line:
                        pages_free = int(line.split()[2].strip('.'))
                    elif 'Pages active:' in line:
                        pages_active = int(line.split()[2].strip('.'))
                    elif 'Pages inactive:' in line:
                        pages_inactive = int(line.split()[2].strip('.'))
                    elif 'Pages speculative:' in line:
                        pages_speculative = int(line.split()[2].strip('.'))

                # Calculate available memory
                available_memory = (pages_free + pages_inactive + pages_speculative) * page_size

                memory_info["total_bytes"] = total_memory
                memory_info["total_gb"] = round(total_memory / (1024 ** 3), 2)
                memory_info["available_bytes"] = available_memory
                memory_info["available_gb"] = round(available_memory / (1024 ** 3), 2)
                memory_info["percent_used"] = round(100 * (1 - available_memory / total_memory), 2)

        except Exception as e:
            logger.warning(f"Error getting system memory info with platform-specific method: {e}")

    return memory_info


def validate_memory_map(memory_map: Dict[Union[int, str], Any]) -> Dict[Union[int, str], str]:
    """
    Ensure all memory map values are properly formatted strings for Accelerate.

    Args:
        memory_map: Dictionary mapping device IDs to memory values

    Returns:
        Dictionary with properly formatted memory strings
    """
    # Handle the case where memory_map is None
    if memory_map is None:
        logger.warning("Received None memory map, returning default values")
        return {0: "3GiB", "cpu": "8GiB"}
    validated_map = {}

    for key, value in memory_map.items():
        # Ensure keys are proper types (convert string numbers to int for device IDs)
        new_key = key
        if isinstance(key, str) and key.isdigit():
            new_key = int(key)
        # Handle special case of "cpu"
        elif isinstance(key, str) and key.lower() == "cpu":
            new_key = "cpu"

        # Skip None values
        if value is None:
            continue

        # Already a properly formatted string
        if isinstance(value, str) and any(value.endswith(suffix) for suffix in ['GB', 'GiB', 'MB', 'MiB']):
            validated_map[new_key] = value
        # Integer or float value (assumed to be in GB)
        elif isinstance(value, (int, float)):
            validated_map[new_key] = f"{int(value)}GiB"
        # String that's a number
        elif isinstance(value, str) and value.replace('.', '', 1).isdigit():
            validated_map[new_key] = f"{value}GiB"
        # Other strings - pass through as is
        elif isinstance(value, str):
            validated_map[new_key] = value
        # Skip other types
        else:
            logger.warning(f"Skipping invalid memory value for device {new_key}: {value} (type: {type(value)})")

        # Log key conversion if it happened
        if new_key != key:
            logger.info(f"Converted memory map key from {key} ({type(key)}) to {new_key} ({type(new_key)})")

    return validated_map


def get_memory_requirements(model_id: str, default_gpu_percent: float = 80.0) -> Dict[Union[int, str], str]:
    """
    Dynamically determine memory requirements based on available hardware and model size.

    Args:
        model_id: The model identifier to load
        default_gpu_percent: The default percentage of GPU memory to use if dynamic detection fails

    Returns:
        A dictionary mapping device IDs to memory strings (e.g., {0: "3GiB", "cpu": "8GiB"})
    """
    logger.info(f"Determining memory requirements for model {model_id}")

    # Get model size category
    model_category = get_model_size_category(model_id)
    logger.info(f"Model {model_id} categorized as: {model_category}")

    # Define memory percentage to use based on model size
    # More conservative (lower percentages) for larger models
    memory_percent_map = {
        "tiny": 90,  # Use up to 90% of available memory for tiny models
        "small": 85,  # Use up to 85% for small models
        "medium": 80,  # Use up to 80% for medium models
        "large": 75,  # Use up to 75% for large models
        "xlarge": 70,  # Use up to 70% for xlarge models
        "xxlarge": 65  # Use up to 65% for xxlarge models
    }

    # Get the percentage to use based on model category, fallback to default if not found
    memory_percent = memory_percent_map.get(model_category, default_gpu_percent)
    logger.info(f"Using {memory_percent}% of available memory for {model_category} model")

    # Memory requirements result
    memory_map = {}

    # Get GPU memory info
    gpu_memory = get_gpu_memory_info()

    if gpu_memory and gpu_memory.get("device_count", 0) > 0:
        # We have GPU memory info, calculate for each device
        for device_id, device_info in gpu_memory.get("devices", {}).items():
            # Calculate safe memory to use (leave some headroom for CUDA operations)
            total_gb = device_info.get("total_gb", 0)

            if total_gb > 0:
                # Calculate memory to use based on percentage
                usable_gb = total_gb * (memory_percent / 100.0)

                # Add some constraints based on model size
                if model_category == "xxlarge" and usable_gb < 40:
                    logger.warning(
                        f"Device {device_id} has insufficient memory for xxlarge model (needs 40GB+, has {total_gb}GB)")
                    # Skip this device or allocate minimum
                    if total_gb >= 10:  # If at least 10GB, use it but with reduced allocation
                        usable_gb = min(usable_gb,
                                        total_gb * 0.6)  # Use at most 60% for very large models on smaller GPUs
                    else:
                        continue  # Skip this device if too small

                elif model_category == "xlarge" and usable_gb < 20:
                    logger.warning(
                        f"Device {device_id} has limited memory for xlarge model (ideal: 20GB+, has {total_gb}GB)")
                    # Reduce allocation for smaller GPUs
                    if total_gb >= 8:  # If at least 8GB, use it but with reduced allocation
                        usable_gb = min(usable_gb, total_gb * 0.65)  # Use at most 65% for xlarge models on smaller GPUs

                elif model_category == "large" and usable_gb < 8:
                    logger.warning(
                        f"Device {device_id} has limited memory for large model (ideal: 8GB+, has {total_gb}GB)")
                    # Reduce allocation for smaller GPUs
                    if total_gb >= 4:  # If at least 4GB, use it but with reduced allocation
                        usable_gb = min(usable_gb, total_gb * 0.7)  # Use at most 70% for large models on smaller GPUs

                # Format for Accelerate
                memory_str = f"{int(usable_gb)}GiB"
                memory_map[device_id] = memory_str
                logger.info(f"Allocating {memory_str} for device {device_id} (total: {total_gb}GB)")
    else:
        # Fallback: no GPU memory info available
        # Use a reasonable default for CUDA device 0
        memory_map[0] = "3GiB"  # Conservative default if we can't get actual memory info
        logger.warning(f"Could not detect GPU memory, using default allocation: {memory_map[0]}")

    # Get system memory for CPU offloading
    system_memory = get_system_memory_info()

    if system_memory and "available_gb" in system_memory:
        # Calculate CPU memory to use (more conservative than GPU)
        total_gb = system_memory["available_gb"]

        if total_gb > 0:
            # Use a lower percentage for CPU offloading to leave room for other processes
            cpu_percent = max(30, memory_percent - 20)  # At least 30%, but generally 20% less than GPU percentage
            usable_gb = total_gb * (cpu_percent / 100.0)

            # Cap based on model size
            if model_category == "xxlarge":
                usable_gb = min(usable_gb, 32)  # Cap at 32GB for xxlarge models
            elif model_category == "xlarge":
                usable_gb = min(usable_gb, 24)  # Cap at 24GB for xlarge models
            elif model_category == "large":
                usable_gb = min(usable_gb, 16)  # Cap at 16GB for large models
            else:
                usable_gb = min(usable_gb, 12)  # Cap at 12GB for medium and smaller models

            # Format for Accelerate
            memory_str = f"{int(usable_gb)}GiB"
            memory_map["cpu"] = memory_str
            logger.info(f"Allocating {memory_str} for CPU offloading (available: {total_gb}GB)")
    else:
        # Fallback: no system memory info available
        # Use reasonable defaults based on model size
        cpu_memory_defaults = {
            "tiny": "4GiB",
            "small": "6GiB",
            "medium": "8GiB",
            "large": "12GiB",
            "xlarge": "16GiB",
            "xxlarge": "24GiB"
        }
        memory_map["cpu"] = cpu_memory_defaults.get(model_category, "8GiB")
        logger.warning(f"Could not detect system memory, using default allocation: {memory_map['cpu']}")

    # Validate memory map to ensure proper formatting
    validated_map = validate_memory_map(memory_map)

    logger.info(f"Final memory allocation map: {validated_map}")
    return validated_map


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
                "total_gb": round(total_memory / (1024 ** 3), 2),
                "used_gb": round(allocated_memory / (1024 ** 3), 2),
                "free_gb": round(free_memory / (1024 ** 3), 2),
                "percent_used": round((allocated_memory / total_memory) * 100, 2)
            }
        except Exception as e:
            logger.warning(f"Could not get GPU memory info: {e}")

    # Add system memory info
    system_memory = get_system_memory_info()
    if system_memory:
        env_info["system_memory"] = system_memory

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

    logger.info(f"Loading model {model_id} with device={device}, dtype={dtype}")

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

        # Flag to track if we're using device_map (Accelerate)
        using_accelerate = False

        # Configure model loading based on device and quantization
        if device == "cuda":
            # Apply quantization if requested
            if quantization in (4, 8) and _HAS_BITSANDBYTES:
                default_model_kwargs = get_quantization_config(bits=quantization)
                using_accelerate = True
                logger.info(f"Using {quantization}-bit quantization")
            else:
                default_model_kwargs = {
                    "torch_dtype": dtype,
                    "low_cpu_mem_usage": True,
                    "device_map": "auto"
                }
                using_accelerate = True
        elif device == "mps":
            default_model_kwargs = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True
            }
            using_accelerate = False
        else:
            # CPU
            default_model_kwargs = {
                "torch_dtype": dtype,
                "low_cpu_mem_usage": True
            }
            using_accelerate = False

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

                # Use dynamic memory allocation based on model size and available hardware
                memory_map = get_memory_requirements(model_id)
                logger.info(f"Using dynamic memory allocation map: {memory_map}")

                # Double-check that memory map is properly formatted (redundant but safer)
                memory_map = validate_memory_map(memory_map)

                try:
                    memory_device_map = infer_auto_device_map(
                        empty_model,
                        max_memory=memory_map,
                        dtype=dtype
                    )
                except ValueError as e:
                    logger.error(f"Error in device map calculation: {e}")
                    logger.warning("Falling back to conservative default device map")
                    # Fallback to a very conservative default
                    memory_device_map = {"cpu": [module for module in empty_model.modules()]}
                except Exception as e:
                    logger.error(f"Unexpected error in device map calculation: {e}")
                    logger.error(traceback.format_exc())
                    # Use a simple fallback
                    memory_device_map = {"cpu": [module for module in empty_model.modules()]}

                # Override device map with optimized one
                default_model_kwargs["device_map"] = memory_device_map
                logger.info(f"Using optimized device map: {memory_device_map}")
                using_accelerate = True
            except Exception as e:
                logger.warning(f"Error using Accelerate for device map: {e}")
                using_accelerate = False

        # Combine default kwargs with provided kwargs
        combined_kwargs = {**default_model_kwargs, **model_kwargs}

        # Create pipeline kwargs
        pipeline_kwargs = {
            "model": model_id,
            "model_kwargs": combined_kwargs,
            "trust_remote_code": True,
            "cache_dir": os.path.join(models_dir, "transformers")
        }

        # CRITICAL: Only add device parameter if NOT using Accelerate
        if not using_accelerate:
            logger.info(f"Adding device={device} parameter to pipeline")
            if device == "cuda":
                pipeline_kwargs["device"] = 0
            elif device == "mps":
                pipeline_kwargs["device"] = "mps"
            else:
                pipeline_kwargs["device"] = -1
        else:
            logger.info("Using Accelerate device_map - omitting device parameter")

        # Load the model with optimized settings
        logger.info(f"Creating pipeline with kwargs: {pipeline_kwargs}")
        model = pipeline(model_type, **pipeline_kwargs)

        # Verify actual device placement
        actual_device = None
        if hasattr(model, 'device'):
            actual_device = model.device
        elif hasattr(model, 'model') and hasattr(model.model, 'device'):
            actual_device = model.model.device

        if actual_device:
            logger.info(f"Model loaded on actual device: {actual_device}")
            if device == "cuda" and str(actual_device) != "cuda:0" and not using_accelerate:
                logger.warning(f"Requested CUDA device but model is on {actual_device}")

        # Cache the model
        cache_model(model_id, tokenizer, model)

        # Log success
        logger.info(f"Successfully loaded model {model_id} on {device}")

        return tokenizer, model

    except Exception as e:
        logger.error(f"Error loading model {model_id}: {e}")
        logger.error(traceback.format_exc())
        return None, None


def clear_model_cache(model_id: Optional[str] = None) -> None:
    """Clear model cache with proper cleanup."""
    with _cache_lock:
        if model_id is not None:
            if model_id in _model_cache:
                logger.info(f"Clearing specific model from cache: {model_id}")
                _cleanup_model_entry(model_id)
        else:
            logger.info("Clearing entire model cache")
            for key in list(_model_cache.keys()):
                _cleanup_model_entry(key)

    # Force garbage collection
    gc.collect()

    # Clear CUDA cache if available
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("CUDA cache cleared")
    except ImportError:
        pass


def get_cache_stats() -> Dict[str, Any]:
    """Get cache statistics."""
    with _cache_lock:
        return {
            "cache_size": len(_model_cache),
            "max_cache_size": _max_cache_size,
            "cache_ttl": _cache_ttl,
            "cached_models": list(_model_cache.keys()),
            "cache_details": {
                key: {
                    "timestamp": entry.get("timestamp"),
                    "last_accessed": entry.get("last_accessed"),
                    "access_count": entry.get("access_count", 0)
                }
                for key, entry in _model_cache.items()
            }
        }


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
            total = props.total_memory / (1024 ** 3)  # Convert to GB
            allocated = torch.cuda.memory_allocated(i) / (1024 ** 3)
            reserved = torch.cuda.memory_reserved(i) / (1024 ** 3)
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