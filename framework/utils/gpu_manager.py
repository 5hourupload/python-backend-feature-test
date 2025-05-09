# framework/utils/gpu_manager.py
import logging
import os
import gc
import sys
import subprocess
import platform
from typing import Dict, Any, Optional, List, Tuple

from .container_utils import (
    is_in_container, 
    get_cache_dir, 
    set_environment_variables, 
    get_platform_info, 
    is_windows_subsystem_for_linux,
    get_gpu_command_for_platform
)
from .gpu_diagnostics import get_gpu_info

logger = logging.getLogger(__name__)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    logger.warning("PyTorch not installed. GPU acceleration will not be available.")


class GPUManager:
    """
    Manages GPU resources across the application to prevent memory issues
    and ensure optimal resource allocation.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(GPUManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        # Set appropriate environment variables for the current environment
        set_environment_variables()

        # Get platform information
        self.platform_info = get_platform_info()
        self.system = self.platform_info["system"]
        self.in_container = is_in_container()
        self.in_wsl = is_windows_subsystem_for_linux()
        
        # Initialize state
        self.cuda_available = False
        self.mps_available = False
        self.device_count = 0
        self.device_names = []
        self.total_memory = 0
        self.allocated_memory = 0
        self.gpu_info = {}

        if self.in_container:
            logger.info("Running in container environment")
            
        if self.in_wsl:
            logger.info("Running in Windows Subsystem for Linux")

        if HAS_TORCH:
            # Collect detailed GPU diagnostics
            self.gpu_info = get_gpu_info()
            self._detect_gpus()
            self._log_detailed_gpu_info()

        self._initialized = True

    def _detect_gpus(self):
        """Detect available GPU resources with platform-aware fallbacks."""
        # First check using PyTorch's CUDA is_available
        if torch.cuda.is_available():
            self._setup_cuda_environment()
            return

        # If torch.cuda.is_available() returns False, try alternate methods
        # Check for MPS (Apple Silicon)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self._setup_mps_environment()
            return

        # For container environments, try platform-specific approaches
        if self.in_container:
            self._setup_container_gpu_environment()
            return
            
        # For WSL, try additional Windows+Linux specific approaches
        if self.in_wsl:
            self._setup_wsl_gpu_environment()
            return

        # Platform-specific fallbacks if no GPU detected yet
        if platform.system() == "Windows":
            self._setup_windows_gpu_environment()
        elif platform.system() == "Linux":
            self._setup_linux_gpu_environment()
        elif platform.system() == "Darwin":
            self._setup_macos_gpu_environment()
        else:
            # No GPU detected
            logger.warning("No GPU detected. Using CPU for computation.")

    def _setup_cuda_environment(self):
        """Set up CUDA environment when PyTorch detects CUDA."""
        self.cuda_available = True
        self.device_count = torch.cuda.device_count()

        for i in range(self.device_count):
            self.device_names.append(torch.cuda.get_device_name(i))

        self.total_memory = torch.cuda.get_device_properties(0).total_memory
        self.allocated_memory = torch.cuda.memory_allocated(0)

        logger.info(f"CUDA available: {self.cuda_available}")
        logger.info(f"GPU devices: {self.device_count}")
        logger.info(f"GPU names: {', '.join(self.device_names)}")
        logger.info(f"GPU memory: {self.total_memory / (1024 ** 2):.2f} MB")

    def _setup_mps_environment(self):
        """Set up Metal Performance Shaders environment for Apple Silicon."""
        self.mps_available = True
        self.device_count = 1
        self.device_names = ["Apple Silicon MPS"]
        logger.info("MPS (Metal Performance Shaders) available for Apple Silicon")

    def _setup_container_gpu_environment(self):
        """Special handling for container environments."""
        # Check if nvidia-smi is available in the container
        try:
            result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if result.returncode == 0:
                # nvidia-smi exists and returned success
                logger.warning("nvidia-smi detected, but PyTorch doesn't see CUDA. Possible container issue.")
                logger.warning("Will attempt to force CUDA usage.")

                # Try to force CUDA availability
                self._attempt_force_cuda()
                
                # If that didn't work, try setting environment variables and retry
                if not self.cuda_available:
                    logger.warning("Trying container-specific environment adjustments...")
                    
                    # Set NVIDIA runtime environment variables
                    os.environ["NVIDIA_VISIBLE_DEVICES"] = "all"
                    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                    
                    # Retry CUDA detection
                    if torch.cuda.is_available():
                        self._setup_cuda_environment()
        except:
            # nvidia-smi not available or failed
            logger.warning("nvidia-smi not available in container")

    def _setup_wsl_gpu_environment(self):
        """Special handling for WSL environments."""
        logger.info("Detected WSL environment. Applying WSL-specific GPU configurations.")
        
        # Check if CUDA is supported in this WSL instance
        try:
            # Check for NVIDIA driver in WSL
            result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if result.returncode == 0:
                logger.info("NVIDIA driver detected in WSL")
                
                # Set WSL-specific environment variables
                os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                
                # Try to force CUDA availability for WSL
                self._attempt_force_cuda()
        except:
            logger.warning("NVIDIA driver not detected in WSL")
            
            # Try to access Windows GPU through DirectML if available
            try:
                import torch_directml
                logger.info("DirectML backend available for Windows GPU access from WSL")
                # Add DirectML specific setup here if needed
            except ImportError:
                logger.warning("DirectML not available for Windows GPU access from WSL")

    def _setup_windows_gpu_environment(self):
        """Windows-specific GPU detection and configuration."""
        # Check for NVIDIA GPUs using Windows tools
        try:
            output = subprocess.check_output("wmic path win32_VideoController get name", shell=True).decode("utf-8")
            gpu_list = [line.strip() for line in output.split('\n') if line.strip() and "nvidia" in line.lower()]
            
            if gpu_list:
                logger.info(f"Windows detected NVIDIA GPU: {gpu_list}")
                
                # Try to reinstall or configure PyTorch for CUDA if NVIDIA GPU is detected
                logger.warning("NVIDIA GPU detected but PyTorch doesn't see CUDA.")
                logger.warning("Consider reinstalling PyTorch with CUDA support.")
                
                # Try forcing CUDA initialization again
                self._attempt_force_cuda()
        except Exception as e:
            logger.warning(f"Error detecting Windows GPUs: {e}")

    def _setup_linux_gpu_environment(self):
        """Linux-specific GPU detection and configuration."""
        # Try different Linux tools to detect GPUs
        try:
            # Try lspci first
            output = subprocess.check_output("lspci | grep -i 'vga\\|3d'", shell=True).decode("utf-8")
            
            if "nvidia" in output.lower():
                logger.info("Linux detected NVIDIA GPU but PyTorch doesn't see CUDA.")
                
                # Check if driver is installed
                try:
                    driver_output = subprocess.check_output("modinfo nvidia", shell=True).decode("utf-8")
                    if "version:" in driver_output:
                        driver_version = [line for line in driver_output.split('\n') if "version:" in line][0].split(':', 1)[1].strip()
                        logger.info(f"NVIDIA driver version: {driver_version}")
                        
                        # Try forcing CUDA initialization again
                        self._attempt_force_cuda()
                except:
                    logger.warning("NVIDIA driver not properly installed")
        except:
            logger.warning("Could not detect GPUs using Linux tools")

    def _setup_macos_gpu_environment(self):
        """macOS-specific GPU detection and configuration."""
        # On macOS, check if we can use MPS for Apple Silicon
        if platform.machine() == 'arm64':  # M1/M2 chip
            logger.info("Apple Silicon detected")
            
            # Check PyTorch version for MPS support
            if HAS_TORCH and int(torch.__version__.split('.')[0]) >= 2:
                logger.info("PyTorch 2.0+ detected, which should support MPS")
                
                # Check MPS availability explicitly
                if hasattr(torch, 'backends') and hasattr(torch.backends, 'mps'):
                    mps_available = torch.backends.mps.is_available()
                    logger.info(f"MPS availability explicitly checked: {mps_available}")
                    
                    if mps_available:
                        self._setup_mps_environment()
            else:
                logger.warning("PyTorch version may not support MPS. Consider upgrading to PyTorch 2.0+")

    def _attempt_force_cuda(self):
        """Attempt to force CUDA usage when PyTorch doesn't detect it automatically."""
        try:
            # Try to manually initialize CUDA context
            import torch.cuda
            torch.cuda.init()

            # Re-check CUDA availability
            if torch.cuda.is_available():
                self.cuda_available = True
                self.device_count = torch.cuda.device_count()

                for i in range(self.device_count):
                    self.device_names.append(torch.cuda.get_device_name(i))

                logger.info(f"Successfully forced CUDA initialization. Detected {self.device_count} devices.")
            else:
                logger.warning("Failed to force CUDA initialization.")
        except Exception as e:
            logger.warning(f"Error forcing CUDA initialization: {e}")

    def _log_detailed_gpu_info(self):
        """Log detailed information about GPU configuration."""
        logger.info(f"PyTorch version: {torch.__version__}")
        logger.info(f"Python version: {sys.version}")
        logger.info(f"Platform: {self.system}")
        logger.info(f"In container: {self.in_container}")
        logger.info(f"In WSL: {self.in_wsl}")
        logger.info(f"CUDA available (torch.cuda.is_available): {torch.cuda.is_available()}")

        # Check if CUDA_VISIBLE_DEVICES is set
        cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "Not set")
        logger.info(f"CUDA_VISIBLE_DEVICES environment variable: {cuda_devices}")

        # Check PyTorch's CUDA build information
        if hasattr(torch, 'version') and hasattr(torch.version, 'cuda'):
            logger.info(f"PyTorch CUDA version: {torch.version.cuda}")

        # Check if PyTorch can see CUDA devices
        if hasattr(torch.cuda, 'device_count'):
            logger.info(f"PyTorch CUDA device count: {torch.cuda.device_count()}")

        # Log GPU information from diagnostics
        if self.gpu_info:
            gpus = self.gpu_info.get("gpu_hardware", [])
            if gpus:
                logger.info(f"GPU diagnostics detected {len(gpus)} hardware device(s):")
                for i, gpu in enumerate(gpus):
                    name = gpu.get('name', 'Unknown')
                    logger.info(f"  GPU {i+1}: {name}")
            
            # Log any recommendations
            recommendations = self.gpu_info.get("recommendations", [])
            if recommendations:
                logger.info("GPU setup recommendations:")
                for rec in recommendations:
                    logger.info(f"  - {rec}")

    def _log_system_gpu_info(self):
        """Log system GPU information with platform-specific approaches."""
        try:
            # Get the appropriate GPU information command for the current platform
            cmd, cmd_desc = get_gpu_command_for_platform()
            logger.info(f"Running {cmd_desc}...")
            
            try:
                gpu_info = subprocess.check_output(cmd, shell=True).decode("utf-8")
                logger.info(f"System GPU information ({cmd_desc}):\n{gpu_info}")
            except Exception as e:
                logger.warning(f"Failed to run GPU information command: {e}")
                
        except Exception as e:
            logger.warning(f"Error getting system GPU information: {e}")

    def _log_nvidia_info(self):
        """Log NVIDIA-specific information."""
        try:
            # Try to get NVIDIA driver version
            try:
                driver_version = subprocess.check_output("nvidia-smi --query-gpu=driver_version --format=csv,noheader",
                                                     shell=True).decode("utf-8").strip()
                logger.info(f"NVIDIA driver version: {driver_version}")
            except:
                logger.warning("Could not get NVIDIA driver version")

            # Try to get NVIDIA SMI output
            try:
                nvidia_smi = subprocess.check_output("nvidia-smi", shell=True).decode("utf-8")
                # Just log a summary, not the full output
                logger.info(f"NVIDIA-SMI available and working")
            except:
                logger.warning("nvidia-smi command failed or not found")

            # Try to get CUDA version from nvcc if available
            try:
                cuda_version = subprocess.check_output("nvcc --version", shell=True).decode("utf-8")
                logger.info(f"NVCC CUDA version:\n{cuda_version}")
            except:
                logger.info("NVCC not found in PATH")
        except Exception as e:
            logger.warning(f"Error checking NVIDIA tools: {e}")

    def get_best_device(self) -> str:
        """Get the best available device for computation."""
        if self.cuda_available:
            return "cuda"
        elif self.mps_available:
            return "mps"
        else:
            return "cpu"

    def get_device_info(self) -> Dict[str, Any]:
        """Get detailed information about available devices."""
        info = {
            "cuda_available": self.cuda_available,
            "mps_available": self.mps_available,
            "device_count": self.device_count,
            "device_names": self.device_names,
            "best_device": self.get_best_device(),
            "platform": self.system,
            "in_container": self.in_container,
            "in_wsl": self.in_wsl
        }

        if self.cuda_available:
            free_memory = self.total_memory - torch.cuda.memory_allocated(0)
            info["total_memory_mb"] = self.total_memory / (1024 ** 2)
            info["free_memory_mb"] = free_memory / (1024 ** 2)
            info["utilization_percent"] = (torch.cuda.memory_allocated(0) / self.total_memory) * 100

        return info

    def clean_gpu_memory(self):
        """Free up GPU memory by clearing CUDA cache and running garbage collection."""
        if not self.cuda_available:
            return

        try:
            initial_allocated = torch.cuda.memory_allocated(0)

            # Clear CUDA cache
            torch.cuda.empty_cache()

            # Run garbage collection
            gc.collect()

            current_allocated = torch.cuda.memory_allocated(0)
            freed_memory = initial_allocated - current_allocated

            if freed_memory > 0:
                logger.info(f"Freed {freed_memory / (1024 ** 2):.2f} MB of GPU memory")

            # Update allocated memory
            self.allocated_memory = current_allocated

        except Exception as e:
            logger.error(f"Error cleaning GPU memory: {e}")

    def get_dtype_for_device(self, device: Optional[str] = None) -> 'torch.dtype':
        """Get the optimal dtype for the given device."""
        if not device:
            device = self.get_best_device()

        if device == "cuda":
            # Check if BF16 is supported (newer GPUs)
            if hasattr(torch.cuda, 'is_bf16_supported') and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            else:
                return torch.float16
        elif device == "mps":
            return torch.float16
        else:
            return torch.float32

    def log_memory_usage(self):
        """Log current GPU memory usage."""
        if not self.cuda_available:
            return

        try:
            allocated = torch.cuda.memory_allocated(0)
            reserved = torch.cuda.memory_reserved(0)
            free = self.total_memory - allocated

            logger.info(f"GPU Memory - Allocated: {allocated / (1024 ** 2):.2f} MB, "
                        f"Reserved: {reserved / (1024 ** 2):.2f} MB, "
                        f"Free: {free / (1024 ** 2):.2f} MB")
        except Exception as e:
            logger.error(f"Error logging memory usage: {e}")
            
    def run_diagnostics(self) -> Dict[str, Any]:
        """
        Run a comprehensive GPU diagnostic and return the results.
        """
        if not self.gpu_info:
            from .gpu_diagnostics import get_gpu_info
            self.gpu_info = get_gpu_info()
            
        return self.gpu_info