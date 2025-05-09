# framework/utils/gpu_diagnostics.py
import os
import sys
import logging
import platform
import subprocess
import importlib.util
from typing import Dict, List, Tuple, Optional, Any

from .container_utils import is_in_container, is_windows_subsystem_for_linux, get_gpu_command_for_platform

logger = logging.getLogger(__name__)


class GPUDiagnostics:
    """
    Platform-aware GPU diagnostics utility that detects and provides detailed information
    about GPU hardware and software configuration.
    """

    def __init__(self):
        """Initialize GPU diagnostics."""
        self.system = platform.system()
        self.in_container = is_in_container()
        self.in_wsl = is_windows_subsystem_for_linux()
        
        # Import torch conditionally
        self.torch_available = False
        self.cuda_available = False
        self.mps_available = False
        self.torch_version = None
        self.cuda_version = None
        
        # Check if PyTorch is available
        self._check_pytorch_availability()

    def _check_pytorch_availability(self) -> None:
        """Check if PyTorch is available and initialize related attributes."""
        try:
            import torch
            self.torch_available = True
            self.torch_version = torch.__version__
            
            # Check for CUDA support
            if hasattr(torch, 'cuda') and hasattr(torch.cuda, 'is_available'):
                self.cuda_available = torch.cuda.is_available()
                self.cuda_version = torch.version.cuda if hasattr(torch.version, 'cuda') else None
            else:
                self.cuda_available = False
                
            # Check for MPS support (Apple Silicon)
            if hasattr(torch, 'backends') and hasattr(torch.backends, 'mps'):
                self.mps_available = torch.backends.mps.is_available()
            else:
                self.mps_available = False
                
        except ImportError:
            self.torch_available = False
            self.cuda_available = False
            self.mps_available = False
            logger.warning("PyTorch not installed. GPU acceleration may not be available.")

    def run_diagnostics(self) -> Dict[str, Any]:
        """
        Run a comprehensive GPU diagnostics suite and return the results.
        
        Returns:
            Dict containing all diagnostic information
        """
        results = {
            "system_info": self._get_system_info(),
            "gpu_hardware": self._detect_gpu_hardware(),
            "pytorch_info": self._get_pytorch_info(),
            "cuda_info": self._get_cuda_info() if self.cuda_available else None,
            "driver_info": self._get_driver_info(),
            "cuda_devices": self._get_cuda_devices() if self.cuda_available else [],
            "mps_info": self._get_mps_info() if self.mps_available else None,
            "environment_vars": self._get_relevant_env_vars(),
            "recommendations": self._generate_recommendations()
        }
        
        # Log a summary of the findings
        self._log_diagnostic_summary(results)
        
        return results
    
    def _get_system_info(self) -> Dict[str, str]:
        """Get system information relevant to GPU usage."""
        return {
            "platform": self.system,
            "python_version": platform.python_version(),
            "in_container": str(self.in_container),
            "in_wsl": str(self.in_wsl),
            "processor": platform.processor(),
            "machine": platform.machine(),
            "release": platform.release(),
            "version": platform.version()
        }
        
    def _detect_gpu_hardware(self) -> List[Dict[str, str]]:
        """
        Detect GPU hardware using platform-specific approaches.
        """
        gpu_list = []
        
        if self.system == "Windows":
            gpu_list = self._detect_windows_gpus()
        elif self.system == "Linux":
            gpu_list = self._detect_linux_gpus()
        elif self.system == "Darwin":  # macOS
            gpu_list = self._detect_macos_gpus()
        
        return gpu_list
    
    def _detect_windows_gpus(self) -> List[Dict[str, str]]:
        """Detect GPUs on Windows using WMI."""
        gpus = []
        
        try:
            # Use WMIC to get GPU information
            cmd = "wmic path win32_VideoController get Caption,Description,DriverVersion,VideoModeDescription /format:list"
            output = self._run_command(cmd)
            
            # Parse the output
            current_gpu = {}
            for line in output.split('\n'):
                line = line.strip()
                if not line:
                    if current_gpu:
                        gpus.append(current_gpu)
                        current_gpu = {}
                    continue
                
                if ':' in line:
                    key, value = line.split(':', 1)
                    key = key.strip()
                    value = value.strip()
                    
                    if key == 'Caption':
                        current_gpu['name'] = value
                    elif key == 'Description':
                        current_gpu['description'] = value
                    elif key == 'DriverVersion':
                        current_gpu['driver_version'] = value
                    elif key == 'VideoModeDescription':
                        current_gpu['video_mode'] = value
            
            # Add the last GPU if it exists
            if current_gpu:
                gpus.append(current_gpu)
                
            # If no GPUs were detected, try the simpler query
            if not gpus:
                simple_cmd = "wmic path win32_VideoController get name"
                output = self._run_command(simple_cmd)
                
                for line in output.split('\n')[1:]:  # Skip header
                    line = line.strip()
                    if line and line.lower() != "name":
                        gpus.append({"name": line})
            
        except Exception as e:
            logger.error(f"Error detecting Windows GPUs: {e}")
            
        return gpus
    
    def _detect_linux_gpus(self) -> List[Dict[str, str]]:
        """Detect GPUs on Linux using multiple methods."""
        gpus = []
        
        # Try nvidia-smi first for NVIDIA GPUs
        try:
            cmd = "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"
            output = self._run_command(cmd)
            
            for line in output.strip().split('\n'):
                if line.strip():
                    parts = [part.strip() for part in line.split(',')]
                    
                    if len(parts) >= 3:
                        gpus.append({
                            "name": parts[0],
                            "driver_version": parts[1],
                            "memory": parts[2],
                            "type": "NVIDIA"
                        })
        except Exception:
            # If nvidia-smi fails, try lspci
            pass
        
        # If no NVIDIA GPUs were found, try lspci
        if not gpus:
            try:
                cmd = "lspci | grep -i 'vga\\|3d\\|2d'"
                output = self._run_command(cmd)
                
                for line in output.strip().split('\n'):
                    if line.strip():
                        # Extract the GPU name (assuming format like "00:02.0 VGA compatible controller: Intel Corporation...")
                        parts = line.split(': ', 1)
                        if len(parts) > 1:
                            gpu_info = parts[1].split(' (')[0]
                            # Further split the company and model if possible
                            company_parts = gpu_info.split(' ', 1)
                            
                            gpu = {
                                "name": gpu_info
                            }
                            
                            if len(company_parts) > 1:
                                gpu["manufacturer"] = company_parts[0]
                                gpu["model"] = company_parts[1]
                            
                            gpus.append(gpu)
            except Exception:
                pass
        
        # Try lshw as another fallback
        if not gpus:
            try:
                cmd = "lshw -C display -json"
                output = self._run_command(cmd)
                
                try:
                    import json
                    # Parse JSON output from lshw
                    display_data = json.loads(output)
                    
                    # Handle both single display and list of displays
                    if isinstance(display_data, list):
                        for display in display_data:
                            if "product" in display:
                                gpu = {
                                    "name": display["product"],
                                    "vendor": display.get("vendor", "Unknown"),
                                    "description": display.get("description", "")
                                }
                                gpus.append(gpu)
                    elif isinstance(display_data, dict) and "product" in display_data:
                        gpu = {
                            "name": display_data["product"],
                            "vendor": display_data.get("vendor", "Unknown"),
                            "description": display_data.get("description", "")
                        }
                        gpus.append(gpu)
                except json.JSONDecodeError:
                    # If JSON parsing fails, try text output
                    cmd = "lshw -C display"
                    output = self._run_command(cmd)
                    
                    # Parse text output
                    current_gpu = {}
                    for line in output.split('\n'):
                        line = line.strip()
                        
                        if line.startswith('*-display'):
                            if current_gpu:
                                gpus.append(current_gpu)
                                current_gpu = {}
                            continue
                        
                        if ':' in line:
                            key, value = [part.strip() for part in line.split(':', 1)]
                            
                            if key == 'product':
                                current_gpu['name'] = value
                            elif key == 'vendor':
                                current_gpu['vendor'] = value
                            elif key == 'description':
                                current_gpu['description'] = value
                                
                    # Add the last GPU
                    if current_gpu:
                        gpus.append(current_gpu)
            except Exception:
                pass
        
        return gpus
    
    def _detect_macos_gpus(self) -> List[Dict[str, str]]:
        """Detect GPUs on macOS using system_profiler."""
        gpus = []
        
        try:
            cmd = "system_profiler SPDisplaysDataType"
            output = self._run_command(cmd)
            
            # Parse the output
            current_gpu = {}
            in_graphics_card = False
            
            for line in output.split('\n'):
                line = line.strip()
                
                if "Graphics/Displays:" in line:
                    in_graphics_card = True
                    continue
                    
                if in_graphics_card and ':' in line:
                    key, value = [part.strip() for part in line.split(':', 1)]
                    
                    if not value and key:  # This could be a new GPU section
                        if current_gpu:
                            gpus.append(current_gpu)
                            current_gpu = {}
                        current_gpu['name'] = key
                    elif key == "Chipset Model":
                        current_gpu['model'] = value
                    elif key == "Vendor":
                        current_gpu['vendor'] = value
                    elif key == "Device ID":
                        current_gpu['device_id'] = value
                    elif key == "Metal Support" or key == "Metal":
                        current_gpu['metal_support'] = value
                    elif key == "VRAM" or key == "Total VRAM":
                        current_gpu['vram'] = value
                
            # Add the last GPU
            if current_gpu:
                gpus.append(current_gpu)
                
        except Exception as e:
            logger.error(f"Error detecting macOS GPUs: {e}")
            
        return gpus
    
    def _get_pytorch_info(self) -> Dict[str, Any]:
        """Get detailed PyTorch information."""
        info = {
            "installed": self.torch_available,
            "version": self.torch_version,
            "cuda_built": self.cuda_version is not None,
            "cuda_available": self.cuda_available,
            "mps_available": self.mps_available
        }
        
        if self.torch_available:
            try:
                import torch
                
                # Get build info
                info["build_options"] = {}
                build_options = {
                    "WITH_CUDA": "cuda_built",
                    "WITH_ROCM": "rocm_built",
                    "WITH_MPS": "mps_built",
                    "DEBUG": "debug_build"
                }
                
                for option, key in build_options.items():
                    if hasattr(torch, "_C") and hasattr(torch._C, "_GLIBCXX_USE_CXX11_ABI"):
                        info["build_options"][key] = getattr(torch._C, f"_build_with_{option.lower()}", False)
                
                # Check for torch extensions
                extensions = []
                if importlib.util.find_spec("torchvision"):
                    extensions.append("torchvision")
                if importlib.util.find_spec("torchaudio"):
                    extensions.append("torchaudio")
                if importlib.util.find_spec("torchtext"):
                    extensions.append("torchtext")
                    
                info["extensions"] = extensions
                
            except Exception as e:
                logger.warning(f"Error getting detailed PyTorch info: {e}")
                
        return info
    
    def _get_cuda_info(self) -> Dict[str, Any]:
        """Get detailed CUDA information."""
        info = {
            "version": self.cuda_version,
            "devices": []
        }
        
        if self.cuda_available:
            try:
                import torch
                
                # Get device count and info
                device_count = torch.cuda.device_count()
                info["device_count"] = device_count
                
                for i in range(device_count):
                    device_info = {
                        "index": i,
                        "name": torch.cuda.get_device_name(i)
                    }
                    
                    # Get device properties
                    props = torch.cuda.get_device_properties(i)
                    device_info.update({
                        "total_memory": props.total_memory,
                        "compute_capability": f"{props.major}.{props.minor}",
                        "multi_processor_count": props.multi_processor_count,
                        "max_threads_per_block": props.max_threads_per_block
                    })
                    
                    info["devices"].append(device_info)
                
                # Add driver info if available 
                try:
                    info["driver_version"] = torch.version.cuda
                except:
                    pass
                    
            except Exception as e:
                logger.warning(f"Error getting detailed CUDA info: {e}")
                
        return info
    
    def _get_driver_info(self) -> Dict[str, str]:
        """Get GPU driver information using platform-specific commands."""
        info = {}
        
        if self.system == "Windows":
            try:
                # Check for NVIDIA drivers using nvidia-smi
                cmd = "nvidia-smi --query-gpu=driver_version --format=csv,noheader"
                output = self._run_command(cmd)
                driver_version = output.strip()
                
                if driver_version:
                    info["nvidia_driver"] = driver_version
            except:
                pass
                
        elif self.system == "Linux":
            try:
                # Check for NVIDIA drivers
                cmd = "nvidia-smi --query-gpu=driver_version --format=csv,noheader"
                output = self._run_command(cmd)
                driver_version = output.strip()
                
                if driver_version:
                    info["nvidia_driver"] = driver_version
            except:
                pass
            
            try:
                # Check Mesa version for open-source drivers
                cmd = "glxinfo | grep 'OpenGL version'"
                output = self._run_command(cmd)
                
                if "Mesa" in output:
                    # Extract Mesa version (format typically: "OpenGL version string: 3.1 Mesa 21.2.1")
                    parts = output.split("Mesa")[1].strip().split(" ")[0]
                    info["mesa_version"] = parts
            except:
                pass
                
        elif self.system == "Darwin":
            try:
                # Check Metal version
                cmd = "system_profiler SPDisplaysDataType | grep 'Metal:'"
                output = self._run_command(cmd)
                
                if output.strip():
                    metal_info = output.split(":", 1)[1].strip()
                    info["metal"] = metal_info
            except:
                pass
                
        return info
    
    def _get_cuda_devices(self) -> List[Dict[str, Any]]:
        """Get detailed information about available CUDA devices."""
        devices = []
        
        if not self.cuda_available:
            return devices
            
        try:
            import torch
            
            device_count = torch.cuda.device_count()
            for i in range(device_count):
                device = {
                    "index": i,
                    "name": torch.cuda.get_device_name(i)
                }
                
                # Current memory usage
                device["memory_allocated"] = torch.cuda.memory_allocated(i)
                device["memory_reserved"] = torch.cuda.memory_reserved(i)
                
                # Get device properties 
                props = torch.cuda.get_device_properties(i)
                device.update({
                    "total_memory": props.total_memory,
                    "compute_capability": f"{props.major}.{props.minor}",
                    "multi_processor_count": props.multi_processor_count
                })
                
                # Get current device state
                device["current_device"] = (i == torch.cuda.current_device())
                
                devices.append(device)
                
        except Exception as e:
            logger.warning(f"Error getting CUDA device information: {e}")
            
        return devices
    
    def _get_mps_info(self) -> Dict[str, Any]:
        """Get detailed information about Apple MPS (Metal Performance Shaders)."""
        info = {
            "available": self.mps_available
        }
        
        if self.mps_available:
            try:
                import torch
                
                # Check if current PyTorch version has MPS support
                info["supported_by_torch"] = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                
                # Check if MPS device is built and available
                info["built"] = hasattr(torch, "backends") and hasattr(torch.backends, "mps") and hasattr(torch.backends.mps, "is_built") and torch.backends.mps.is_built()
                
                # Add Metal info from system_profiler if on macOS
                if self.system == "Darwin":
                    try:
                        cmd = "system_profiler SPDisplaysDataType | grep -A 15 'Metal:'"
                        output = self._run_command(cmd)
                        
                        # Extract relevant Metal information
                        metal_info = {}
                        for line in output.strip().split('\n'):
                            if ':' in line:
                                key, value = [part.strip() for part in line.split(':', 1)]
                                if key and value:
                                    metal_info[key] = value
                                    
                        info["metal_details"] = metal_info
                    except:
                        pass
                        
            except Exception as e:
                logger.warning(f"Error getting MPS information: {e}")
                
        return info
    
    def _get_relevant_env_vars(self) -> Dict[str, str]:
        """Get environment variables relevant to GPU usage."""
        relevant_vars = [
            "CUDA_VISIBLE_DEVICES", 
            "CUDA_DEVICE_ORDER",
            "NVIDIA_VISIBLE_DEVICES",
            "PYTORCH_CUDA_ALLOC_CONF",
            "TORCH_HOME",
            "TRANSFORMERS_CACHE",
            "HF_HOME"
        ]
        
        env_vars = {}
        for var in relevant_vars:
            value = os.environ.get(var)
            if value is not None:
                env_vars[var] = value
                
        return env_vars
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on diagnostic results."""
        recommendations = []
        
        # Check for common issues and generate recommendations
        if self.torch_available and not self.cuda_available and not self.mps_available:
            # PyTorch is installed but no GPU acceleration is available
            recommendations.append("PyTorch is installed but GPU acceleration is not available. Check GPU drivers and PyTorch installation.")
            
            # More specific recommendations based on platform
            if self.system == "Windows":
                recommendations.append("Ensure NVIDIA/AMD GPU drivers are up to date from the manufacturer's website.")
                recommendations.append("Consider reinstalling PyTorch with CUDA support: 'pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118'")
            elif self.system == "Linux":
                if self.in_container:
                    recommendations.append("Ensure container has access to host GPU (--gpus all flag for Docker).")
                    recommendations.append("Check that NVIDIA Container Toolkit is installed on the host.")
                else:
                    recommendations.append("Install NVIDIA CUDA drivers for Linux and verify with 'nvidia-smi'.")
                    recommendations.append("Consider reinstalling PyTorch with CUDA support.")
            elif self.system == "Darwin":
                # For newer Apple Silicon (M1/M2)
                import platform
                machine = platform.machine()
                if machine == 'arm64':
                    recommendations.append("On Apple Silicon, ensure you have PyTorch 2.0+ for MPS support.")
                    recommendations.append("Set 'device = torch.device(\"mps\")' to use Metal Performance Shaders.")
                else:
                    recommendations.append("Apple systems with Intel processors don't support CUDA. Consider cloud alternatives for GPU acceleration.")
        
        # If in WSL, add WSL-specific recommendations
        if self.in_wsl:
            recommendations.append("Running in WSL. Ensure GPU drivers support WSL2 GPU acceleration.")
            recommendations.append("For NVIDIA GPUs, install CUDA for WSL: https://docs.nvidia.com/cuda/wsl-user-guide/index.html")
        
        # If in container, add container-specific recommendations
        if self.in_container:
            recommendations.append("Running in a container. Ensure GPU devices are properly passed to the container.")
            recommendations.append("Set 'NVIDIA_VISIBLE_DEVICES=all' in container environment.")
            recommendations.append("For Docker, use '--gpus all' flag when starting the container.")
        
        return recommendations
    
    def _log_diagnostic_summary(self, results: Dict[str, Any]) -> None:
        """Log a summary of diagnostic results."""
        logger.info("=== GPU Diagnostics Summary ===")
        
        # Log system info
        sys_info = results["system_info"]
        logger.info(f"Platform: {sys_info['platform']} ({sys_info['release']})")
        logger.info(f"Container: {sys_info['in_container']}, WSL: {sys_info['in_wsl']}")
        
        # Log PyTorch info
        pytorch = results["pytorch_info"]
        logger.info(f"PyTorch: Installed={pytorch['installed']}, Version={pytorch['version']}")
        logger.info(f"GPU Acceleration: CUDA={pytorch['cuda_available']}, MPS={pytorch['mps_available']}")
        
        # Log detected GPUs
        gpus = results["gpu_hardware"]
        if gpus:
            logger.info(f"Detected {len(gpus)} GPU(s):")
            for i, gpu in enumerate(gpus):
                name = gpu.get('name', 'Unknown GPU')
                logger.info(f"  GPU {i+1}: {name}")
        else:
            logger.info("No GPUs detected by system tools.")
            
        # Log CUDA devices if available
        cuda_devices = results["cuda_devices"]
        if cuda_devices:
            logger.info(f"CUDA Reports {len(cuda_devices)} device(s):")
            for device in cuda_devices:
                name = device.get('name', 'Unknown')
                memory_mb = device.get('total_memory', 0) / (1024 * 1024)
                logger.info(f"  {device.get('index', 0)}: {name} - {memory_mb:.0f} MB")
        
        # Log recommendations
        recommendations = results["recommendations"]
        if recommendations:
            logger.info("Recommendations:")
            for rec in recommendations:
                logger.info(f"  - {rec}")
        
        logger.info("================================")
    
    def _run_command(self, command: str) -> str:
        """
        Run a command and return its output.
        """
        try:
            result = subprocess.run(
                command, 
                shell=True, 
                check=False,
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE,
                timeout=5  # 5 second timeout to prevent hanging
            )
            
            return result.stdout.decode('utf-8', errors='replace')
        except subprocess.TimeoutExpired:
            logger.warning(f"Command timed out: {command}")
            return ""
        except Exception as e:
            logger.warning(f"Error running command '{command}': {e}")
            return ""


def get_gpu_info() -> Dict[str, Any]:
    """
    Get comprehensive GPU information.
    This is the main function to call from other modules.
    
    Returns:
        Dict containing GPU information
    """
    diagnostics = GPUDiagnostics()
    return diagnostics.run_diagnostics()


def print_gpu_summary():
    """
    Print a summary of GPU information to console.
    Useful for debugging GPU issues.
    """
    gpu_info = get_gpu_info()
    
    print("\n===== GPU INFORMATION SUMMARY =====")
    
    # System info
    system = gpu_info["system_info"]["platform"]
    print(f"System: {system} ({gpu_info['system_info']['release']})")
    print(f"Running in container: {gpu_info['system_info']['in_container']}")
    print(f"Running in WSL: {gpu_info['system_info']['in_wsl']}")
    
    # PyTorch info
    pytorch = gpu_info["pytorch_info"]
    if pytorch["installed"]:
        print(f"PyTorch: v{pytorch['version']}")
        print(f"CUDA support: {'Yes' if pytorch['cuda_available'] else 'No'}")
        print(f"MPS support: {'Yes' if pytorch['mps_available'] else 'No'}")
    else:
        print("PyTorch: Not installed")
    
    # GPU Hardware
    gpus = gpu_info["gpu_hardware"]
    if gpus:
        print(f"\nDetected {len(gpus)} GPU(s):")
        for i, gpu in enumerate(gpus):
            name = gpu.get('name', 'Unknown GPU')
            print(f"  GPU {i+1}: {name}")
    else:
        print("\nNo GPUs detected by system tools")
    
    # CUDA Devices
    cuda_devices = gpu_info["cuda_devices"]
    if cuda_devices:
        print(f"\nCUDA Reports {len(cuda_devices)} device(s):")
        for device in cuda_devices:
            name = device.get('name', 'Unknown')
            memory_mb = device.get('total_memory', 0) / (1024 * 1024)
            print(f"  {device.get('index', 0)}: {name} - {memory_mb:.0f} MB")
    
    # Recommendations
    recommendations = gpu_info["recommendations"]
    if recommendations:
        print("\nRecommendations:")
        for rec in recommendations:
            print(f"  - {rec}")
    
    print("===================================\n")


if __name__ == "__main__":
    """Run diagnostic when script is run directly."""
    print_gpu_summary()