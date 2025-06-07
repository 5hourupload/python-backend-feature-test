# framework/utils/gpu_diagnostics.py - Fixed PyTorch compatibility

import logging
import platform
import subprocess
import sys
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


def get_cuda_device_properties(device_id: int) -> Dict[str, Any]:
    """
    Get CUDA device properties with compatibility for different PyTorch versions.

    Args:
        device_id: CUDA device index

    Returns:
        Dictionary with device properties
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return {}

        if device_id >= torch.cuda.device_count():
            return {}

        props = torch.cuda.get_device_properties(device_id)

        # Build properties dict with safe attribute access
        device_props = {
            "name": props.name,
            "major": props.major,
            "minor": props.minor,
            "total_memory": props.total_memory,
            "multi_processor_count": props.multi_processor_count,
        }

        # Handle attributes that may not exist in all PyTorch versions
        optional_attrs = [
            "max_threads_per_block",
            "max_block_x",
            "max_block_y",
            "max_block_z",
            "max_grid_x",
            "max_grid_y",
            "max_grid_z",
            "warp_size",
            "l2_cache_size",
            "max_threads_per_multi_processor",
            "memory_clock_rate",
            "memory_bus_width",
            "texture_alignment",
            "device_overlap",
            "concurrent_kernels",
            "ecc_enabled",
            "pciBusID",
            "pciDeviceID",
            "pciDomainID",
            "tccDriver",
            "asyncEngineCount",
            "unifiedAddressing",
            "memoryClockRate",
            "memoryBusWidth",
            "l2CacheSize",
            "maxThreadsPerMultiProcessor"
        ]

        for attr in optional_attrs:
            try:
                if hasattr(props, attr):
                    device_props[attr] = getattr(props, attr)
            except Exception:
                # Silently skip attributes that cause issues
                continue

        return device_props

    except Exception as e:
        logger.debug(f"Error getting CUDA device {device_id} properties: {e}")
        return {}


def get_gpu_info() -> Dict[str, Any]:
    """
    Enhanced GPU detection and diagnostics with improved error handling.

    Returns:
        Dictionary containing comprehensive GPU information
    """
    gpu_info = {
        "platform": platform.system(),
        "gpu_hardware": [],
        "cuda_available": False,
        "cuda_devices": [],
        "mps_available": False,
        "recommendations": [],
        "pytorch_info": {},
        "driver_info": {}
    }

    # Get platform information
    system = platform.system()
    gpu_info["platform"] = system

    # Detect GPU hardware
    try:
        if system == "Windows":
            gpu_info["gpu_hardware"] = _get_windows_gpus()
        elif system == "Linux":
            gpu_info["gpu_hardware"] = _get_linux_gpus()
        elif system == "Darwin":
            gpu_info["gpu_hardware"] = _get_macos_gpus()
    except Exception as e:
        logger.warning(f"Error detecting GPU hardware: {e}")

    # Check PyTorch CUDA availability
    try:
        import torch
        gpu_info["pytorch_info"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": getattr(torch.version, 'cuda', None),
            "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
        }

        if torch.cuda.is_available():
            gpu_info["cuda_available"] = True

            # Get CUDA device information with improved error handling
            cuda_devices = []
            for i in range(torch.cuda.device_count()):
                try:
                    device_props = get_cuda_device_properties(i)
                    if device_props:
                        cuda_devices.append({
                            "id": i,
                            "name": device_props.get("name", "Unknown"),
                            "memory_mb": device_props.get("total_memory", 0) // 1024 // 1024,
                            "compute_capability": f"{device_props.get('major', 0)}.{device_props.get('minor', 0)}",
                            "multiprocessor_count": device_props.get("multi_processor_count", 0),
                            "properties": device_props
                        })
                except Exception as e:
                    logger.debug(f"Error getting properties for CUDA device {i}: {e}")
                    # Add minimal device info
                    try:
                        cuda_devices.append({
                            "id": i,
                            "name": torch.cuda.get_device_name(i),
                            "memory_mb": torch.cuda.get_device_properties(i).total_memory // 1024 // 1024,
                            "compute_capability": "unknown",
                            "multiprocessor_count": 0,
                            "properties": {}
                        })
                    except Exception:
                        cuda_devices.append({
                            "id": i,
                            "name": f"CUDA Device {i}",
                            "memory_mb": 0,
                            "compute_capability": "unknown",
                            "multiprocessor_count": 0,
                            "properties": {}
                        })

            gpu_info["cuda_devices"] = cuda_devices

    except ImportError:
        logger.warning("PyTorch not available for CUDA detection")
        gpu_info["pytorch_info"] = {"available": False, "error": "PyTorch not installed"}
    except Exception as e:
        logger.warning(f"Error checking PyTorch CUDA: {e}")
        gpu_info["pytorch_info"] = {"available": False, "error": str(e)}

    # Check MPS (Apple Silicon) availability
    try:
        import torch
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            gpu_info["mps_available"] = True
    except Exception:
        pass

    # Generate recommendations
    gpu_info["recommendations"] = _generate_gpu_recommendations(gpu_info)

    return gpu_info


def _get_windows_gpus() -> List[Dict[str, Any]]:
    """Detect GPUs on Windows using WMI."""
    gpus = []
    try:
        import wmi
        c = wmi.WMI()
        for gpu in c.Win32_VideoController():
            if gpu.Name and "Microsoft" not in gpu.Name:
                gpus.append({
                    "name": gpu.Name,
                    "driver_version": gpu.DriverVersion,
                    "memory": gpu.AdapterRAM,
                    "status": gpu.Status
                })
    except ImportError:
        logger.debug("WMI not available, trying alternative Windows GPU detection")
        try:
            # Alternative method using DirectX
            result = subprocess.run(['dxdiag', '/t', 'dxdiag_output.txt'],
                                    capture_output=True, text=True, timeout=10)
            # Parse dxdiag output (simplified)
            if result.returncode == 0:
                gpus.append({"name": "GPU detected via dxdiag", "method": "dxdiag"})
        except Exception as e:
            logger.debug(f"Alternative Windows GPU detection failed: {e}")
    except Exception as e:
        logger.debug(f"Windows GPU detection failed: {e}")

    return gpus


def _get_linux_gpus() -> List[Dict[str, Any]]:
    """Detect GPUs on Linux using multiple methods."""
    gpus = []

    # Method 1: nvidia-smi
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
                                 '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            for line in result.stdout.strip().split('\n'):
                if line.strip():
                    parts = line.split(', ')
                    if len(parts) >= 3:
                        gpus.append({
                            "name": parts[0].strip(),
                            "memory_mb": int(parts[1].strip()) if parts[1].strip().isdigit() else 0,
                            "driver_version": parts[2].strip(),
                            "method": "nvidia-smi"
                        })
    except Exception as e:
        logger.debug(f"nvidia-smi detection failed: {e}")

    # Method 2: lspci
    try:
        result = subprocess.run(['lspci', '-nn'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            for line in result.stdout.split('\n'):
                if 'VGA compatible controller' in line or 'Display controller' in line:
                    gpu_name = line.split(': ')[-1] if ': ' in line else line
                    gpus.append({"name": gpu_name, "method": "lspci"})
    except Exception as e:
        logger.debug(f"lspci detection failed: {e}")

    return gpus


def _get_macos_gpus() -> List[Dict[str, Any]]:
    """Detect GPUs on macOS using system_profiler."""
    gpus = []
    try:
        result = subprocess.run(['system_profiler', 'SPDisplaysDataType'],
                                capture_output=True, text=True, timeout=15)
        if result.returncode == 0:
            # Parse system_profiler output (simplified)
            lines = result.stdout.split('\n')
            current_gpu = {}
            for line in lines:
                line = line.strip()
                if 'Chipset Model:' in line:
                    current_gpu['name'] = line.split(':')[-1].strip()
                elif 'VRAM (Total):' in line:
                    current_gpu['memory'] = line.split(':')[-1].strip()
                elif line == '' and current_gpu:
                    gpus.append({**current_gpu, "method": "system_profiler"})
                    current_gpu = {}

            if current_gpu:
                gpus.append({**current_gpu, "method": "system_profiler"})

    except Exception as e:
        logger.debug(f"macOS GPU detection failed: {e}")

    return gpus


def _generate_gpu_recommendations(gpu_info: Dict[str, Any]) -> List[str]:
    """Generate recommendations based on GPU configuration."""
    recommendations = []

    if not gpu_info.get("cuda_available") and not gpu_info.get("mps_available"):
        recommendations.append(
            "No GPU acceleration detected. Install CUDA drivers for NVIDIA GPUs or use Apple Silicon for MPS")

    cuda_devices = gpu_info.get("cuda_devices", [])
    if cuda_devices:
        for device in cuda_devices:
            memory_gb = device.get("memory_mb", 0) / 1024
            if memory_gb < 4:
                recommendations.append(
                    f"GPU {device['name']} has {memory_gb:.1f}GB memory - consider using smaller models")
            elif memory_gb >= 8:
                recommendations.append(f"GPU {device['name']} has {memory_gb:.1f}GB memory - suitable for most models")

    pytorch_info = gpu_info.get("pytorch_info", {})
    if pytorch_info.get("cuda_available") and pytorch_info.get("device_count", 0) > 1:
        recommendations.append("Multiple GPUs detected - consider enabling multi-GPU support")

    return recommendations


def print_gpu_summary(gpu_info: Dict[str, Any] = None) -> None:
    """Print a formatted summary of GPU information."""
    if gpu_info is None:
        gpu_info = get_gpu_info()

    logger.info("=== GPU Diagnostics Summary ===")
    logger.info(f"Platform: {gpu_info['platform']}")

    # Hardware detection
    hardware_gpus = gpu_info.get("gpu_hardware", [])
    if hardware_gpus:
        logger.info(f"Detected {len(hardware_gpus)} GPU(s):")
        for i, gpu in enumerate(hardware_gpus, 1):
            logger.info(f"  GPU {i}: {gpu.get('name', 'Unknown')}")

    # CUDA information
    pytorch_info = gpu_info.get("pytorch_info", {})
    if pytorch_info:
        logger.info(
            f"PyTorch: Installed={pytorch_info.get('cuda_available', False)}, Version={pytorch_info.get('version', 'Unknown')}")
        logger.info(
            f"GPU Acceleration: CUDA={gpu_info.get('cuda_available', False)}, MPS={gpu_info.get('mps_available', False)}")

    cuda_devices = gpu_info.get("cuda_devices", [])
    if cuda_devices:
        logger.info(f"CUDA Reports {len(cuda_devices)} device(s):")
        for device in cuda_devices:
            memory_gb = device.get("memory_mb", 0) / 1024
            logger.info(f"  {device['id']}: {device.get('name', 'Unknown')} - {memory_gb:.0f} GB")

    # Recommendations
    recommendations = gpu_info.get("recommendations", [])
    if recommendations:
        logger.info("Recommendations:")
        for rec in recommendations:
            logger.info(f"  - {rec}")

    logger.info("================================")