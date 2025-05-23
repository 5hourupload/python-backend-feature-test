# framework/utils/container_utils.py
import os
import logging
import socket
import platform
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)


def is_in_container() -> bool:
    """
    Check if the application is running inside a container.
    Returns True if running in Docker, Kubernetes, or other container environments.
    """
    # Check for Docker environment file
    if os.path.exists('/.dockerenv'):
        return True

    # Check for container environment variable
    if os.environ.get('DOCKER_CONTAINER', '') == '1' or os.environ.get('CONTAINER', '') == '1':
        return True

    # Check cgroup (Linux-specific)
    try:
        with open('/proc/1/cgroup', 'r') as f:
            return any(x in f.read() for x in ['docker', 'kubepods', 'containerd'])
    except (FileNotFoundError, PermissionError):
        pass

    # Check for container-specific environment variables
    container_envs = ['KUBERNETES_SERVICE_HOST', 'DOCKER_HOST']
    if any(os.environ.get(env) for env in container_envs):
        return True

    return False


def get_platform_info() -> Dict[str, str]:
    """
    Get detailed information about the current platform.
    """
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "in_container": str(is_in_container()),
        "is_windows": str(platform.system().lower() == "windows"),
        "is_linux": str(platform.system().lower() == "linux"),
        "is_macos": str(platform.system().lower() == "darwin")
    }
    
    # Add WSL detection (relevant for Windows + Linux combinations)
    info["in_wsl"] = str(is_windows_subsystem_for_linux())
    
    return info


def is_windows_subsystem_for_linux() -> bool:
    """
    Check if running in Windows Subsystem for Linux (WSL).
    """
    if platform.system() != "Linux":
        return False
    
    # Check for WSL-specific files or environment
    try:
        with open('/proc/version', 'r') as f:
            return 'microsoft' in f.read().lower()
    except:
        pass
    
    # Check for WSL environment variables
    wsl_envs = ['WSL_DISTRO_NAME', 'WSL_INTEROP']
    if any(os.environ.get(env) for env in wsl_envs):
        return True
    
    return False


# Update in framework/utils/container_utils.py
def get_service_host(service_name: str, default_host: str = "localhost") -> str:
    """
    Get the host for a service, with container awareness.
    In Docker Compose, service names can be used as hostnames.

    Args:
        service_name: The name of the service (e.g., "milvus")
        default_host: The default host to use if not in container or lookup fails

    Returns:
        The host to use for connecting to the service
    """
    if is_in_container():
        # First try environment variable (highest priority)
        env_var = f"{service_name.upper()}_HOST"
        if os.environ.get(env_var):
            host = os.environ.get(env_var)
            logger.info(f"Using {service_name} host from environment: {host}")
            return host

        try:
            # Try to resolve the service name using socket
            import socket
            socket.gethostbyname(service_name)
            logger.info(f"Resolved service '{service_name}' inside container network")
            return service_name
        except socket.gaierror:
            # Try common Docker DNS patterns
            docker_hosts = [
                service_name,  # Standard service name
                f"{service_name}_1",  # Docker Compose legacy format
                f"{service_name}-service",  # Kubernetes-style service name
                "host.docker.internal"  # Special hostname for host machine
            ]

            for host in docker_hosts:
                try:
                    socket.gethostbyname(host)
                    logger.info(f"Resolved Docker service '{host}' for {service_name}")
                    return host
                except socket.gaierror:
                    continue

            logger.warning(f"Could not resolve service '{service_name}' inside container")

            # For Milvus specifically, try host.docker.internal as a fallback
            if service_name.lower() == "milvus":
                logger.info(f"Using host.docker.internal as fallback for Milvus in container")
                return "host.docker.internal"

    # Fall back to environment variable or default
    return os.environ.get(f"{service_name.upper()}_HOST", default_host)


def get_cache_dir() -> str:
    """
    Get the appropriate cache directory based on the environment and platform.
    """
    if is_in_container():
        # Use a container-friendly path
        base_dir = "/tmp/models"
    else:
        # Use a platform-specific user-friendly path
        if platform.system() == "Windows":
            # Windows standard location
            base_dir = os.path.join(os.getenv("LOCALAPPDATA", os.path.expanduser("~")), "ai-compliance")
        elif platform.system() == "Darwin":
            # macOS standard location
            base_dir = os.path.join(os.path.expanduser("~"), "Library", "Caches", "ai-compliance")
        else:
            # Linux standard location
            base_dir = os.path.join(os.path.expanduser("~"), ".cache", "ai-compliance")

    # Create the directory if it doesn't exist
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def get_models_dir() -> str:
    """
    Get the appropriate directory for storing models.
    """
    base_dir = get_cache_dir()
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    return models_dir


def get_temp_dir() -> str:
    """
    Get an appropriate temporary directory.
    """
    if is_in_container():
        temp_dir = "/tmp/ai-compliance"
    else:
        if platform.system() == "Windows":
            # Use temp folder on Windows
            temp_dir = os.path.join(os.getenv("TEMP", os.path.expanduser("~")), "ai-compliance")
        else:
            temp_dir = os.path.join(get_cache_dir(), "temp")

    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir


def get_data_dir() -> str:
    """
    Get the appropriate directory for storing persistent data.
    """
    if is_in_container():
        # In containers, use a volume-mounted path if possible
        data_dir = os.environ.get("DATA_DIR", "/data/ai-compliance")
    else:
        if platform.system() == "Windows":
            # Windows standard location for data
            data_dir = os.path.join(os.getenv("APPDATA", os.path.expanduser("~")), "ai-compliance")
        elif platform.system() == "Darwin":
            # macOS standard location for application data
            data_dir = os.path.join(os.path.expanduser("~"), "Library", "Application Support", "ai-compliance")
        else:
            # Linux standard location
            data_dir = os.path.join(os.path.expanduser("~"), ".local", "share", "ai-compliance")

    os.makedirs(data_dir, exist_ok=True)
    return data_dir


def get_log_dir() -> str:
    """
    Get the appropriate directory for storing logs.
    """
    if is_in_container():
        # In containers, logs typically go to stdout/stderr, but we'll create a directory as fallback
        log_dir = "/var/log/ai-compliance"
    else:
        if platform.system() == "Windows":
            # Windows standard location for logs
            log_dir = os.path.join(os.getenv("LOCALAPPDATA", os.path.expanduser("~")), "ai-compliance", "logs")
        elif platform.system() == "Darwin":
            # macOS standard location for logs
            log_dir = os.path.join(os.path.expanduser("~"), "Library", "Logs", "ai-compliance")
        else:
            # Linux standard location
            log_dir = os.path.join(os.path.expanduser("~"), ".local", "state", "ai-compliance", "logs")

    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def resolve_path(path: str) -> str:
    """
    Resolve a path to its absolute value considering platform specifics.
    
    Args:
        path: The path to resolve
        
    Returns:
        The resolved absolute path
    """
    # Convert to Path object to handle platform differences
    p = Path(path)
    
    # If it's already absolute, return it
    if p.is_absolute():
        return str(p)
    
    # Handle home directory expansion
    if str(p).startswith("~"):
        return str(p.expanduser())
    
    # Otherwise, make it absolute based on the current working directory
    return str(p.absolute())


def set_environment_variables() -> None:
    """
    Set appropriate environment variables based on the running environment and platform.
    """
    cache_dir = get_cache_dir()
    models_dir = get_models_dir()
    temp_dir = get_temp_dir()
    
    # Log platform information
    platform_info = get_platform_info()
    logger.info(f"Platform detected: {platform_info['system']} ({platform_info['release']})")
    logger.info(f"Running in container: {platform_info['in_container']}")
    logger.info(f"WSL environment: {platform_info['in_wsl']}")
    
    # Set up model cache paths (with platform-specific separators managed by os.path.join)
    # For containerized environments, explicitly use /app/cache/ for persistence via Docker volumes.
    if is_in_container():
        os.environ["TORCH_HOME"] = "/app/cache/torch" # Consistent with other cache paths
        os.environ["TRANSFORMERS_CACHE"] = "/app/cache/huggingface"
        os.environ["HF_HOME"] = "/app/cache/huggingface" # HF_HOME often overlaps with TRANSFORMERS_CACHE
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = "/app/cache/sentence_transformers"
        # Ensure these directories are created in Dockerfile
    else:
        os.environ["TORCH_HOME"] = os.path.join(models_dir, "torch")
        os.environ["TRANSFORMERS_CACHE"] = os.path.join(models_dir, "transformers")
        os.environ["HF_HOME"] = os.path.join(models_dir, "huggingface")
        os.environ["SENTENCE_TRANSFORMERS_HOME"] = os.path.join(models_dir, "sentence_transformers")


    # Set temporary directory
    os.environ["TMPDIR"] = temp_dir
    
    # Set numeric device ordering consistently across platforms
    # This helps when the same code needs to run on both Windows and Linux
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    # Configure PyTorch to be container-friendly
    if is_in_container():
        # Containerized environment settings
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512,expandable_segments:True"
        
        # Ensure NVIDIA environment variables are set correctly in containers
        if "NVIDIA_VISIBLE_DEVICES" not in os.environ:
            os.environ["NVIDIA_VISIBLE_DEVICES"] = "all"
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            os.environ["CUDA_VISIBLE_DEVICES"] = "all"
    else:
        # Non-containerized environment
        if platform.system() == "Windows":
            # Windows-specific optimizations
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"
            # On Windows, avoid excessive multithreading which can cause issues
            if "OMP_NUM_THREADS" not in os.environ:
                os.environ["OMP_NUM_THREADS"] = "4"  # Limit OpenMP threads
        else:
            # Linux/macOS optimizations
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"


def normalize_root_path(file_path: str) -> str:
    """
    Normalize a file path for the current platform.
    
    Args:
        file_path: The file path to normalize
        
    Returns:
        Normalized path suitable for the current platform
    """
    # Convert to Path object and resolve
    p = Path(file_path).resolve()
    
    # If we're in WSL but the path starts with Windows-style drive letter,
    # convert it to the appropriate WSL path
    if is_windows_subsystem_for_linux() and len(file_path) > 1 and file_path[1] == ':':
        drive_letter = file_path[0].lower()
        # Replace backslashes with forward slashes before using in f-string
        converted_path = file_path[2:].replace('\\', '/')
        wsl_path = f"/mnt/{drive_letter}{converted_path}"
        return wsl_path
    
    # For regular cases, just return the resolved path as string
    return str(p)


def get_gpu_command_for_platform() -> Tuple[str, str]:
    """
    Get the appropriate command to query GPU information for the current platform.
    
    Returns:
        A tuple of (command, command_description)
    """
    if platform.system() == "Windows":
        return "wmic path win32_VideoController get name", "Windows GPU query"
    elif platform.system() == "Linux":
        # Check for nvidia-smi first
        try:
            result = os.system("which nvidia-smi > /dev/null 2>&1")
            if result == 0:
                return "nvidia-smi", "NVIDIA System Management Interface"
        except:
            pass
        
        # Fallbacks for Linux
        try:
            result = os.system("which lspci > /dev/null 2>&1")
            if result == 0:
                return "lspci | grep -i 'vga\\|3d\\|2d'", "Linux PCI GPU query"
        except:
            pass
        
        try:
            result = os.system("which lshw > /dev/null 2>&1")
            if result == 0:
                return "lshw -C display", "Linux hardware GPU query"
        except:
            pass
            
        return "cat /proc/cpuinfo", "CPU info (GPU query not available)"
    elif platform.system() == "Darwin":
        return "system_profiler SPDisplaysDataType", "macOS Display Profile"
    else:
        return "echo 'Unknown platform'", "Unknown platform"