#!/usr/bin/env bash

# AI Compliance Framework - Safe Docker Setup

echo "=== AI Compliance Framework - Safe Docker Setup ==="

# Function to check memory
check_memory() {
    local available_mem=$(free -m | awk 'NR==2{printf "%.0f", $7}')
    echo "Available memory: ${available_mem}MB"

    if [ "$available_mem" -lt 4096 ]; then
        echo "WARNING: Less than 4GB of available memory detected."
        echo "This may cause memory issues with the AI models."
        echo "Consider freeing up memory or increasing system RAM."
    fi
}

# Function to clean up Docker resources
cleanup_docker() {
    echo "Cleaning up Docker resources..."

    # Stop existing container
    docker-compose down --remove-orphans 2>/dev/null || true
    docker rm -f ai-compliance-app 2>/dev/null || true

    # Clean up unused Docker resources
    docker system prune -f
    docker volume prune -f

    # Clean up build cache
    docker builder prune -f
}

# Function to check Docker daemon
check_docker() {
    if ! docker info > /dev/null 2>&1; then
        echo "Error: Docker is not running or you don't have sufficient permissions"
        exit 1
    fi

    echo "Docker daemon is running"
}

# Function to check available disk space
check_disk_space() {
    local available_space=$(df -BG . | awk 'NR==2 {print $4}' | sed 's/G//')
    echo "Available disk space: ${available_space}GB"

    if [ "$available_space" -lt 10 ]; then
        echo "WARNING: Less than 10GB of available disk space."
        echo "Docker images and model downloads may fail."
        echo "Consider freeing up disk space."
    fi
}

# Main execution
main() {
    echo "Starting pre-flight checks..."

    # Check system resources
    check_memory
    check_disk_space
    check_docker

    # Clean up existing resources
    cleanup_docker

    # Create necessary directories
    mkdir -p test_cases logs

    # Set memory limits based on available system memory
    total_mem=$(free -m | awk 'NR==2{printf "%.0f", $2}')
    if [ "$total_mem" -lt 8192 ]; then
        echo "Setting conservative memory limits for systems with less than 8GB RAM"
        export DOCKER_MEMORY_LIMIT="4g"
    else
        echo "Setting standard memory limits for systems with 8GB+ RAM"
        export DOCKER_MEMORY_LIMIT="8g"
    fi

    # Create .env file with safe defaults if it doesn't exist
    if [ ! -f .env ]; then
        echo "Creating .env file with safe defaults..."
        cat > .env << EOF
# Memory settings
MALLOC_CHECK_=0
MALLOC_PERTURB_=0
PYTHONMALLOC=malloc
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
TOKENIZERS_PARALLELISM=false
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:True

# Milvus settings
MILVUS_HOST=host.docker.internal
MILVUS_PORT=19530

# Optional API keys (set these if you have them)
# ANTHROPIC_API_KEY=your_key_here
# GOOGLE_API_KEY=your_key_here
EOF
    fi

    echo "Building and starting container with safe settings..."

    # Build with no cache to ensure clean build
    docker-compose build --no-cache

    # Start the container
    docker-compose up -d

    # Wait for container to initialize
    echo "Waiting for container to initialize..."
    sleep 10

    # Check container status
    if ! docker ps | grep -q ai-compliance-app; then
        echo "Error: Container failed to start properly"
        echo "Checking logs:"
        docker-compose logs --tail=50
        exit 1
    fi

    # Test basic connectivity
    echo "Testing container connectivity..."
    max_attempts=30
    attempt=1

    while [ $attempt -le $max_attempts ]; do
        if docker exec ai-compliance-app python -c "import requests; requests.get('http://localhost:8000/api', timeout=5)" 2>/dev/null; then
            echo "✓ Container is responding to API requests"
            break
        else
            echo "Attempt $attempt/$max_attempts: Waiting for API to be ready..."
            sleep 2
            attempt=$((attempt + 1))
        fi
    done

    if [ $attempt -gt $max_attempts ]; then
        echo "Warning: API did not respond within expected time"
        echo "Check logs with: docker-compose logs -f"
    fi

    # Final status check
    echo ""
    echo "=== Container Status ==="
    docker ps | grep ai-compliance-app

    echo ""
    echo "=== Memory Usage ==="
    docker stats ai-compliance-app --no-stream --format "table {{.Container}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.MemPerc}}"

    echo ""
    echo "API should be available at: http://localhost:8000"
    echo "API documentation: http://localhost:8000/docs"
    echo ""
    echo "Useful commands:"
    echo "  View logs: docker-compose logs -f"
    echo "  Stop container: docker-compose down"
    echo "  Shell access: docker exec -it ai-compliance-app bash"
    echo "  Monitor resources: docker stats ai-compliance-app"
}

# Run main function
main "$@"