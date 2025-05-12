#!/usr/bin/env bash

# AI Compliance Framework - Docker Setup

echo "=== AI Compliance Framework - Docker Setup ==="

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
  echo "Error: Docker is not running or you don't have sufficient permissions"
  exit 1
fi

# Clean up existing container
echo "Stopping any existing containers..."
docker-compose down
docker rm -f ai-compliance-app 2>/dev/null || true

# Clean up Docker build cache if needed
echo "Cleaning up Docker cache..."
docker builder prune -f

# Make sure the test_cases directory exists
mkdir -p test_cases

# Build and start with the Python 3.12 Dockerfile
echo "Building and starting the container with Python 3.12..."
docker-compose up -d

# Wait a moment for container to initialize
echo "Waiting for container to initialize..."
sleep 5

# Check if the container is running
if ! docker ps | grep -q ai-compliance-app; then
  echo "Error: Container failed to start properly"
  echo "Checking logs:"
  docker-compose logs
  exit 1
fi

# Check if Milvus is accessible from the app container
echo "Testing Milvus connection from container..."
docker exec ai-compliance-app bash -lc 'python - <<"PYCODE"
try:
    from pymilvus import connections
    import os
    host = os.getenv("MILVUS_HOST", "localhost")
    port = os.getenv("MILVUS_PORT", "19530")
    connections.connect("default", host=host, port=port)
    print("Milvus connection successful!")
except Exception as e:
    echo "Error connecting to Milvus: ${e}"
PYCODE'

echo ""
echo "=== Container Status ==="
docker ps | grep ai-compliance-app

echo ""
echo "API should be available at: http://localhost:8000"
echo "API documentation: http://localhost:8000/docs"
echo ""
echo "To check logs, run: docker-compose logs -f"
echo "To stop the container, run: docker-compose down"
