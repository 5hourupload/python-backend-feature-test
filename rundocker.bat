# Build the Docker image
docker build -f Dockerfile.py312 -t ai-compliance-cuda .

# Run with GPU support
docker run --gpus all -p 8000:8000 ai-compliance-cuda

# Or use docker-compose
docker-compose up --build