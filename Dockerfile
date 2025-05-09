# Use NVIDIA PyTorch container as base image for GPU support
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TRANSFORMERS_CACHE=/app/cache/transformers \
    TORCH_HOME=/app/cache/torch \
    HF_HOME=/app/cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/cache/sentence_transformers \
    NVIDIA_VISIBLE_DEVICES=all \
    CUDA_VISIBLE_DEVICES=all \
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True \
    OMP_NUM_THREADS=4

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libpq-dev \
    python3-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create necessary directories
RUN mkdir -p /app/cache/transformers \
    /app/cache/torch \
    /app/cache/huggingface \
    /app/cache/sentence_transformers \
    /app/data \
    /app/logs \
    /tmp/ai-compliance

# Copy requirements first to leverage Docker cache
COPY requirements.txt requirements-docker.txt ./

# Install Python dependencies (using compiled wheels when available)
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements-docker.txt

# Copy project files
COPY . .

# Add startup script
RUN echo '#!/bin/bash\n\
echo "Checking GPU availability..."\n\
python -c "import torch; print(f\"CUDA Available: {torch.cuda.is_available()}\"); \
print(f\"GPU Count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}\"); \
if torch.cuda.is_available(): print(f\"GPU Name: {torch.cuda.get_device_name(0)}\")" || echo "PyTorch GPU check failed"\n\
\n\
echo "Starting API server..."\n\
exec uvicorn api_server:app --host 0.0.0.0 --port 8000\
' > /app/entrypoint.sh && chmod +x /app/entrypoint.sh

# Expose port for API server
EXPOSE 8000

# Set entry point
ENTRYPOINT ["/app/entrypoint.sh"]