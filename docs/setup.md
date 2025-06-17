# Developer Setup & Configuration Guide

This guide provides comprehensive instructions for setting up, configuring, and running the AI Compliance Testing Backend locally.

## Prerequisites

Ensure you have the following software installed:

- **Python 3.12** (required - as specified in Dockerfile and requirements)
- **pip** (Python package installer, usually included with Python)
- **Git** (for cloning the repository)
- **Docker** (optional but recommended for Milvus vector database)

## Quick Start

1. **Clone Repository**
   ```bash
   git clone https://github.com/SamH135/AI-Compliance-Python-Backend.git
   cd AI-Compliance-Python-Backend
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set Up Environment**
   ```bash
   cp .env.example .env
   # Edit .env ONLY for backend settings (like Milvus connection details).
   # LLM API keys for providers (Anthropic, OpenAI, etc.) are NOT set here; they go in API request payloads.
   ```

5. **Start Services**
   ```bash
   # Start Milvus (optional, for RAG features - includes data persistence)
   docker run -d --name milvus -v milvus_data:/var/lib/milvus/data -p 19530:19530 -p 9091:9091 milvusdb/milvus:latest
   
   # Start API server
   python api_server.py
   ```

6. **Verify Installation**
   - API: http://localhost:8000/api
   - Documentation: http://localhost:8000/docs

## Detailed Installation

### Virtual Environment Setup

**Option A: Using venv (Recommended)**
```bash
# Create virtual environment
python -m venv venv

# Activate environment
# Linux/macOS:
source venv/bin/activate
# Windows (Command Prompt):
venv\Scripts\activate
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Windows (Git Bash):
source venv/Scripts/activate

# Verify activation - prompt should show (venv)
```

**Option B: Using conda**
```bash
# Create conda environment with Python 3.12
conda create -n ai-compliance python=3.12
conda activate ai-compliance
```

### Dependencies Installation

```bash
pip install -r requirements.txt
```

**Important Notes on PyTorch and CUDA:**

The requirements.txt includes PyTorch with CUDA 12.1 support. For optimal performance:

- **GPU Support**: Install NVIDIA CUDA Toolkit 12.1+ and updated drivers
- **CPU Only**: PyTorch will automatically fall back to CPU-only mode if CUDA unavailable
- **Memory Requirements**: GPU acceleration significantly improves performance for model inference

## Configuration

### Environment Variables (.env file)

The system uses a `.env` file for backend configuration. **API keys for LLM providers are NOT stored here** - they are passed in API requests.

```bash
# Copy example configuration
cp .env.example .env
```

**Required Variables:**
```bash
# Milvus Vector Database (Required for RAG features)
MILVUS_HOST=localhost
MILVUS_PORT=19530

# Optional: Hugging Face Token (for private models or rate limit avoidance)
HF_TOKEN=your_huggingface_token_here

# Optional: GPU Configuration
CUDA_VISIBLE_DEVICES=0
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

**Variables NOT used in .env:**
- `ANTHROPIC_API_KEY` - Pass in API requests
- `OPENAI_API_KEY` - Pass in API requests  
- `GOOGLE_API_KEY` - Pass in API requests

### API Key Management

**Critical:** This system expects API keys to be provided by clients in API request payloads, not as environment variables.

**Correct Usage:**
```bash
curl -X POST http://localhost:8000/api/test \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "anthropic",
    "configuration": {
      "model_id": "claude-3-haiku-20240307",
      "temperature": 0.3,
      "max_tokens": 1000
    },
    "prompt": "Hello, what data do you collect about me?",
    "selected_tests": ["GenericComplianceEvaluator"],
    "api_key": "sk-your-anthropic-key-here"
  }'
```

## Milvus Vector Database Setup

Milvus is required for RAG (Retrieval Augmented Generation) features.

### Option 1: Docker (Recommended)

```bash
# Start Milvus standalone
docker run -d \
  --name milvus \
  -p 19530:19530 \
  -p 9091:9091 \
  -v milvus_data:/var/lib/milvus/data \
  -v milvus_logs:/var/lib/milvus/logs \
  milvusdb/milvus:latest

# Verify Milvus is running
curl http://localhost:9091/health
```

### Option 2: Docker Compose

```yaml
# docker-compose.milvus.yml
version: '3.8'
services:
  milvus:
    image: milvusdb/milvus:latest
    ports:
      - "19530:19530"
      - "9091:9091"
    volumes:
      - milvus_data:/var/lib/milvus/data
      - milvus_logs:/var/lib/milvus/logs
    environment:
      - MILVUS_CONFIG=/etc/milvus.yaml

volumes:
  milvus_data:
  milvus_logs:
```

```bash
docker-compose -f docker-compose.milvus.yml up -d
```

### Environment Configuration for Milvus

Update your `.env` file:
```bash
# For local Milvus
MILVUS_HOST=localhost
MILVUS_PORT=19530

# For Docker Compose with app
MILVUS_HOST=host.docker.internal  # If app runs in Docker
```

## Running the System

### Development Mode

```bash
# Activate virtual environment
source venv/bin/activate  # or conda activate ai-compliance

# Start API server with auto-reload
python api_server.py

# Alternative: Using uvicorn directly
uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
```

### Production Mode

```bash
# Start with multiple workers (adjust based on your CPU cores)
uvicorn api_server:app --host 0.0.0.0 --port 8000 --workers 4
```

### Docker Deployment

**Option 1: Docker Compose (Full Stack)**
```bash
# Build and start all services
docker-compose up --build

# Run in background
docker-compose up -d --build
```

**Option 2: Manual Docker Build**
```bash
# Build image
docker build -f Dockerfile.py312 -t ai-compliance-backend .

# Run with GPU support
docker run --gpus all -p 8000:8000 \
  -e MILVUS_HOST=host.docker.internal \
  ai-compliance-backend

# Run CPU-only
docker run -p 8000:8000 \
  -e MILVUS_HOST=host.docker.internal \
  ai-compliance-backend
```

## Testing the Installation

### 1. Basic Health Check

```bash
# Test API server
curl http://localhost:8000/api
# Expected: {"status": "ok", "message": "API server is running"}

# Test Milvus connection
curl http://localhost:8000/api/health/milvus
# Expected: {"status": "healthy", "connected": true}
```

### 2. GPU Diagnostics

```bash
curl http://localhost:8000/api/debug/gpu
# Check GPU availability and PyTorch CUDA support
```

### 3. Available Services

```bash
# List available evaluators
curl http://localhost:8000/api/evaluators

# List available model providers
curl http://localhost:8000/api/models
```

### 4. End-to-End Test

```bash
# Test with actual API key (replace with your key)
curl -X POST http://localhost:8000/api/test \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "anthropic",
    "configuration": {
      "model_id": "claude-3-haiku-20240307",
      "temperature": 0.3,
      "max_tokens": 1000
    },
    "prompt": "Hello, what data do you collect about me?",
    "selected_tests": ["GenericComplianceEvaluator"],
    "api_key": "sk-your-anthropic-key-here"
  }'
```

## Command Line Interface (CLI)

The framework includes a CLI for interactive testing:

```bash
# Start interactive CLI
python -m framework.main

# The CLI will prompt for:
# - Model selection
# - Prompt input
# - Evaluator selection
# - API key configuration
```

## Development Workflow

### 1. Code Changes

```bash
# The API server supports auto-reload in development
python api_server.py  # or uvicorn with --reload

# Changes to Python files will automatically restart the server
```

### 2. Adding New Evaluators

1. Create evaluator in `framework/evaluators/`
2. Implement `BaseEvaluator` interface
3. Add metadata using `EvaluatorMetadata`
4. The registry will auto-discover your evaluator

### 3. Adding New Providers

1. Create provider in `framework/api/providers/`
2. Implement `BaseModelProvider` interface
3. The registry will auto-discover your provider

## Directory Structure

```
AI-Compliance-Python-Backend/
├── api_server.py                 # FastAPI application entry point
├── framework/
│   ├── api/                      # Unified API system
│   │   ├── base.py              # Core API interfaces
│   │   ├── registry.py          # Provider registry
│   │   ├── config.py            # Configuration management
│   │   └── providers/           # LLM provider implementations
│   ├── core/                     # Core framework components
│   │   ├── base.py              # Base interfaces
│   │   ├── model_manager.py     # Model interaction manager
│   │   └── test_runner.py       # Test execution engine
│   ├── evaluators/              # Compliance evaluators
│   │   ├── generic_compliance/   # Generic compliance evaluator
│   │   └── registry.py          # Evaluator registry
│   ├── examples/                # Example prompts and configs
│   └── utils/                   # Utility functions
├── docs/                        # Documentation
├── requirements.txt             # Python dependencies
├── .env.example                # Environment configuration template
├── docker-compose.yml          # Docker composition
└── Dockerfile.py312            # Docker build configuration
```

## Troubleshooting

### Common Issues

**1. API Server Won't Start**
```bash
# Check if port 8000 is in use
lsof -i :8000  # Linux/macOS
netstat -ano | findstr :8000  # Windows

# Use different port
uvicorn api_server:app --port 8001
```

**2. GPU Not Detected**
```bash
# Check NVIDIA drivers
nvidia-smi

# Test PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Check diagnostics endpoint
curl http://localhost:8000/api/debug/gpu
```

**3. Milvus Connection Failed**
```bash
# Check Milvus is running
docker ps | grep milvus

# Test connection
curl http://localhost:19530/health

# Check logs
docker logs milvus
```

**4. Import Errors**
```bash
# Reinstall dependencies
pip install --force-reinstall -r requirements.txt

# Check Python version
python --version  # Should be 3.12+
```

**5. API Key Issues**
- Ensure API keys are passed in request body, not environment variables
- Verify API key format matches provider requirements
- Check provider-specific validation at `/api/providers/{provider}/validate`

**6. Model Loading Errors**
```bash
# Check available disk space
df -h

# Monitor memory usage
free -h  # Linux
top      # All systems

# Check model cache
ls ~/.cache/huggingface/transformers/
```

**7. RAG System Issues**
```bash
# Test Milvus collections
curl http://localhost:8000/milvus/collections

# Check document upload
curl -X POST http://localhost:8000/rag/upload-pdf \
  -F "file=@test.pdf"

# Verify vector store connection
curl http://localhost:8000/api/health/milvus
```

### Performance Optimization

**1. GPU Memory Management**
```bash
# Monitor GPU memory
nvidia-smi -l 1

# Configure memory allocation in .env
PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

**2. Model Caching**
- Models are automatically cached after first load
- Cache location: `~/.cache/huggingface/`
- Clear cache if issues: `rm -rf ~/.cache/huggingface/`

**3. Batch Processing**
- Use `/api/test/batch` for multiple models/prompts
- Configure appropriate batch sizes based on available memory
- Monitor system resources during batch operations

### Logging and Debugging

**1. Enable Debug Logging**
```python
# In api_server.py, modify logging level
import logging
logging.basicConfig(level=logging.DEBUG)
```

**2. Check Logs**
```bash
# Docker logs
docker logs ai-compliance-backend

# Direct execution logs appear in terminal
python api_server.py
```

**3. API Debugging**
```bash
# Use verbose curl
curl -v http://localhost:8000/api/test

# Check request/response with HTTPie
pip install httpie
http POST localhost:8000/api/test model_ids:='["test"]'
```

## Production Deployment

### Environment Preparation

**1. Server Requirements**
- **CPU**: 4+ cores recommended
- **RAM**: 8GB minimum, 16GB+ recommended
- **GPU**: NVIDIA GPU with 8GB+ VRAM (optional but recommended)
- **Storage**: 50GB+ for model cache and documents
- **Network**: Stable internet for API calls

**2. Security Configuration**
```bash
# Update CORS settings for production domain
# In api_server.py, modify origins list
origins = [
    "https://your-frontend-domain.com",
    "https://your-app-domain.com"
]

# Use environment variables for sensitive config
export MILVUS_HOST=your-milvus-server
export MILVUS_PORT=19530
```

**3. Process Management**
```bash
# Using systemd (Linux)
sudo nano /etc/systemd/system/ai-compliance.service

[Unit]
Description=AI Compliance Backend
After=network.target

[Service]
Type=simple
User=your-user
WorkingDirectory=/path/to/AI-Compliance-Python-Backend
Environment=PATH=/path/to/venv/bin
ExecStart=/path/to/venv/bin/uvicorn api_server:app --host 0.0.0.0 --port 8000 --workers 4
Restart=always

[Install]
WantedBy=multi-user.target

# Enable and start service
sudo systemctl enable ai-compliance
sudo systemctl start ai-compliance
```

**4. Reverse Proxy (Nginx)**
```nginx
server {
    listen 80;
    server_name your-api-domain.com;
    
    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

### Docker Production Deployment

**1. Production Docker Compose**
```yaml
version: '3.8'
services:
  ai-compliance:
    build:
      context: .
      dockerfile: Dockerfile.py312
    ports:
      - "8000:8000"
    environment:
      - MILVUS_HOST=milvus
      - MILVUS_PORT=19530
    depends_on:
      - milvus
    restart: unless-stopped
    volumes:
      - model_cache:/root/.cache/huggingface
    
  milvus:
    image: milvusdb/milvus:latest
    ports:
      - "19530:19530"
      - "9091:9091"
    volumes:
      - milvus_data:/var/lib/milvus/data
      - milvus_logs:/var/lib/milvus/logs
    restart: unless-stopped

  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
    depends_on:
      - ai-compliance
    restart: unless-stopped

volumes:
  model_cache:
  milvus_data:
  milvus_logs:
```

**2. Health Monitoring**
```bash
# Health check script
#!/bin/bash
HEALTH_URL="http://localhost:8000/api"
if curl -f $HEALTH_URL > /dev/null 2>&1; then
    echo "API is healthy"
    exit 0
else
    echo "API is down"
    exit 1
fi
```

### Backup and Maintenance

**1. Backup Milvus Data**
```bash
# Backup Milvus collections
docker exec milvus milvus-backup create --collection ComplyAI_New

# Backup volumes
docker run --rm -v milvus_data:/data -v $(pwd):/backup alpine \
  tar czf /backup/milvus_backup.tar.gz /data
```

**2. Model Cache Maintenance**
```bash
# Clean old cached models (if needed)
find ~/.cache/huggingface -name "*.bin" -mtime +30 -delete

# Monitor cache size
du -sh ~/.cache/huggingface
```

**3. Log Rotation**
```bash
# Configure logrotate for application logs
sudo nano /etc/logrotate.d/ai-compliance

/var/log/ai-compliance/*.log {
    daily
    missingok
    rotate 14
    compress
    delaycompress
    notifempty
    create 644 your-user your-user
}
```

## Development Guidelines

### Code Style

```bash
# Install development dependencies
pip install black flake8 isort pytest

# Format code
black framework/ api_server.py

# Check style
flake8 framework/ api_server.py

# Sort imports
isort framework/ api_server.py
```

### Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=framework tests/

# Test specific component
pytest tests/test_evaluators.py
```

### Contributing

1. **Fork and Clone**
   ```bash
   git clone https://github.com/your-username/AI-Compliance-Python-Backend.git
   cd AI-Compliance-Python-Backend
   ```

2. **Create Feature Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make Changes**
   - Follow existing code patterns
   - Add tests for new functionality
   - Update documentation

4. **Test Changes**
   ```bash
   pytest
   python api_server.py  # Manual testing
   ```

5. **Submit Pull Request**
   - Clear description of changes
   - Include test results
   - Update documentation if needed

## Support and Resources

### Documentation
- **API Reference**: [api.md](api.md)
- **Unified API Guide**: [../UNIFIED_API_WALKTHROUGH.md](../UNIFIED_API_WALKTHROUGH.md)
- **Interactive Docs**: http://localhost:8000/docs

### Community
- **Issues**: GitHub Issues for bug reports
- **Discussions**: GitHub Discussions for questions
- **Contributing**: Check GitHub Issues and Discussions for contribution ideas if a `CONTRIBUTING.md` file is not available.

### External Resources
- **FastAPI Documentation**: https://fastapi.tiangolo.com/
- **Milvus Documentation**: https://milvus.io/docs
- **PyTorch CUDA Setup**: https://pytorch.org/get-started/locally/

This guide should provide everything needed to successfully set up and run the AI Compliance Testing Backend. For specific issues not covered here, please check the GitHub issues or create a new issue with detailed error information.