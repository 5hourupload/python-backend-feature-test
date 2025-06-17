## Runtime and System Dependencies

This section outlines the necessary Python packages and system-level dependencies required to run the backend application. These dependencies are typically managed through `requirements.txt` files for Python and Dockerfiles for system packages within containerized environments.

### Python Version

*   **Python 3.9+:** The application is developed and tested with Python 3.9 or newer. Specific minor versions might be enforced in `Pipfile` or `pyproject.toml` if using Poetry/Pipenv.

### Python Packages (`requirements.txt` / `requirements-dev.txt`)

This is a representative list. Actual projects will have specific versions pinned in their requirements files.

#### Core Application & Web Framework (All Services)

*   `django`: The core web framework.
*   `djangorestframework`: For building REST APIs.
*   `python-dotenv`: For managing environment variables from `.env` files during development.
*   `gunicorn` / `uvicorn`: WSGI/ASGI server for running Django in production.
*   `psycopg2-binary`: PostgreSQL adapter for Python.
*   `redis`: Python client for Redis.
*   `celery`: For asynchronous task processing.
*   `requests`: For making HTTP requests to external services.
*   `PyJWT`: For handling JSON Web Tokens (if used for authentication).
*   `django-cors-headers`: For handling Cross-Origin Resource Sharing (CORS).

#### Specific Services (Illustrative - might be in a common requirements file)

*   **User Service:**
    *   `bcrypt` / `argon2-cffi`: For password hashing.
*   **Order Service:**
    *   `stripe`: Python client for Stripe API (if Stripe is the payment gateway).
    *   _(Similar SDKs for other payment gateways)_
*   **Notification Service:**
    *   `sendgrid`: Python client for SendGrid API (if SendGrid is the email service).
    *   `twilio`: Python client for Twilio API (if Twilio is the SMS service).
    *   _(Similar SDKs for other notification providers)_
    *   `pika` / `librabbitmq`: If direct interaction with RabbitMQ is needed beyond Celery's abstraction.

#### Development & Testing (`requirements-dev.txt`)

*   `pytest`: For running automated tests.
*   `pytest-django`: Pytest plugin for Django.
*   `pytest-cov`: For measuring test coverage.
*   `flake8` / `pylint` / `black` / `isort`: For code linting and formatting.
*   `factory-boy`: For creating test data fixtures.
*   `ipdb` / `pudb`: Debugging tools.
*   `django-debug-toolbar`: For debugging Django applications in development.
*   `drf-yasg` or `drf-spectacular`: For Swagger/OpenAPI documentation generation.

### System-Level Packages (from Dockerfiles or Server Setup)

These packages are typically required on the host system or within the Docker containers where the application runs.

#### Base System & Python Build

*   `build-essential`: Contains compilers (gcc, g++) and tools like `make`, necessary for building some Python packages with C extensions.
*   `python3-dev`: Header files and static libraries for Python, needed for compiling Python C extensions.
*   `python3-pip`: For installing Python packages.
*   `python3-venv`: For creating virtual environments.
*   `curl`, `wget`: For downloading files.
*   `git`: For version control (pulling code, installing packages from git).
*   `libpq-dev`: PostgreSQL client development libraries (needed for `psycopg2`).
*   `libssl-dev`, `libffi-dev`: For SSL/TLS support and foreign function interfaces.

#### Database Client Utilities (Optional, for direct interaction or specific tools)

*   `postgresql-client`: For `psql` command-line utility to interact with PostgreSQL.

#### Message Broker Related (if not using managed services)

*   `rabbitmq-server`: If running a self-hosted RabbitMQ instance. (Typically in its own container/server)

#### General Utilities

*   `netcat` / `telnet`: For network connectivity troubleshooting.
*   `vim` / `nano`: Basic text editors for debugging within containers.
*   `procps`: For utilities like `ps` and `top`.

### Operating System Requirements

*   **Linux:** The application is primarily designed and tested for deployment on Linux-based systems. This is standard for containerized applications using Docker.
    *   Common distributions include Debian, Ubuntu, Alpine Linux (often used for smaller Docker images).
*   **macOS / Windows (for Development):** Developers can work on macOS or Windows, typically using Docker Desktop to replicate the Linux environment for consistency. Native Windows environments might require adjustments, especially for C-extension packages.

### Docker Specific (`requirements-docker.txt` or Dockerfile `RUN` commands)

Sometimes, a separate `requirements-docker.txt` might be used, or these dependencies are installed directly in the `Dockerfile`.

*   This often mirrors the main `requirements.txt` but might omit development tools to keep the image size smaller.
*   System-level packages are installed via `apt-get install` (Debian/Ubuntu), `apk add` (Alpine), etc., within the Dockerfile.

**Example Dockerfile Snippet (Debian/Ubuntu based):**
```dockerfile
# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    python3-dev \
    libpq-dev \
    curl \
    git \
    --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```

This list provides a solid foundation for setting up the development and production environments. Always refer to the project's specific `requirements.txt`, `Dockerfile`, and other configuration files for the most accurate and up-to-date dependency information.
