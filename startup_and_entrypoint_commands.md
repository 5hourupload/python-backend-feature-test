## Startup and Entrypoint Commands

This section describes the commands and initialization steps required to start each service of the backend system. These commands are typically used in `Dockerfile` CMD/ENTRYPOINT instructions, `docker-compose.yml` files, or process managers like `systemd` or `supervisor`.

### Initialization Steps (Order may vary)

These steps are often performed during the deployment process or as part of an entrypoint script before the main application server starts.

1.  **Apply Database Migrations:**
    *   **Service(s):** Any service that interacts with the Django ORM (User, Product, Order services). Usually, one designated service or a separate migration job handles this to avoid race conditions.
    *   **Command:**
        ```bash
        python manage.py migrate
        ```
    *   **Notes:** Ensures the database schema is up-to-date with the models defined in the code. This should be run before starting the application servers that depend on the schema.

2.  **Collect Static Files (Django):**
    *   **Service(s):** Primarily the API Gateway or a service responsible for serving Django Admin static files if the admin interface is used.
    *   **Command:**
        ```bash
        python manage.py collectstatic --noinput
        ```
    *   **Notes:** Gathers all static files (CSS, JavaScript, images) into a single directory (`STATIC_ROOT`) for serving in production.

3.  **Create Superuser (Optional, for initial setup):**
    *   **Service(s):** User Service or a management task.
    *   **Command (Interactive):**
        ```bash
        python manage.py createsuperuser
        ```
    *   **Command (Non-interactive, via script or custom management command):**
        ```bash
        # Example: DJANGO_SUPERUSER_USERNAME, DJANGO_SUPERUSER_PASSWORD, DJANGO_SUPERUSER_EMAIL must be set as env vars
        python manage.py createsuperuser --noinput
        ```
    *   **Notes:** For creating an initial administrator account. Often done manually or via a setup script during the first deployment.

4.  **Cache Warmup (Optional):**
    *   **Service(s):** Services heavily reliant on cached data (e.g., Product Service).
    *   **Method:** Custom management command or script.
        ```bash
        python manage.py warmup_cache
        ```
    *   **Notes:** Pre-populates the cache with frequently accessed data to improve initial response times after deployment. The `warmup_cache` command is hypothetical and would need to be implemented.

5.  **Model Preloading (If applicable, e.g., ML Models for an LLM service):**
    *   **Service(s):** Any service that uses large models which take time to load.
    *   **Method:** Implemented within the service's startup routine or a custom management command.
    *   **Notes:** Ensures that machine learning models or other large assets are loaded into memory before the service starts accepting requests, reducing latency on initial calls.

6.  **Evaluator Discovery (If applicable, for systems with pluggable evaluators):**
    *   **Service(s):** A service that dynamically discovers and loads evaluation components.
    *   **Method:** Implemented within the service's startup logic.
    *   **Notes:** Scans predefined directories or entry points to register available evaluators.

### Service Startup Commands

These are the commands to run the main processes for each service. They usually follow the initialization steps.

#### 1. API Gateway / Main Application (Django with Gunicorn/Uvicorn)

*   **Assuming a Django project named `myproject` and an ASGI application instance `myproject.asgi:application` or WSGI `myproject.wsgi:application`.**

*   **Using Gunicorn (for WSGI):**
    ```bash
    gunicorn myproject.wsgi:application \
        --bind 0.0.0.0:8000 \
        --workers <num_workers> \
        --threads <num_threads_per_worker> \
        --log-level info \
        --access-logfile '-' \
        --error-logfile '-'
    ```
    *   `<num_workers>`: Typically `(2 * NUM_CORES) + 1`.
    *   `<num_threads_per_worker>`: If using sync workers.

*   **Using Uvicorn (for ASGI, if using async features extensively):**
    ```bash
    uvicorn myproject.asgi:application \
        --host 0.0.0.0 \
        --port 8000 \
        --workers <num_workers> \
        --log-level info
    ```
    *   `<num_workers>`: Depends on the application's nature (CPU-bound vs I/O-bound).

*   **Notes:**
    *   These commands are typically the `CMD` or `ENTRYPOINT` in a Dockerfile for the service that runs Django (e.g., User, Product, Order services, or a monolithic Django app).
    *   If these services are separate Django projects, each would have its own `manage.py` and project structure. The commands above assume a single primary Django application, but can be adapted. If they are distinct microservices, each would have its own similar startup command.
    *   The API Gateway itself might be a separate technology (e.g., Nginx, Traefik, dedicated cloud gateway) configured to route to these backend Django instances. If the "API Gateway" mentioned in the architecture is one of the Django services acting as a primary entry point, then the above commands apply.

#### 2. Celery Worker

*   **Service(s):** Any service that processes background tasks (e.g., Notification Service, Order Service for post-order processing).
*   **Command:**
    ```bash
    celery -A myproject worker -l info -Q <queue_name_1>,<queue_name_2> --concurrency <num_concurrent_workers>
    ```
    *   `-A myproject`: Points to the Celery application instance (e.g., in `myproject/celery.py`).
    *   `-l info`: Log level.
    *   `-Q <queue_name_1>,<queue_name_2>`: Comma-separated list of queues this worker should consume from. Important for routing tasks to appropriate workers.
    *   `--concurrency <num_concurrent_workers>`: Number of child processes to handle tasks.

*   **Notes:**
    *   You might run multiple Celery worker processes, each configured to listen to different queues based on the task types.

#### 3. Celery Beat (Scheduler for Periodic Tasks)

*   **Service(s):** Usually run as a single instance in the cluster.
*   **Command:**
    ```bash
    celery -A myproject beat -l info --scheduler django_celery_beat.schedulers:DatabaseScheduler
    ```
    *   `django_celery_beat.schedulers:DatabaseScheduler`: If using Django Celery Beat to store schedules in the database.

*   **Notes:**
    *   Only one Celery Beat instance should be running for your entire Celery setup to avoid duplicate task scheduling.

### Entrypoint Script Example (`entrypoint.sh`)

It's common to use an entrypoint script in Docker containers to handle multiple initialization steps before starting the main application.

```bash
#!/bin/sh

# Exit on error
set -e

echo "Applying database migrations..."
python manage.py migrate --noinput

echo "Collecting static files..."
python manage.py collectstatic --noinput

# Optional: Create superuser if variables are set (use with caution in production)
# if [ "$DJANGO_SUPERUSER_USERNAME" ] && [ "$DJANGO_SUPERUSER_PASSWORD" ] && [ "$DJANGO_SUPERUSER_EMAIL" ]; then
#   echo "Creating superuser..."
#   python manage.py createsuperuser --noinput || echo "Superuser already exists or error."
# fi

# Optional: Warm up cache
# echo "Warming up cache..."
# python manage.py warmup_cache

echo "Starting application server..."
# Execute the CMD passed to the Docker container (e.g., gunicorn or uvicorn command)
exec "$@"
```

**Dockerfile Usage with Entrypoint:**
```dockerfile
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
# CMD for Gunicorn (example)
CMD ["gunicorn", "myproject.wsgi:application", "--bind", "0.0.0.0:8000", "--workers", "3"]
# CMD for Celery worker (example)
# CMD ["celery", "-A", "myproject", "worker", "-l", "info"]
```

This structure provides a robust way to manage application startup, ensuring all necessary preliminary steps are completed. The specific commands and initialization tasks will depend on the exact architecture and requirements of each service.
