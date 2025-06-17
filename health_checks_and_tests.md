## Health Checks and Tests

This section provides information on how to monitor the health of the backend services and how to run tests to ensure functionality and reliability.

### Health Check Endpoints

Health check endpoints are crucial for load balancers, container orchestration systems (like Kubernetes), and monitoring tools to determine if a service instance is running correctly and ready to accept traffic.

| Endpoint Path                 | Service(s) Concerned          | Method | Expected Response (Success)                                     | Checks Performed                                                                                                |
| :---------------------------- | :---------------------------- | :----- | :-------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------- |
| `/api/health/live`            | All HTTP-based services (API Gateway, User, Product, Order) | GET    | HTTP 200 OK, simple JSON like `{"status": "alive"}`           | Basic application responsiveness. Indicates the server process is running.                                    |
| `/api/health/ready`           | All HTTP-based services       | GET    | HTTP 200 OK, JSON like `{"status": "ready", "dependencies": {"db": "ok", "cache": "ok"}}` | Application responsiveness and connectivity to critical dependencies (e.g., database, cache, message broker). |
| `/api/health/db`              | Any service using Django ORM  | GET    | HTTP 200 OK if DB connection is fine, else HTTP 503            | Verifies database connectivity (e.g., can perform a simple query like `SELECT 1`).                            |
| `/api/health/cache`           | Any service using Redis       | GET    | HTTP 200 OK if Cache connection is fine, else HTTP 503           | Verifies Redis connectivity (e.g., can PING the Redis server).                                                |
| `/api/health/message_broker`  | Services using Celery/MQ      | GET    | HTTP 200 OK if MQ connection is fine, else HTTP 503              | Verifies connection to RabbitMQ/Redis (as message broker).                                                    |
| `/api/health/milvus`          | Services interacting with Milvus | GET    | HTTP 200 OK if Milvus connection is fine, else HTTP 503          | Verifies connectivity to the Milvus instance (e.g., attempts to get server version or collection stats).     |
| `/admin/login/` (or similar Django Admin URL) | API Gateway / Main Django app | GET    | HTTP 200 OK (shows login page)                                  | If Django Admin is enabled, this can act as a basic check that Django is running.                           |

**Notes on Health Checks:**

*   **Liveness vs. Readiness:**
    *   **Liveness (`/api/health/live`):** Indicates if the application process is running. If this fails, the orchestrator might restart the container.
    *   **Readiness (`/api/health/ready`):** Indicates if the application is ready to serve traffic (i.e., dependencies are met). If this fails, the orchestrator should not send traffic to this instance.
*   **Implementation:** These endpoints need to be implemented within the respective services (e.g., using Django views). Libraries like `django-health-check` can simplify this.
*   **Security:** Health check endpoints should generally not expose sensitive information. They might be protected by network rules if they provide detailed dependency statuses.
*   **Celery Workers:** Celery workers don't typically expose HTTP endpoints. Their health is often monitored by checking their connection to the message broker, task execution rates, and error logs. Tools like Flower can be used for Celery monitoring.

### Testing the Backend

A combination of automated tests and manual checks should be used to verify the backend's correctness.

#### 1. Automated Tests

The primary method for ensuring code quality and preventing regressions. These are typically run in CI/CD pipelines and during local development.

*   **Unit Tests:**
    *   **Description:** Test individual functions, classes, or modules in isolation.
    *   **Tools:** `pytest`, `unittest` (Python standard library).
    *   **Command (example using pytest):**
        ```bash
        pytest path/to/your/service/tests/unit/
        # or from the project root
        pytest
        ```
*   **Integration Tests:**
    *   **Description:** Test interactions between different components or services (e.g., service interaction with the database, cache, or other internal APIs).
    *   **Tools:** `pytest`, Django's test client, `requests-mock` (for external services).
    *   **Command (example):**
        ```bash
        pytest path/to/your/service/tests/integration/
        ```
*   **End-to-End (E2E) / API Tests:**
    *   **Description:** Test the full request-response cycle through the API Gateway to the backend services.
    *   **Tools:** `pytest` with Django REST framework's test client, Postman (with Newman for CLI execution), or other API testing tools.
    *   **Example custom scripts (if they exist):**
        *   `test_api.py`: A script that uses `requests` or a test client to hit various API endpoints and assert responses.
            ```bash
            python tests/test_api.py
            ```
        *   `test_api_connections.py`: A script specifically for testing connections to dependent services like databases, Milvus, etc., from the API's perspective.
            ```bash
            python tests/test_api_connections.py
            ```
        *   `test_torch.py` (if using PyTorch, e.g., in an ML/LLM service): A script to verify PyTorch setup, model loading, or basic tensor operations.
            ```bash
            python tests/test_torch.py
            ```
*   **Running All Tests:**
    ```bash
    # Using pytest from the project root
    pytest

    # With coverage report
    pytest --cov=. --cov-report html
    ```

#### 2. Interactive API Documentation / Manual Testing

*   **Swagger / OpenAPI UI:**
    *   **Location:** Typically available at `/api/docs/`, `/api/swagger/`, or `/api/redoc/` if using tools like `drf-yasg` or `drf-spectacular`.
    *   **Usage:** Allows developers and QA to interactively explore API endpoints, view request/response schemas, and send test requests directly from the browser. This is excellent for manual smoke testing and understanding API behavior.

#### 3. Local Development Testing

*   **Django Development Server:**
    *   **Command:** `python manage.py runserver`
    *   **Usage:** For running individual Django services locally. Allows quick testing of changes.
*   **Docker Compose:**
    *   **Command:** `docker-compose up`
    *   **Usage:** To run the entire stack (or a subset of services) locally as defined in `docker-compose.yml`. This is useful for testing inter-service communication.
    *   Individual service logs can be checked using `docker-compose logs <service_name>`.

#### 4. Celery Task Testing

*   **Local Execution:** Celery tasks can be tested by calling their `delay()` or `apply_async()` methods in a Django shell or a test script, then checking the results or side effects.
*   **Celery Flower:** A web-based tool for monitoring Celery tasks and workers. Can be run locally or in a staging environment.

By utilizing these health checks and testing strategies, developers can maintain a high degree of confidence in the stability and correctness of the backend system.
