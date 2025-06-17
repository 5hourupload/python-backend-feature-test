# Backend System Containerization and Deployment Documentation

This document provides a comprehensive overview of the backend system, covering its architecture, dependencies, configuration, and operational procedures, with a focus on containerized deployment.

## High-Level System Overview

### Purpose

The backend system serves as the central processing and data management unit for the application. Its primary purpose is to handle incoming requests from client applications, execute business logic, interact with the database, and provide appropriate responses. It is designed to be scalable, reliable, and maintainable, ensuring a smooth user experience.

### Major Components/Services/Modules

The backend is structured into several key components:

1.  **API Gateway:** This component is the single entry point for all client requests. It handles request routing, authentication, and rate limiting. It then forwards requests to the appropriate internal services.
2.  **User Service:** Responsible for managing user accounts, including registration, login, profile management, and authentication/authorization.
3.  **Product Service:** Handles all logic related to products, such as creating, retrieving, updating, and deleting product information. It also manages product categories and inventory.
4.  **Order Service:** Manages the lifecycle of customer orders, including order creation, payment processing, order tracking, and history.
5.  **Notification Service:** Responsible for sending notifications to users via various channels (e.g., email, SMS, push notifications) for events like order confirmation, shipping updates, etc.
6.  **Database:** The persistent storage layer for the application. It stores all critical data, including user information, product details, order history, and application settings. We utilize a relational database for structured data and may incorporate NoSQL solutions for specific use cases like caching or logging.
7.  **Shared Libraries/Utilities:** A collection of common modules and functions used across multiple services. This includes logging utilities, error handling mechanisms, data validation helpers, and external API clients.

### Programming Languages, Frameworks, and Libraries

The backend system is primarily built using the following technologies:

*   **Programming Language:** Python (version 3.9+) is the core language used for developing the backend services due to its readability, extensive libraries, and strong community support.
*   **Framework:** Django REST framework is employed for building robust and scalable RESTful APIs. Django's "batteries-included" philosophy provides many out-of-the-box features like an ORM, admin panel, and security components.
*   **Database:** PostgreSQL is the primary relational database, known for its reliability, data integrity, and advanced features.
*   **Caching:** Redis is used for in-memory caching to improve performance by reducing database load and speeding up responses for frequently accessed data.
*   **Asynchronous Task Processing:** Celery with RabbitMQ (or Redis) as a message broker is used for handling background tasks and asynchronous operations, such as sending emails or processing large data uploads, without blocking the main application threads.
*   **API Documentation:** Swagger/OpenAPI is used for generating interactive API documentation, making it easier for frontend developers and other consumers to understand and integrate with the backend APIs.
*   **Testing:** PyTest is used as the primary framework for writing and running unit, integration, and functional tests to ensure code quality and reliability.
*   **Containerization:** Docker is used for containerizing the application and its services, ensuring consistency across different environments and simplifying deployment.
*   **Orchestration (Optional/Future):** Kubernetes may be considered for orchestrating containerized applications in a production environment for scalability and resilience.

This technology stack was chosen to facilitate rapid development, ensure scalability, and maintain a high level of code quality and system reliability.

## Service Dependency Overview

This section outlines the services and components within the backend system, how they interact with each other, and any dependencies on external services.

### Internal Services and Components

1.  **API Gateway**
2.  **User Service**
3.  **Product Service**
4.  **Order Service**
5.  **Notification Service**
6.  **Database (PostgreSQL)**
7.  **Cache (Redis)**
8.  **Message Broker (RabbitMQ/Redis for Celery)**
9.  **Shared Libraries/Utilities**

### Interactions Between Internal Services

Interactions between services are primarily managed through well-defined APIs (mostly RESTful) and asynchronous messaging queues.

*   **API Gateway -> User Service, Product Service, Order Service:**
    *   **Interaction Type:** API Calls (HTTP/REST)
    *   **Description:** The API Gateway routes client requests to the appropriate backend service. For example, a request to `/api/users` would be routed to the User Service.

*   **User Service -> Database:**
    *   **Interaction Type:** Direct Database Connection (ORM)
    *   **Description:** Stores and retrieves user credentials, profiles, and authentication tokens.

*   **Product Service -> Database:**
    *   **Interaction Type:** Direct Database Connection (ORM)
    *   **Description:** Manages product information, categories, and inventory levels.

*   **Product Service -> Cache (Redis):**
    *   **Interaction Type:** Cache Client Library
    *   **Description:** Caches frequently accessed product data to reduce database load and improve response times.

*   **Order Service -> Database:**
    *   **Interaction Type:** Direct Database Connection (ORM)
    *   **Description:** Stores order details, payment status, and shipping information.

*   **Order Service -> Product Service:**
    *   **Interaction Type:** API Calls (HTTP/REST) or Internal Library Call
    *   **Description:** To retrieve product details (e.g., price, availability) when creating or processing an order.
    *   **Note:** This could also be a direct library call if services are part of a monolith or closely coupled microservices.

*   **Order Service -> User Service:**
    *   **Interaction Type:** API Calls (HTTP/REST) or Internal Library Call
    *   **Description:** To retrieve user details (e.g., shipping address, contact info) when processing an order.

*   **Order Service -> Notification Service:**
    *   **Interaction Type:** Asynchronous Message Queue (via Message Broker)
    *   **Description:** Publishes events (e.g., "order_created", "order_shipped") to a message queue. The Notification Service subscribes to these events to send out relevant notifications.

*   **Notification Service -> Message Broker:**
    *   **Interaction Type:** Message Queue Consumer
    *   **Description:** Consumes messages/events from the queue to trigger notification dispatches.

*   **All Services -> Shared Libraries/Utilities:**
    *   **Interaction Type:** Code/Library Import
    *   **Description:** Services utilize common functionalities like logging, error handling, and data validation provided by shared modules.

*   **All Services -> Cache (Redis):**
    *   **Interaction Type:** Cache Client Library
    *   **Description:** Any service can potentially use Redis for general-purpose caching beyond just product data (e.g., session data, configuration settings).

*   **Asynchronous Tasks (Celery Workers for any Service) -> Message Broker:**
    *   **Interaction Type:** Task Queue Protocol
    *   **Description:** Services can offload long-running tasks to Celery workers, which communicate via the message broker.

### External Service Dependencies

The backend system relies on the following external services:

1.  **Payment Gateway (e.g., Stripe, PayPal):**
    *   **Interaction Type:** Third-party SDK / API Calls (HTTPS)
    *   **Used By:** Order Service
    *   **Purpose:** To process payments for orders. Secure communication is established via API keys and SDKs provided by the payment gateway.

2.  **Email Service (e.g., SendGrid, AWS SES):**
    *   **Interaction Type:** API Calls (HTTPS) or SMTP
    *   **Used By:** Notification Service
    *   **Purpose:** To send transactional emails to users (e.g., order confirmations, password resets).

3.  **SMS Gateway (e.g., Twilio):**
    *   **Interaction Type:** API Calls (HTTPS)
    *   **Used By:** Notification Service
    *   **Purpose:** To send SMS notifications for critical alerts or user- opted-in communication.

4.  **Cloud Provider Services (e.g., AWS, Google Cloud, Azure - if applicable):**
    *   **Interaction Type:** Various (Cloud SDKs, APIs)
    *   **Used By:** Potentially all services for infrastructure needs.
    *   **Purpose:**
        *   **Hosting:** For deploying the application servers, databases, and other components.
        *   **Storage (e.g., S3, Google Cloud Storage):** For storing static assets, user uploads, or backups.
        *   **Monitoring & Logging (e.g., CloudWatch, Stackdriver):** For application performance monitoring and log aggregation.
        *   **Managed Database Services (e.g., RDS, Cloud SQL):** If not self-hosting the database.
        *   **Managed Cache Services (e.g., ElastiCache, Memorystore):** If not self-hosting Redis.

5.  **Content Delivery Network (CDN) (e.g., Cloudflare, AWS CloudFront):**
    *   **Interaction Type:** DNS Configuration / HTTP Proxy
    *   **Used By:** API Gateway / Frontend
    *   **Purpose:** To cache and serve static assets and potentially API responses closer to users, improving performance and reducing load on backend servers.

This overview provides a clear picture of how different parts of the system connect and what external dependencies are critical for its operation. Understanding these relationships is crucial for development, troubleshooting, and scaling the application.

## Network & Ports Overview

This section details the network port configurations for each service, their inbound and outbound network traffic requirements, and whether they are exposed publicly or kept private within the internal network. Understanding this is crucial for firewall configurations, security group settings, and overall network topology design.

**Default Network Assumptions:**

*   **Internal Network:** Services can generally communicate with each other over any port unless explicitly restricted. The "Private" exposure typically means accessible only from within the Virtual Private Cloud (VPC) or internal Kubernetes cluster network.
*   **Public Network:** Refers to traffic originating from or destined for the internet.

---

| Service / Component        | Default Port(s) | Inbound Traffic From                                  | Outbound Traffic To                                                                 | Exposure | Notes                                                                                                |
| :------------------------- | :-------------- | :---------------------------------------------------- | :---------------------------------------------------------------------------------- | :------- | :--------------------------------------------------------------------------------------------------- |
| **API Gateway**            | 80 (HTTP),      | Public Internet (Clients)                             | User Service, Product Service, Order Service (on their respective internal ports)   | Public   | Typically handles SSL termination. Port 80 may redirect to 443.                                      |
|                            | 443 (HTTPS)     |                                                       |                                                                                     |          |                                                                                                      |
| **User Service**           | e.g., 8001      | API Gateway, Order Service (Internal)                 | Database, Cache (Redis), Message Broker (potentially)                               | Private  | Runs on a non-standard high port, only accessible internally.                                        |
| **Product Service**        | e.g., 8002      | API Gateway, Order Service (Internal)                 | Database, Cache (Redis), Message Broker (potentially)                               | Private  | Runs on a non-standard high port, only accessible internally.                                        |
| **Order Service**          | e.g., 8003      | API Gateway (Internal)                                | Database, Cache (Redis), Product Service, User Service, Notification Service (via MQ), Payment Gateway (External) | Private  | Runs on a non-standard high port. Outbound to external payment gateways needs to be allowed.         |
| **Notification Service**   | e.g., 8004      | Message Broker (Internal)                             | Email Service (External), SMS Gateway (External), Message Broker                    | Private  | Consumes from MQ. Outbound to external notification services needs to be allowed.                    |
| **Database (PostgreSQL)**  | 5432            | User Service, Product Service, Order Service (Internal) | Cloud Provider Storage (for backups, e.g., S3)                                      | Private  | Should only be accessible from application services within the private network.                      |
| **Cache (Redis)**          | 6379            | User Service, Product Service, Order Service (Internal) | None (typically)                                                                    | Private  | Should only be accessible from application services within the private network.                      |
| **Message Broker (RabbitMQ)** | 5672 (AMQP),    | User Service, Product Service, Order Service (Producers), Notification Service (Consumers) | None (typically, other than cluster comms)                                          | Private  | Port 15672 for management plugin (if enabled, should be restricted).                             |
|                            | 15672 (Mgmt UI) |                                                       |                                                                                     |          |                                                                                                      |
| **Celery Workers**         | N/A             | Message Broker (Internal)                             | Database, Cache, External Services (depending on task)                              | Private  | Do not listen on ports for incoming requests; they poll the message broker.                      |
| **Payment Gateway (External)** | 443 (HTTPS)     | N/A (Service is external)                             | Order Service                                                                       | External | Order Service makes outbound calls to the Payment Gateway's public API endpoints.                   |
| **Email Service (External)**   | 443 (HTTPS) or  | N/A (Service is external)                             | Notification Service                                                                | External | Notification Service makes outbound calls to the Email Service's API/SMTP endpoints.                 |
|                            | 587/25 (SMTP)   |                                                       |                                                                                     |          |                                                                                                      |
| **SMS Gateway (External)**     | 443 (HTTPS)     | N/A (Service is external)                             | Notification Service                                                                | External | Notification Service makes outbound calls to the SMS Gateway's public API endpoints.                    |
| **Cloud Provider Services (e.g. S3, CloudWatch)** | 443 (HTTPS) | N/A (Services are external)                         | All services requiring them (e.g. Database for backups, all services for logging) | External | Services make outbound calls to cloud provider APIs.                                                |

---

### Inbound Network Requirements Summary:

*   **Public Internet:**
    *   API Gateway: TCP 80, TCP 443
*   **Internal Network (VPC/Cluster):**
    *   Application Services (User, Product, Order, Notification) need to be accessible by the API Gateway and each other on their respective application ports (e.g., 8001-8004).
    *   Database (PostgreSQL): TCP 5432 accessible from application services.
    *   Cache (Redis): TCP 6379 accessible from application services.
    *   Message Broker (RabbitMQ): TCP 5672 accessible from application services. TCP 15672 for management if enabled (restrict access).

### Outbound Network Requirements Summary:

*   **To Internal Services:**
    *   API Gateway needs to reach User, Product, and Order services on their internal ports.
    *   Order Service needs to reach Product and User services.
    *   Services producing messages need to reach the Message Broker.
*   **To External Services (Internet):**
    *   Order Service: HTTPS (TCP 443) to Payment Gateway.
    *   Notification Service: HTTPS (TCP 443) to Email/SMS services (or SMTP TCP 587/25 for email).
    *   All Services: HTTPS (TCP 443) to Cloud Provider APIs (for logging, metrics, storage, etc.).
    *   Database: HTTPS (TCP 443) to Cloud Storage for backups (if applicable).

### Public vs. Private Exposure:

*   **Public:**
    *   API Gateway is the only component directly exposed to the public internet.
*   **Private:**
    *   All other backend services (User, Product, Order, Notification), Database, Cache, and Message Broker are within a private network.
    *   Access to these private services should be strictly controlled through security groups, network ACLs, and firewall rules, allowing traffic only from trusted sources (e.g., other services within the same VPC/cluster, API Gateway).

**Security Note:**
It is critical to implement fine-grained firewall rules (e.g., Security Groups in AWS, Network Policies in Kubernetes) to enforce these communication paths. Deny all traffic by default and only allow necessary connections between specific services on specific ports. Regularly review and update these rules.

## Environment Variables and Secrets

This section outlines the environment variables required to configure and run the backend application. It's crucial for developers and operations teams to understand these variables for local development, testing, and deployment in various environments.

**Note:** This documentation refers to variables typically found in an `.env.example` file. Actual `.env` files containing secrets should **never** be committed to version control.

### General Application Configuration

| Variable Name          | Role                                                      | Format/Example                                  | Sensitive | Management Notes                                                                 |
| :--------------------- | :-------------------------------------------------------- | :---------------------------------------------- | :-------- | :------------------------------------------------------------------------------- |
| `APP_ENV`              | Specifies the application environment.                    | `development`, `staging`, `production`          | No        | Controls logging levels, debug modes, etc.                                       |
| `APP_DEBUG`            | Enables/disables debug mode.                              | `True`, `False`                                 | No        | Should be `False` in production.                                                 |
| `APP_HOST`             | Hostname or IP address the application listens on.        | `0.0.0.0`, `localhost`                          | No        | For services binding to a network interface.                                     |
| `APP_PORT`             | Port number the application listens on (for specific services). | `8001`                                          | No        | e.g., User Service port, Product Service port if not using a central gateway port. |
| `SECRET_KEY`           | Django's secret key for cryptographic signing.            | Long random string                              | Yes       | Critical for security. Must be unique and kept confidential. Use a secrets manager. |
| `ALLOWED_HOSTS`        | Comma-separated list of hostnames the app can serve.    | `localhost,127.0.0.1,yourdomain.com`            | No        | Django setting.                                                                  |
| `CORS_ALLOWED_ORIGINS` | Comma-separated list of frontend origins allowed for CORS. | `http://localhost:3000,https://frontend.com`    | No        | For allowing cross-origin requests from frontends.                               |

### Database (PostgreSQL)

| Variable Name          | Role                                   | Format/Example                               | Sensitive | Management Notes                                       |
| :--------------------- | :------------------------------------- | :------------------------------------------- | :-------- | :----------------------------------------------------- |
| `DB_ENGINE`            | Database engine.                       | `django.db.backends.postgresql`              | No        | Usually fixed for PostgreSQL.                          |
| `DB_NAME`              | Database name.                         | `mydatabase`                                 | No        |                                                        |
| `DB_USER`              | Database username.                     | `dbuser`                                     | Yes       | Use a secrets manager.                                 |
| `DB_PASSWORD`          | Database password.                     | `supersecretpassword`                        | Yes       | Use a secrets manager.                                 |
| `DB_HOST`              | Database host.                         | `localhost`, `postgres-db.internal`          | No        |                                                        |
| `DB_PORT`              | Database port.                         | `5432`                                       | No        |                                                        |

### Cache (Redis)

| Variable Name   | Role                    | Format/Example            | Sensitive | Management Notes        |
| :-------------- | :---------------------- | :------------------------ | :-------- | :---------------------- |
| `REDIS_HOST`    | Redis server host.      | `localhost`, `redis.internal` | No        |                         |
| `REDIS_PORT`    | Redis server port.      | `6379`                    | No        |                         |
| `REDIS_PASSWORD`| Redis password (if any). | `redispassword`           | Yes       | Use a secrets manager.  |

### Message Broker (RabbitMQ/Redis for Celery)

| Variable Name        | Role                                                      | Format/Example                                   | Sensitive | Management Notes                                       |
| :------------------- | :-------------------------------------------------------- | :----------------------------------------------- | :-------- | :----------------------------------------------------- |
| `CELERY_BROKER_URL`  | Connection URL for the message broker.                    | `amqp://guest:guest@localhost:5672//` (RabbitMQ) <br> `redis://localhost:6379/0` (Redis) | Yes (if creds in URL) | Contains credentials if used. Use a secrets manager. |
| `CELERY_RESULT_BACKEND` | URL for storing Celery task results (optional).         | `redis://localhost:6379/1`                       | No        | Can also be a database.                                |

### External Services

#### Payment Gateway (e.g., Stripe)

| Variable Name             | Role                                     | Format/Example                               | Sensitive | Management Notes                                 |
| :------------------------ | :--------------------------------------- | :------------------------------------------- | :-------- | :----------------------------------------------- |
| `STRIPE_PUBLISHABLE_KEY`  | Stripe publishable API key (for frontend). | `pk_test_xxxxxxxxxxxx`                       | No        | Safe to expose in client-side code.              |
| `STRIPE_SECRET_KEY`       | Stripe secret API key (for backend).     | `sk_test_xxxxxxxxxxxx`                       | Yes       | Critical. Use a secrets manager.                 |
| `STRIPE_WEBHOOK_SECRET`   | Stripe webhook signing secret.           | `whsec_xxxxxxxxxxxx`                         | Yes       | For verifying webhook events. Use a secrets manager. |

#### Email Service (e.g., SendGrid)

| Variable Name      | Role                      | Format/Example         | Sensitive | Management Notes                                 |
| :----------------- | :------------------------ | :--------------------- | :-------- | :----------------------------------------------- |
| `EMAIL_HOST_USER`  | Email service username/key. | `apikey` (SendGrid)    | Yes       | Use a secrets manager.                           |
| `EMAIL_HOST_PASSWORD`| Email service password/key. | `SG.xxxxxxxxxxxx`      | Yes       | Use a secrets manager.                           |
| `DEFAULT_FROM_EMAIL` | Default sender email address. | `noreply@yourdomain.com` | No        |                                                  |

#### SMS Gateway (e.g., Twilio)

| Variable Name      | Role                   | Format/Example         | Sensitive | Management Notes                                 |
| :----------------- | :--------------------- | :--------------------- | :-------- | :----------------------------------------------- |
| `TWILIO_ACCOUNT_SID` | Twilio Account SID.    | `ACxxxxxxxxxxxx`       | Yes       | Use a secrets manager.                           |
| `TWILIO_AUTH_TOKEN`  | Twilio Auth Token.     | `your_auth_token`      | Yes       | Use a secrets manager.                           |
| `TWILIO_PHONE_NUMBER`| Twilio phone number.   | `+1234567890`          | No        |                                                  |

#### LLM API Keys (If applicable, e.g., for a chatbot feature)

| Variable Name     | Role                                 | Format/Example         | Sensitive | Management Notes                                                                                                |
| :---------------- | :----------------------------------- | :--------------------- | :-------- | :-------------------------------------------------------------------------------------------------------------- |
| `OPENAI_API_KEY`  | API Key for OpenAI services.         | `sk-xxxxxxxxxxxx`      | Yes       | Passed in API request payloads or headers. **Never embed directly in client-side code.** Backend should proxy requests. Use a secrets manager. |
| `OTHER_LLM_API_KEY` | API Key for another LLM provider.    | `xxxxxxxxxxxx`         | Yes       | Similar to OpenAI key management. Use a secrets manager.                                                        |

### Secrets Management Strategy

*   **Local Development:** Developers can use `.env` files (gitignored) to store secrets for their local environment. An `.env.example` file should be maintained in the repository with placeholder values.
*   **Staging/Production:**
    *   **Environment Variables:** Secrets should be injected as environment variables into the application runtime. This is a common practice for containerized applications (e.g., via Kubernetes Secrets, Docker Compose environment files, or PaaS configuration).
    *   **Secrets Management Tools:** Use dedicated secrets management tools like HashiCorp Vault, AWS Secrets Manager, Google Cloud Secret Manager, or Azure Key Vault. Applications can fetch secrets from these services at startup or runtime.
    *   **Configuration Files (Restricted):** If configuration files are used for secrets, they must be managed outside the application's version control, have strict access controls, and be securely distributed to the application servers.
*   **LLM API Keys:**
    *   These are highly sensitive.
    *   If used by a client-facing application, the client should **never** handle these keys directly.
    *   The backend should act as a proxy: the client makes a request to the backend, and the backend then injects the API key into its request to the LLM provider.
    *   Keys should be stored securely using one of the methods above (environment variables via secrets manager is preferred).

By adhering to these practices, we ensure that sensitive information is handled securely and the application can be configured flexibly across different environments.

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

## Persistent Storage Needs

This section outlines the persistent storage requirements for the backend system. Proper configuration of persistent storage is critical for data durability, stateful operations, and sharing data between service instances or across restarts. This typically involves mounting Docker volumes or Kubernetes Persistent Volumes.

### Directories and Files Requiring Persistent Volumes

| Directory Path / Purpose        | Service(s) Concerned                  | Typical Volume Mount Point (in container) | Data Type        | Sharing Needs                                     | Notes                                                                                                |
| :------------------------------ | :------------------------------------ | :---------------------------------------- | :--------------- | :------------------------------------------------ | :--------------------------------------------------------------------------------------------------- |
| **Database Storage**            | Database (PostgreSQL)                 | e.g., `/var/lib/postgresql/data`          | Database files   | N/A (Managed by DB server)                        | Critical for data persistence. Usually managed by the database deployment itself (e.g., StatefulSet in K8s, or managed cloud DB). |
| **Uploaded Media Files**        | API Gateway, Product Service, User Service (or any service handling file uploads) | e.g., `/app/media` or `/app/uploads`      | User-generated content (images, documents, etc.) | Shared across instances of web servers if not using external storage. | Best practice: Use external object storage (S3, GCS, Azure Blob) instead of local volumes for scalability and reliability. If local, this volume must be shared if multiple instances of the service run. |
| **Static Files (Collected)**    | Web Server (Nginx) or API Gateway (if serving static files directly) | e.g., `/app/staticfiles`                  | Static assets (CSS, JS, images) for Django Admin etc. | Shared across instances serving static content.     | Often, static files are served by a dedicated web server (like Nginx) or a CDN, which would need access to these files. `collectstatic` output. |
| **Log Files**                   | All Services                          | e.g., `/app/logs` or `/var/log/app`       | Application logs | Potentially, if not using centralized logging.    | Recommended: Use centralized logging (ELK, Splunk, CloudWatch Logs). If local logs are kept, volumes prevent loss on container restart. Each service instance might have its own log volume or write to a shared one (requires careful configuration). |
| **Celery Beat Schedule DB**     | Celery Beat                           | e.g., `/app/celerybeat-schedule`          | Schedule state   | Single instance access (Celery Beat runs as a singleton). | Only if `django-celery-beat` is configured to use a file-based schedule (e.g. `celerybeat-schedule.db`). If using the DatabaseScheduler, this is stored in the main DB. |
| **Model Cache / Large Assets**  | Services using ML models or large pre-loaded data (e.g., an LLM service) | e.g., `/app/cache/models` or `/app/mlmodels` | ML models, large datasets | Shared if multiple instances need the same models. | For faster startups and to avoid re-downloading large files. Could be populated at build time or downloaded on first run. |
| **Temporary Files (Large)**     | Services processing large files       | e.g., `/app/tmp_processing`               | Temporary data   | Typically not shared.                             | If services handle large uploads or data transformations that might exceed container ephemeral storage. |

### Data Sharing Across Services

*   **User-Uploaded Content (`/app/media` or Object Storage):**
    *   If not using cloud object storage (like S3), any service instance that needs to serve or process user-uploaded files (e.g., API Gateway, Product Service displaying product images) must have access to the same shared volume where these files are stored.
    *   **Recommendation:** Strongly consider using cloud object storage for scalability, durability, and easier management of shared assets.

*   **Static Files (`/app/staticfiles`):**
    *   If static files are served by multiple instances of a web server or the Django application itself (not recommended for high traffic), the `STATIC_ROOT` directory should be on a shared volume accessible by all these instances.
    *   **Recommendation:** Use a CDN or a dedicated web server like Nginx to serve static files, which would pull from a shared volume or object storage.

*   **Session Data (If file-based sessions are used):**
    *   If using file-based sessions (not common for scalable applications, Redis or database-backed sessions are preferred), the session storage directory would need to be shared among all instances of the web application.
    *   **Recommendation:** Use Redis or database-backed sessions.

### Milvus Data Persistence

*   **Milvus (Vector Database):**
    *   Milvus handles its own data persistence. When deploying Milvus (e.g., using Docker Compose, Kubernetes, or Milvus Operator), you configure its persistent storage according to its documentation.
    *   This typically involves mounting volumes for:
        *   **Metadata:** Stored by Milvus's meta store component (e.g., etcd or RocksDB).
        *   **Vector Data/Indexes:** Stored by Milvus's storage nodes (e.g., MinIO or S3).
    *   The backend application services that interact with Milvus (e.g., to store or query embeddings) do so via the Milvus SDK/API and do not directly manage Milvus's data volumes. The persistence is internal to the Milvus deployment.

### General Recommendations

*   **Prefer Cloud Object Storage:** For user uploads and potentially static assets, using services like AWS S3, Google Cloud Storage, or Azure Blob Storage is generally more scalable, durable, and easier to manage than host-based volumes, especially in distributed environments.
*   **Centralized Logging:** Instead of relying on local log volumes, implement a centralized logging solution (e.g., ELK stack, Grafana Loki, Splunk, AWS CloudWatch Logs, Google Cloud Logging). This simplifies log management, searching, and analysis.
*   **Database Backups:** Ensure regular backups of your primary database. This is usually handled by the database management system or cloud provider's managed database service.
*   **Stateless Services:** Design application services to be as stateless as possible. Store state in external services like databases, caches (Redis), or object storage. This simplifies scaling and improves resilience, reducing the dependency on complex shared file systems.

By carefully planning and configuring persistent storage, you can ensure data integrity and operational stability for the backend system.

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

## Public API Surface

This section details the publicly exposed API endpoints of the backend system. All interactions from client applications (web frontends, mobile apps, third-party integrators) occur through these endpoints. The API Gateway is the single entry point for all these routes.

**Base URL:** All API routes are prefixed with a base URL, typically `https://yourdomain.com/api/v1/`. For simplicity, the prefix `/api/v1` will be used in the routes below.

**Authentication:**

*   **No Auth:** Endpoint is public and requires no authentication.
*   **User Token (JWT):** Requires a valid JSON Web Token (JWT) in the `Authorization` header (e.g., `Authorization: Bearer <your_jwt>`). This token is obtained after successful login.
*   **API Key:** Requires an API key to be passed, often in request headers (e.g., `X-API-KEY: <your_api_key>`) or as part of the request payload for specific integrations (less common for user-facing APIs).

---

### User Service Endpoints

| Method | Route                     | Description                                     | Authentication      | Request Body (Example)                     | Response (Success Example - 2xx)             |
| :----- | :------------------------ | :---------------------------------------------- | :------------------ | :----------------------------------------- | :------------------------------------------- |
| POST   | `/users/register`         | Register a new user.                            | No Auth             | `{ "username": "newuser", "email": "user@example.com", "password": "securepassword" }` | `{"id": 1, "username": "newuser", "email": "user@example.com"}` (201 Created) |
| POST   | `/users/login`            | Authenticate a user and receive a JWT.          | No Auth             | `{ "email": "user@example.com", "password": "securepassword" }` | `{"access_token": "jwt_token_string", "refresh_token": "refresh_token_string"}` (200 OK) |
| POST   | `/users/logout`           | Invalidate user's session/token (server-side if using refresh tokens and blacklisting). | User Token (JWT)    | `{ "refresh_token": "refresh_token_string" }` (optional) | `{"message": "Successfully logged out"}` (200 OK) |
| POST   | `/users/token/refresh`    | Obtain a new access token using a refresh token.  | No Auth (refresh token in body) | `{ "refresh_token": "refresh_token_string" }` | `{"access_token": "new_jwt_token_string"}` (200 OK) |
| GET    | `/users/me`               | Get the profile of the currently authenticated user. | User Token (JWT)    | N/A                                        | `{"id": 1, "username": "currentuser", "email": "current@example.com", ...}` (200 OK) |
| PUT    | `/users/me`               | Update the profile of the currently authenticated user. | User Token (JWT)    | `{ "first_name": "John", "last_name": "Doe" }` | Updated user profile (200 OK)               |
| DELETE | `/users/me`               | Delete the account of the currently authenticated user. | User Token (JWT)    | N/A                                        | No content (204 No Content)                  |

---

### Product Service Endpoints

| Method | Route                     | Description                                     | Authentication      | Request Body (Example)                     | Response (Success Example - 2xx)             |
| :----- | :------------------------ | :---------------------------------------------- | :------------------ | :----------------------------------------- | :------------------------------------------- |
| GET    | `/products`               | Get a list of all products (supports pagination, filtering). | No Auth             | N/A (Query params for filtering/pagination) | `[{"id": 1, "name": "Product A", ...}, {"id": 2, "name": "Product B", ...}]` (200 OK) |
| GET    | `/products/{product_id}`  | Get details of a specific product.              | No Auth             | N/A                                        | `{"id": 1, "name": "Product A", "description": "...", "price": 19.99}` (200 OK) |
| POST   | `/products`               | Create a new product (Admin/Staff only).        | User Token (JWT, Admin Role) | `{ "name": "New Product", "description": "...", "price": 29.99, "stock": 100 }` | New product object (201 Created)             |
| PUT    | `/products/{product_id}`  | Update an existing product (Admin/Staff only).  | User Token (JWT, Admin Role) | `{ "price": 25.99, "stock": 90 }`          | Updated product object (200 OK)              |
| DELETE | `/products/{product_id}`  | Delete a product (Admin/Staff only).            | User Token (JWT, Admin Role) | N/A                                        | No content (204 No Content)                  |
| GET    | `/categories`             | Get a list of all product categories.           | No Auth             | N/A                                        | `[{"id": 1, "name": "Electronics"}, ...]` (200 OK) |

---

### Order Service Endpoints

| Method | Route                     | Description                                     | Authentication      | Request Body (Example)                     | Response (Success Example - 2xx)             |
| :----- | :------------------------ | :---------------------------------------------- | :------------------ | :----------------------------------------- | :------------------------------------------- |
| POST   | `/orders`                 | Create a new order.                             | User Token (JWT)    | `{ "items": [{"product_id": 1, "quantity": 2}], "shipping_address_id": 5 }` | New order object with status (201 Created)   |
| GET    | `/orders`                 | Get a list of orders for the authenticated user. | User Token (JWT)    | N/A (Query params for filtering/pagination) | `[{"id": 101, "status": "pending", ...}, ...]` (200 OK) |
| GET    | `/orders/{order_id}`      | Get details of a specific order.                | User Token (JWT)    | N/A                                        | `{"id": 101, "status": "pending", "items": [...], ...}` (200 OK) |
| POST   | `/orders/{order_id}/payment`| Initiate payment for an order.                  | User Token (JWT)    | `{ "payment_method_token": "tok_xxxxxxxx" }` | Payment status details (200 OK)              |
| POST   | `/orders/webhook/payment` | Webhook endpoint for payment gateways to send updates (e.g., Stripe). | API Key (from Payment Gateway) or Signature Verification | Varies by payment provider                 | `{"status": "received"}` (200 OK)              |

---

### Other Potential Endpoints (Illustrative)

*   **GET `/api/evaluators`**:
    *   **Description:** Could be used to fetch a list of available evaluators if the system has a dynamic evaluator component (as hinted in previous sections).
    *   **Authentication:** User Token (JWT) or API Key, depending on sensitivity.
*   **POST `/api/test`**:
    *   **Description:** A generic test endpoint. Its purpose would need to be defined (e.g., testing a specific LLM functionality, running a diagnostic).
    *   **Authentication:** User Token (JWT) or API Key.
    *   **Request Body:** Depends on what is being tested. Could include parameters for an LLM, like `{"prompt": "Translate this", "target_language": "French"}`.
    *   **Response:** Result of the test.

---

**General API Conventions:**

*   **Protocol:** All communication is over HTTPS.
*   **Request/Response Format:** JSON is the standard format for request and response bodies.
*   **Error Handling:** Standard HTTP status codes are used to indicate success or failure. Error responses include a JSON body with more details (e.g., `{"error": "message", "details": {...}}`).
    *   `400 Bad Request`: Invalid request parameters or payload.
    *   `401 Unauthorized`: Missing or invalid authentication credentials.
    *   `403 Forbidden`: Authenticated user does not have permission to access the resource.
    *   `404 Not Found`: Resource not found.
    *   `500 Internal Server Error`: Unexpected server-side error.
*   **Rate Limiting:** Applied to prevent abuse, typically on a per-IP or per-user basis.

This list represents a core set of APIs. Actual implementations would have more endpoints, detailed request/response schemas, and potentially more granular permissions. Full API documentation is typically generated using tools like Swagger/OpenAPI and made available at an endpoint like `/api/docs/`.
