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
