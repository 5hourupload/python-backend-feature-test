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
