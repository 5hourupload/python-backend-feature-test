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
