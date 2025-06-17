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
