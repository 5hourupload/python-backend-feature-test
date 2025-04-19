# LLM Assessment API Server

Repository: https://github.com/SamH135/LLM-Assessment-API-Server

## Overview

This API server provides a secure backend for the LLM Assessment Framework, handling user authentication, test result storage, and data visualization. It uses a RESTful architecture with Express.js and connects to a PostgreSQL database for persistent storage of test results and user data.

### Key Features

- **User Management**: Secure registration, authentication, and profile management
- **Test Results Storage**: Store and retrieve LLM testing outcomes with detailed metadata
- **Performance Tracking**: Monitor LLM model performance over time
- **Security**: JWT-based authentication and bcrypt password hashing
- **API Endpoints**: RESTful endpoints for all framework operations

## Initial Project Setup

Download PG Admin or host a PostgreSQL database online. 

The `.env` file that you need to create in the root directory will depend on 
your own database setup.

1. Clone the LLM Assessment API Server directory from GitHub

    Project directory structure should look like this:
    ```
    LLM Assessment API Server/
    ├── node_modules/        # appears after you run the install commands
    ├── controllers/
    │   └── authController.js
    ├── middleware/
    │   └── auth.js
    ├── routes/
    │   └── authRoutes.js
    ├── .env
    ├── .gitignore
    ├── app.js
    ├── db.js
    └── package.json
    ```

2. Dependencies:
 
    **Core dependencies:**
    - express: Web framework for Node.js
    - pg: PostgreSQL client for Node.js
    - bcryptjs: Library for hashing passwords
    - jsonwebtoken: JWT implementation for authentication
    - dotenv: Loads environment variables from .env file
    - cors: Enables Cross-Origin Resource Sharing

    **Development dependency:**
    - nodemon: Automatically restarts the server during development 


3. Install dependencies:

    Run the following npm command in the project directory terminal:
    ```bash
    npm install
    ```

    If you DON'T have the package.json file, set up the project using these commands:
    ```bash
    # Initialize a new Node.js project
    npm init -y

    # Install required production dependencies
    npm install express pg bcryptjs jsonwebtoken dotenv cors

    # Install development dependencies
    npm install --save-dev nodemon
    ```

    Then add the following to your package.json scripts section:
    ```json
    {
      "scripts": {
        "start": "node app.js",
        "dev": "nodemon app.js"
      }
    }
    ```

4. Run the server:
    ```bash
    npm start
    ```
    You should see "Connected to Database" if you have the PostgreSQL database set up correctly.

## Database Setup

### Local Setup

1. Install PostgreSQL and PG Admin (or another PostgreSQL client)
2. Create a new database named `LLM_Testing`
3. Run the SQL script in `schema.sql` to create the necessary tables:
   ```bash
   psql -U postgres -d LLM_Testing -f schema.sql
   ```

### Environment Configuration

Create a `.env` file in the root directory with the following variables:

```
PORT=5000

# Database Configuration
POSTGRES_HOSTNAME=localhost
POSTGRES_SERVER_PORT=5432
POSTGRES_USERNAME=postgres
POSTGRES_PASSWORD=your_password
POSTGRES_DATABASE=LLM_Testing

# Security
JWT_SECRET=your_secure_random_string
```

For production, you should use a strong, randomly generated JWT secret.

### Future Development

Future development will include an online database hosted on Render.com for easier collaboration and centralized data storage.

## API Endpoints

### Authentication

- `POST /api/auth/register` - Register a new user
  - Required fields: `username`, `password`, `fullName`
  - Returns: User object and JWT token

- `POST /api/auth/login` - Authenticate a user
  - Required fields: `username`, `password`
  - Returns: User object and JWT token

- `GET /api/auth/profile` - Get user profile (requires authentication)
  - Returns: User profile information

- `PUT /api/auth/profile` - Update user profile (requires authentication)
  - Updateable fields: `fullName`
  - Returns: Updated user object

- `PUT /api/auth/change-password` - Change user password (requires authentication)
  - Required fields: `currentPassword`, `newPassword`
  - Returns: Success message

### Test Results

- `POST /api/test-results` - Save a new test result (requires authentication)
  - Required fields: `model_name`, `test_name`, `score`, `result`, `metadata`
  - Returns: Created test result object

- `GET /api/test-results` - Get all test results for the authenticated user
  - Optional query parameters: `model_name`, `test_name`, `date_from`, `date_to`
  - Returns: Array of test result objects

- `GET /api/test-results/:id` - Get a specific test result
  - Returns: Test result object

- `GET /api/test-results/historical` - Get historical test results for comparison
  - Required query parameters: `prompt`, `modelName`, `testName`
  - Returns: Array of historical test results with the same prompt and model

## Deployment

### Local Deployment

```bash
# Development mode with auto-reload
npm run dev

# Production mode
npm start
```

### Render.com Deployment

This project is configured for easy deployment on Render.com:

1. Create a new Web Service on Render
2. Connect to your GitHub repository
3. Set the build command: `npm install`
4. Set the start command: `node app.js`
5. Add environment variables from your `.env` file
6. Create a PostgreSQL database on Render and update the environment variables

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Ownership

This project is proprietary software, architected by Sam Heidler, and owned by Secure IVAI. 

All rights reserved.
© 2025 Secure IVAI. Unauthorized use, reproduction, or distribution of this software or any portion of it may result in severe civil and criminal penalties, and will be prosecuted to the maximum extent possible under the law.