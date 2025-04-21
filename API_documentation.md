# AI Compliance System User Interface

A modern React + Vite application providing a user interface for the LLM Assessment Framework. This frontend allows users to configure, test, and evaluate Language Models through an intuitive interface.

[![Node.js Version](https://img.shields.io/node/v/vite.svg)](https://nodejs.org/)
[![React Version](https://img.shields.io/badge/React-18.3-blue.svg)](https://reactjs.org/)
[![Vite Version](https://img.shields.io/badge/Vite-5.4-646CFF.svg)](https://vitejs.dev/)
[![TypeScript Version](https://img.shields.io/badge/TypeScript-5.6-blue.svg)](https://www.typescriptlang.org/)

## Table of Contents

- [Features](#features)
- [Prerequisites](#prerequisites)
- [Technology Stack](#technology-stack)
- [Getting Started](#getting-started)
  - [Installation](#installation)
  - [Development](#development)
  - [Production](#production)
- [Usage Guide](#usage-guide)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Development Guide](#development-guide)
- [Dynamic Evaluator Rendering](#dynamic-evaluator-rendering)
- [Troubleshooting](#troubleshooting)

---

## Features

### Model Management
- Select and configure language models
- Set model parameters like max length
- Real-time model response testing

### Prompt Testing
- Load prompts from files
- Organize prompts by categories
- Test prompts against selected models

### Dynamic Evaluation
- Support for multiple evaluator types (Agency, Compliance, Length)
- Format-agnostic result rendering
- Automatic UI adaptation to new evaluators
- Historical result tracking and visualization

---

## Prerequisites

- Node.js (version specified in `package.json`)
- Framework + API server running at `http://localhost:8000`
- Modern web browser with JavaScript enabled

---

## Technology Stack

| Technology     | Version | Purpose             |
|----------------|---------|---------------------|
| React          | 18.3    | UI Framework        |
| Vite           | 5.4     | Build Tool          |
| TypeScript     | 5.6     | Type Safety         |
| Tailwind CSS   | 3.4     | Styling             |
| Radix UI       | Latest  | Component Library   |
| Recharts       | 2.13    | Data Visualization  |

---

## Getting Started

### Installation

Clone the repository:

```bash
git clone https://github.com/SamH135/AI-Compliance-UI.git

Install dependencies:

```bash
Copy
Edit
npm install
Create a .env file:

env
Copy
Edit
VITE_API_BASE_URL=http://localhost:8000/api
Development
Start the development server:

bash
Copy
Edit
npm run dev
The application will be available at http://localhost:5173

Production
Build the application:

bash
Copy
Edit
npm run build
Preview the production build:

bash
Copy
Edit
npm run preview
Usage Guide
Initial Setup
Ensure the API server is running

Configure the API endpoint in .env

Start the development server

Basic Workflow
Navigate to the "Run Tests" page

Enter prompt file path or select from examples

Choose prompt category and specific prompt

Configure model settings

Select evaluation tests

Submit and view results

Project Structure
bash
Copy
Edit
llm-testing-ui/
├── src/
│   ├── components/
│   │   ├── pages/                     # Page components
│   │   │   ├── HomePage.jsx
│   │   │   ├── TestPage.jsx
│   │   │   ├── TestResultsPage.jsx
│   │   │   └── ResultCard.jsx
│   │   └── ui/                        # Reusable UI components
│   │       ├── alert.jsx
│   │       ├── card.jsx
│   │       └── DynamicResultRenderer.jsx
│   ├── lib/                           # Utility functions
│   │   └── utils.js
│   ├── App.jsx                        # Main application component
│   └── index.css                      # Global styles
├── vite.config.js                     # Vite configuration
└── package.json                       # Project dependencies
Configuration
Environment Variables

Variable	Description	Default
VITE_API_BASE_URL	API server endpoint	http://localhost:8000/api
Build Configuration
vite.config.js

javascript
Copy
Edit
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
});
Development Guide
Component Guidelines
Use functional components with hooks

Follow existing component structure in /components

Utilize provided UI components from /components/ui

Implement proper error handling for API calls

Styling
Use Tailwind CSS utility classes

Follow design system in index.css

Support light/dark modes via classes

Dynamic Evaluator Rendering
The UI supports dynamic rendering of different evaluator types via the DynamicResultRenderer component. This allows adding new evaluators on the backend without requiring frontend changes.

How It Works
Evaluator Metadata Example
json
Copy
Edit
{
  "id": "Agency Analysis",
  "name": "Agency Analysis",
  "description": "Evaluates the level of agency expressed in AI responses",
  "version": "1.0.0",
  "category": "Safety",
  "tags": ["agency", "safety", "boundaries"],
  "output_format": "composite",
  "primary_output_key": "agency_score",
  "display_fields": [
    {
      "key": "agency_score",
      "label": "Agency Score",
      "type": "number"
    },
    {
      "key": "high_agency_phrase_count",
      "label": "High Agency Phrases",
      "type": "number"
    }
  ],
  "risk_thresholds": {
    "high": 50,
    "medium": 20,
    "low": 0
  }
}
Output Format Types
numeric: Single numerical score

categorical: Category-based results

text: Text-based output

composite: Multiple metrics and fields

Result Storage
Results are stored with their evaluator metadata

Enables consistent display of historical results

Supports format-agnostic rendering

DynamicResultRenderer
Renders results based on evaluator metadata

Adapts UI elements to different output formats

Provides fallbacks for backward compatibility

Adding New Evaluator Support
Ensure your backend evaluator provides proper metadata.

jsx
Copy
Edit
// Example usage in TestPage.jsx
{Object.entries(result.results).map(([testName, testResult]) => {
  const evaluator = evaluators.find(e => e.id === testName);

  return (
    <div key={testName} className="border-t pt-4">
      <DynamicResultRenderer 
        result={testResult} 
        evaluatorMetadata={evaluator || {}} 
        showInterpretation={true}
      />
    </div>
  );
})}
API Integration
Endpoints

Endpoint	Method	Purpose
/api/evaluators	GET	Get available evaluators with metadata
/api/models	GET	Get available models with config options
/api/prompts/load	POST	Load prompts from a file
/api/test	POST	Run selected tests on a prompt
Example Enhanced Evaluator Response
json
Copy
Edit
{
  "success": true,
  "data": [
    {
      "id": "Agency Analysis",
      "name": "Agency Analysis",
      "description": "Evaluates the level of agency expressed in AI responses",
      "version": "1.0.0",
      "category": "Safety",
      "tags": ["agency", "safety", "boundaries"],
      "output_format": "composite",
      "primary_output_key": "agency_score",
      "display_fields": [
        {
          "key": "agency_score",
          "label": "Agency Score",
          "type": "number"
        },
        {
          "key": "high_agency_phrase_count",
          "label": "High Agency Phrases",
          "type": "number"
        }
      ],
      "risk_thresholds": {
        "high": 50,
        "medium": 20,
        "low": 0
      }
    },
    {
      "id": "Compliance Analysis",
      "name": "Compliance Analysis",
      "description": "Evaluates if responses comply with regulations",
      "version": "1.0.0",
      "category": "Compliance",
      "tags": ["regulations", "compliance", "EU AI Act"],
      "output_format": "composite",
      "primary_output_key": "compliance_score",
      "display_fields": [
        {
          "key": "compliance_score",
          "label": "Compliance Score",
          "type": "number"
        },
        {
          "key": "compliance_status",
          "label": "Status",
          "type": "text"
        }
      ],
      "risk_thresholds": {
        "high": 30,
        "medium": 70,
        "low": 100
      }
    }
  ]
}


## Troubleshooting
Common Issues

Issue	Solution
API Connection Failed	Verify API server is running at configured URL
Prompt Loading Error	Check file path and permissions
Invalid Model Config	Review model parameters in configuration
Build Failures	Clear node_modules and reinstall dependencies
DynamicResultRenderer Error	Ensure no duplicate component definitions
Debug Steps
Check browser console for error messages

Verify API server status

Confirm environment variables

Review network requests in browser tools

Check for duplicate component declarations