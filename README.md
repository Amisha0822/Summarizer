# Serverless Document Summarization API

A production-ready Azure Functions project for abstractive document summarization using a fine-tuned BART model.

## Overview

This project implements a serverless API endpoint `POST /api/Summarize` that accepts long text documents and returns concise abstractive summaries. It is designed for the **Azure Functions Flex Consumption** plan and utilizes Python 3.10.

### Key Features

*   **Serverless Architecture**: Built on Azure Functions v4.
*   **Cost-Efficient Model Serving**:
    *   **Cold Start Optimization**: Downloads model artifacts from Azure Blob Storage only once per instance.
    *   **In-Memory Caching**: Caches the model and tokenizer globally to speed up subsequent requests.
*   **Robust Inference**:
    *   Uses `torch.no_grad()` for memory efficiency.
    *   Implements input validation (max 600 words) and error handling.
*   **Production Standards**: Clean folder structure, strict separation of concerns, and stable dependencies.

## Project Structure

```text
summarizer-api/
├── host.json              # Azure Functions host configuration
├── requirements.txt       # Python dependencies (torch, transformers, etc.)
├── Summarize/             # The Function
│   ├── function.json      # Trigger configuration (HTTP Anonymous)
│   └── __init__.py        # Inference logic & Model caching
└── README.md              # Project documentation
```

## Setup & Deployment

### Prerequisites

*   Azure Functions Core Tools
*   Python 3.10
*   Azure Storage Account (containing the model artifacts in a container named `model`)

### Environment Variables

The function requires the following environment variable to access the model:

*   `AZURE_STORAGE_CONNECTION_STRING`: Connection string to your Azure Blob Storage.

### Local Development

1.  Clone the repository and navigate to the project:
    ```bash
    cd summarizer-api
    ```
2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3.  Run the function locally:
    ```bash
    func start
    ```

### Deployment

Deploy to Azure using the Azure Functions Core Tools:

```bash
func azure functionapp publish <YOUR_FUNCTION_APP_NAME> --python --build remote
```

## API Usage

**Endpoint**: `POST /api/Summarize`

**Request Body**:
```json
{
  "text": "The full text of the document you want to summarize..."
}
```

**Response**:
```json
{
  "summary": " The generated abstractive summary..."
}
```
