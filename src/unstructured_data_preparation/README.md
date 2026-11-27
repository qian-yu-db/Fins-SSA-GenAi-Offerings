# Unstructured Data Preparation Pipeline

A Databricks Asset Bundle (DAB) that processes PDF documents and creates vector search indexes for RAG (Retrieval-Augmented Generation) applications.

## Overview

This pipeline automates the end-to-end preparation of unstructured PDF documents for AI applications:

1. **Setup & Validation** - Configures Unity Catalog resources and validates source PDFs exist
2. **Parse & Chunk** - Uses Databricks `ai_parse_document` to extract content from PDFs, chunking by page
3. **Vector Index Creation** - Creates a Delta Sync vector search index for semantic similarity search

### Key Features

- **AI-powered document parsing** using Databricks Foundation Models
- **Page-level chunking** with metadata preservation (document type, page number, etc.)
- **Delta Sync vector index** for real-time updates and RAG applications
- **Serverless compute** for cost-effective processing
- **Configurable variables** for catalog, schema, and processing options

## Project Structure

```
.
├── databricks.yml                          # Main bundle configuration with variables
├── resources/
│   └── pdf_processing_pipeline.job.yml     # Job workflow definition
├── src/
│   ├── 00_setup_and_validate.py            # Environment setup and PDF validation
│   ├── 01_parse_and_chunk_pdfs.py          # PDF parsing with ai_parse_document
│   └── 02_create_vector_index.py           # Vector search index creation
├── config/                                 # Environment-specific configurations
├── tests/                                  # Unit tests
└── run_workflow.sh                         # Deployment and execution script
```

## Usage

### 1. Validate Bundle
```bash
databricks bundle validate -t dev
```

### 2. Deploy Bundle
```bash
databricks bundle deploy -t dev
```

### 3. Run Workflow
```bash
./run_workflow.sh --target dev
```

Or with variable overrides:
```bash
./run_workflow.sh --target dev --var catalog=my_catalog --var schema=my_schema
```

### 4. Deploy to Production
```bash
databricks bundle deploy -t prod
./run_workflow.sh --target prod
```

## Customization

### Variables
Edit `databricks.yml` to modify default variable values.

### Tasks
Task definitions are in `resources/*.job.yml`. Modify to:
- Add/remove tasks
- Change dependencies
- Adjust parameters
- Configure compute settings

### Environments
Configure `dev` and `prod` targets in `databricks.yml`.

## Development

Notebooks are in `src/`. Test locally or in Databricks workspace before deploying the bundle.
