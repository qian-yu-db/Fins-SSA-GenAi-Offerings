# Databricks notebook source
# MAGIC %md
# MAGIC # Create Vector Search Index
# MAGIC
# MAGIC This notebook:
# MAGIC 1. Prepares the gold content table from parsed PDFs
# MAGIC 2. Creates a vector search index for similarity search
# MAGIC 3. Enables RAG capabilities on the insurance policy documents

# COMMAND ----------

# MAGIC %md
# MAGIC ## Install Required Packages

# COMMAND ----------

# MAGIC %pip install databricks-vectorsearch --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import Libraries and Setup

# COMMAND ----------

import json
import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from databricks.sdk import WorkspaceClient
from databricks.vector_search.client import VectorSearchClient

# Initialize Workspace Client
w = WorkspaceClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Parameters

# COMMAND ----------

# Setup widgets for parameters
dbutils.widgets.text("catalog", "fins_genai", "Catalog Name")
dbutils.widgets.text("schema", "call_center", "Schema Name")
dbutils.widgets.text("table_prefix", "insurance_policy", "Table Prefix")
dbutils.widgets.text("vs_endpoint", "one-env-shared-endpoint-10", "Vector Search Endpoint")
dbutils.widgets.text("embedding_model", "databricks-gte-large-en", "Embedding Model")
dbutils.widgets.text("rebuild_index", "false", "Rebuild Vector Index")

# Get widget values
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
table_prefix = dbutils.widgets.get("table_prefix")
vs_endpoint = dbutils.widgets.get("vs_endpoint")
embedding_model = dbutils.widgets.get("embedding_model")
rebuild_index = dbutils.widgets.get("rebuild_index").lower() == "true"

print(f"Configuration:")
print(f"  Catalog: {catalog}")
print(f"  Schema: {schema}")
print(f"  Table Prefix: {table_prefix}")
print(f"  Vector Search Endpoint: {vs_endpoint}")
print(f"  Embedding Model: {embedding_model}")
print(f"  Rebuild Index: {rebuild_index}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Initialize Vector Search Client

# COMMAND ----------

# Initialize Vector Search Client
client = VectorSearchClient(
    workspace_url=w.config.host,
    personal_access_token=w.config.token
)

print(f"Vector Search Client initialized")
print(f"Workspace URL: {w.config.host}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Table Names

# COMMAND ----------

# Set catalog and schema
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")

# Define table names
parsed_content_table = f"{catalog}.{schema}.{table_prefix}_parsed_content"
gold_content_table = f"{catalog}.{schema}.{table_prefix}_gold_content"
vs_index_name = f"{catalog}.{schema}.{table_prefix}_gold_content_vs_index"

print(f"Source Table: {parsed_content_table}")
print(f"Gold Table: {gold_content_table}")
print(f"Vector Index: {vs_index_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Clean Up Existing Index (if requested)

# COMMAND ----------

if rebuild_index:
    print("Cleaning up existing index and gold table...")

    # Drop gold table if exists
    spark.sql(f"DROP TABLE IF EXISTS {gold_content_table}")
    print(f"  Dropped table: {gold_content_table}")

    # Delete vector search index if exists
    try:
        index = client.get_index(
            endpoint_name=vs_endpoint,
            index_name=vs_index_name
        )
        client.delete_index(
            endpoint_name=vs_endpoint,
            name=vs_index_name
        )
        print(f"  Deleted vector index: {vs_index_name}")
        # Wait for deletion to complete
        time.sleep(5)
    except Exception as e:
        print(f"  Vector index does not exist or already deleted: {e}")
else:
    print("Skipping index cleanup (rebuild_index=false)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Gold Content Table
# MAGIC
# MAGIC Prepare the content for vector embedding with metadata

# COMMAND ----------

# Create gold content table with enhanced metadata
create_gold_sql = f"""
CREATE OR REPLACE TABLE {gold_content_table} AS
SELECT
  chunk_id,
  path,
  file_name,
  doc_name,
  doc_type,
  page_number,
  -- Main content for embedding
  page_content,
  -- Create a rich text representation with metadata for better search
  CONCAT(
    'Document: ', doc_name, '\\n',
    'Type: ', doc_type, '\\n',
    'Page: ', CAST(page_number AS STRING), '\\n\\n',
    page_content
  ) as embedding_text,
  -- Additional metadata
  content_length,
  num_elements,
  processing_timestamp,
  current_timestamp() as index_timestamp
FROM {parsed_content_table}
WHERE page_content IS NOT NULL
  AND trim(page_content) != ''
  AND content_length > 50  -- Filter out very short content
ORDER BY file_name, page_number
"""

print("Creating gold content table...")
spark.sql(create_gold_sql)

# Get statistics
gold_df = spark.table(gold_content_table)
total_chunks = gold_df.count()

print(f"\nGold table created:")
print(f"  Table: {gold_content_table}")
print(f"  Total chunks: {total_chunks}")

# Show sample
print("\nSample of gold content:")
gold_df.select(
    "chunk_id",
    "doc_name",
    "doc_type",
    "page_number",
    "content_length"
).show(10, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Enable Change Data Feed for Delta Sync

# COMMAND ----------

# Enable Change Data Feed for the gold table (required for vector search sync)
spark.sql(f"""
ALTER TABLE {gold_content_table}
SET TBLPROPERTIES (
  'delta.enableChangeDataFeed' = 'true',
  'delta.columnMapping.mode' = 'name'
)
""")

print(f"✓ Change Data Feed enabled for {gold_content_table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Vector Search Index

# COMMAND ----------

def wait_for_index_to_be_ready(vsc, endpoint_name, index_name, timeout_minutes=30):
    """
    Wait for a Vector Search index to become ready.
    """
    max_attempts = timeout_minutes * 6  # Check every 10 seconds

    for attempt in range(max_attempts):
        try:
            idx = vsc.get_index(endpoint_name=endpoint_name, index_name=index_name).describe()
            index_status = idx.get('status', idx.get('index_status', {}))
            status = index_status.get('detailed_state', index_status.get('status', 'UNKNOWN')).upper()

            if "ONLINE" in status or "READY" in status:
                print(f"✓ Index is ready: {status}")
                return True
            elif "FAILED" in status or "ERROR" in status:
                print(f"✗ Index failed: {status}")
                print(f"Details: {index_status}")
                return False
            else:
                if attempt % 12 == 0:  # Log every 2 minutes
                    print(f"  Waiting for index... Status: {status}")
                time.sleep(10)
        except Exception as e:
            if attempt % 12 == 0:
                print(f"  Waiting for index to be created... ({e})")
            time.sleep(10)

    print(f"✗ Timeout waiting for index after {timeout_minutes} minutes")
    return False

# COMMAND ----------

print(f"Creating vector search index: {vs_index_name}")
print(f"  Endpoint: {vs_endpoint}")
print(f"  Embedding Model: {embedding_model}")
print(f"  Source Table: {gold_content_table}")

try:
    # Create Delta Sync index
    index = client.create_delta_sync_index(
        endpoint_name=vs_endpoint,
        source_table_name=gold_content_table,
        index_name=vs_index_name,
        pipeline_type="TRIGGERED",  # Use TRIGGERED for manual sync control
        primary_key="chunk_id",
        embedding_source_column="embedding_text",  # Use the enriched text for embeddings
        embedding_model_endpoint_name=embedding_model
    )

    print("\n✓ Vector index creation initiated")
    print(f"  Index: {vs_index_name}")

    # Wait for index to be ready
    print("\nWaiting for index to become ready (this may take a few minutes)...")
    if wait_for_index_to_be_ready(client, vs_endpoint, vs_index_name):
        print("✓ Vector index is ready for use!")
    else:
        print("⚠️ Index may not be fully ready, check status manually")

except Exception as e:
    if "already exists" in str(e):
        print(f"ℹ️ Vector index already exists: {vs_index_name}")
        print("  Use rebuild_index=true to recreate it")
    else:
        print(f"✗ Error creating vector index: {e}")
        raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sync Index Data

# COMMAND ----------

try:
    # Trigger sync to ensure latest data is indexed
    print("Triggering index sync...")
    sync_response = client.get_index(
        endpoint_name=vs_endpoint,
        index_name=vs_index_name
    ).sync()

    print("✓ Index sync triggered")

    # Wait a moment for sync to start
    time.sleep(5)

    # Check sync status
    index_info = client.get_index(
        endpoint_name=vs_endpoint,
        index_name=vs_index_name
    ).describe()

    sync_status = index_info.get('delta_sync_index_spec', {}).get('pipeline_status', {})
    print(f"Sync status: {sync_status.get('status', 'UNKNOWN')}")

except Exception as e:
    print(f"Note: Could not trigger sync - {e}")
    print("This is normal for a new index that's still initializing")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Test Vector Search

# COMMAND ----------

# Test the vector search with a sample query
test_query = "What is covered under home insurance policy?"

print(f"Testing vector search with query: '{test_query}'")
print("-" * 80)

try:
    # Perform similarity search
    results = client.get_index(
        endpoint_name=vs_endpoint,
        index_name=vs_index_name
    ).similarity_search(
        query_text=test_query,
        columns=["chunk_id", "doc_name", "doc_type", "page_number", "page_content"],
        num_results=3
    )

    print(f"Found {len(results.get('result', {}).get('data_array', []))} results:\n")

    for i, result in enumerate(results.get('result', {}).get('data_array', []), 1):
        print(f"Result {i}:")
        print(f"  Document: {result[1]} ({result[2]})")
        print(f"  Page: {result[3]}")
        print(f"  Score: {results.get('result', {}).get('distance', [])[i-1] if i-1 < len(results.get('result', {}).get('distance', [])) else 'N/A'}")
        print(f"  Content preview: {result[4][:200]}...")
        print()

except Exception as e:
    print(f"⚠️ Could not test search - index may still be initializing: {e}")
    print("The index will be ready for queries once fully synchronized")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Index Information

# COMMAND ----------

# Get detailed index information
try:
    index_info = client.get_index(
        endpoint_name=vs_endpoint,
        index_name=vs_index_name
    ).describe()

    print("Vector Search Index Details:")
    print("-" * 80)
    print(f"Name: {index_info.get('name', 'N/A')}")
    print(f"Endpoint: {index_info.get('endpoint_name', 'N/A')}")
    print(f"Primary Key: {index_info.get('primary_key', 'N/A')}")
    print(f"Index Type: {index_info.get('index_type', 'N/A')}")

    delta_spec = index_info.get('delta_sync_index_spec', {})
    print(f"Source Table: {delta_spec.get('source_table', 'N/A')}")
    print(f"Embedding Column: {delta_spec.get('embedding_source_column', 'N/A')}")
    print(f"Pipeline Type: {delta_spec.get('pipeline_type', 'N/A')}")

    status = index_info.get('status', {})
    print(f"\nStatus: {status.get('detailed_state', status.get('status', 'N/A'))}")
    print(f"Ready: {status.get('ready', False)}")

except Exception as e:
    print(f"Could not retrieve index information: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

# Final summary
summary_data = {
    "status": "success",
    "catalog": catalog,
    "schema": schema,
    "gold_content_table": gold_content_table,
    "vs_index_name": vs_index_name,
    "vs_endpoint": vs_endpoint,
    "embedding_model": embedding_model,
    "total_chunks_indexed": total_chunks
}

print("=" * 80)
print("Vector Search Index Creation Complete!")
print("=" * 80)
print(f"✓ Gold content table: {gold_content_table}")
print(f"✓ Vector search index: {vs_index_name}")
print(f"✓ Endpoint: {vs_endpoint}")
print(f"✓ Total chunks indexed: {total_chunks}")
print("=" * 80)
print("The vector index is ready for RAG applications!")
print(f"\nUse this index in your applications:")
print(f"  Index Name: {vs_index_name}")
print(f"  Endpoint: {vs_endpoint}")

# Return success status
dbutils.notebook.exit(json.dumps(summary_data))