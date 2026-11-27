# Databricks notebook source
# MAGIC %md
# MAGIC # Parse and Chunk PDF Documents
# MAGIC
# MAGIC This notebook:
# MAGIC 1. Reads PDF documents from Unity Catalog volume
# MAGIC 2. Uses `ai_parse_document` to extract content
# MAGIC 3. Chunks content by page
# MAGIC 4. Saves parsed content to Delta tables

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import Libraries and Setup

# COMMAND ----------

import json
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Parameters

# COMMAND ----------

# Setup widgets for parameters
dbutils.widgets.text("catalog", "fins_genai", "Catalog Name")
dbutils.widgets.text("schema", "call_center", "Schema Name")
dbutils.widgets.text("volume", "datasets", "Volume Name")
dbutils.widgets.text("volume_subpath", "insurance_policy_pdf", "Volume Subpath")
dbutils.widgets.text("table_prefix", "insurance_policy", "Table Prefix")

# Get widget values
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume = dbutils.widgets.get("volume")
volume_subpath = dbutils.widgets.get("volume_subpath")
table_prefix = dbutils.widgets.get("table_prefix")

print(f"Configuration:")
print(f"  Catalog: {catalog}")
print(f"  Schema: {schema}")
print(f"  Volume: {volume}")
print(f"  Volume Subpath: {volume_subpath}")
print(f"  Table Prefix: {table_prefix}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Paths and Tables

# COMMAND ----------

# Set catalog and schema
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"USE SCHEMA {schema}")

# Define paths
volume_base_path = f"/Volumes/{catalog}/{schema}/{volume}"
pdf_source_path = f"{volume_base_path}/{volume_subpath}"

# Define table names
raw_files_table = f"{catalog}.{schema}.{table_prefix}_raw_files"
parsed_content_table = f"{catalog}.{schema}.{table_prefix}_parsed_content"

print(f"PDF Source Path: {pdf_source_path}")
print(f"Raw Files Table: {raw_files_table}")
print(f"Parsed Content Table: {parsed_content_table}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## List PDF Files to Process

# COMMAND ----------

# List PDF files
pdf_files = dbutils.fs.ls(pdf_source_path)
pdf_list = [f for f in pdf_files if f.path.endswith('.pdf')]
num_pdfs = len(pdf_list)

print(f"Found {num_pdfs} PDF files to process:")
for pdf in pdf_list:
    print(f"  - {pdf.name} ({pdf.size:,} bytes)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Parse PDFs using ai_parse_document Function
# MAGIC
# MAGIC Using the Databricks Foundation Model AI function to parse document content

# COMMAND ----------

# Determine optimal partition count (max 25 for performance)
# Use Python's built-in min function explicitly
import builtins
partition_count = builtins.min(num_pdfs, 25)
print(f"Using {partition_count} partitions for processing")

# COMMAND ----------

# Parse PDFs and create raw files table
parse_sql = f"""
CREATE OR REPLACE TABLE {raw_files_table} AS
WITH pdf_files AS (
  SELECT
    path,
    content,
    regexp_extract(path, r'([^/]+)$', 1) as file_name,
    regexp_replace(regexp_extract(path, r'([^/]+)$', 1), r'\\.pdf$', '') as doc_name
  FROM
    READ_FILES(
      '{pdf_source_path}/*.pdf',
      format => 'binaryFile'
    )
  ORDER BY path ASC
),
repartitioned_files AS (
  SELECT *
  FROM pdf_files
  -- Force Spark to split into partitions for parallel processing
  DISTRIBUTE BY crc32(path) % INT({partition_count})
)
SELECT
  path,
  file_name,
  doc_name,
  -- Determine document type from filename
  CASE
    WHEN LOWER(file_name) LIKE '%auto%' THEN 'Auto Policy'
    WHEN LOWER(file_name) LIKE '%home%' OR LOWER(file_name) LIKE '%ho3%' THEN 'Home Policy'
    ELSE 'Insurance Policy'
  END as doc_type,
  current_timestamp() as processing_timestamp,
  -- Parse document with AI function
  ai_parse_document(
    content,
    map(
      'version', '2.0',
      'descriptionElementTypes', '*',
      'imageOutputPath', '/Volumes/{catalog}/{schema}/{volume}/images/'
    )
  ) as parsed
FROM repartitioned_files
"""

print("Parsing PDF documents...")
spark.sql(parse_sql)

# Show sample of parsed data
print("\nSample of parsed documents:")
spark.table(raw_files_table).select("file_name", "doc_type", "processing_timestamp").show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Extract and Chunk Content by Page

# COMMAND ----------

# Create parsed content table chunked by page
content_sql = f"""
CREATE OR REPLACE TABLE {parsed_content_table} AS
WITH parsed_elements AS (
  SELECT
    path,
    file_name,
    doc_name,
    doc_type,
    processing_timestamp,
    cast(element:id as INT) as element_id,
    cast(element:type as STRING) as element_type,
    cast(element:bbox[0]:page_id as INT) as page_id,
    CASE
      WHEN cast(element:type as STRING) = 'figure' THEN cast(element:description as STRING)
      ELSE cast(element:content as STRING)
    END as content,
    cast(element:description as STRING) as description
  FROM (
    SELECT
      path,
      file_name,
      doc_name,
      doc_type,
      processing_timestamp,
      posexplode(try_cast(parsed:document:elements AS ARRAY<VARIANT>)) AS (idx, element)
    FROM {raw_files_table}
    WHERE
      parsed:document:elements IS NOT NULL
      AND CAST(parsed:error_status AS STRING) IS NULL
  )
),
page_grouped AS (
  SELECT
    path,
    file_name,
    doc_name,
    doc_type,
    processing_timestamp,
    page_id,
    collect_list(
      STRUCT(
        element_id,
        element_type,
        content,
        description
      )
    ) as page_elements,
    concat_ws('\\n\\n', collect_list(content)) AS page_content
  FROM (
    SELECT *
    FROM parsed_elements
    WHERE content IS NOT NULL AND trim(content) != ''
    ORDER BY file_name, page_id, element_id
  )
  GROUP BY path, file_name, doc_name, doc_type, processing_timestamp, page_id
)
SELECT
  md5(concat(file_name, ':', cast(page_id as string))) as chunk_id,
  path,
  file_name,
  doc_name,
  doc_type,
  processing_timestamp,
  page_id,
  page_id + 1 as page_number, -- Human-readable page number (1-indexed)
  page_content,
  length(page_content) as content_length,
  size(page_elements) as num_elements,
  page_elements
FROM page_grouped
WHERE page_content IS NOT NULL AND trim(page_content) != ''
"""

print("Creating page-chunked content table...")
spark.sql(content_sql)

# Show statistics
stats_df = spark.table(parsed_content_table)
total_chunks = stats_df.count()
avg_content_length = stats_df.select(avg("content_length")).collect()[0][0]

print(f"\nContent extraction complete:")
print(f"  Total chunks (pages): {total_chunks}")
print(f"  Average content length: {avg_content_length:.0f} characters")

# Show sample of chunked content
print("\nSample of chunked content:")
spark.table(parsed_content_table).select(
    "file_name",
    "doc_type",
    "page_number",
    "content_length",
    "num_elements"
).orderBy("file_name", "page_number").show(20, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validate Parsing Results

# COMMAND ----------

# Check for parsing errors
error_check_sql = f"""
SELECT
  file_name,
  CAST(parsed:error_status AS STRING) as error_status,
  CAST(parsed:error_message AS STRING) as error_message
FROM {raw_files_table}
WHERE CAST(parsed:error_status AS STRING) IS NOT NULL
"""

errors_df = spark.sql(error_check_sql)
error_count = errors_df.count()

if error_count > 0:
    print(f"⚠️ Warning: {error_count} files had parsing errors:")
    errors_df.show(truncate=False)
else:
    print("✓ All PDF files parsed successfully!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Generate Content Statistics

# COMMAND ----------

# Generate statistics by document
stats_sql = f"""
SELECT
  file_name,
  doc_type,
  COUNT(DISTINCT page_id) as num_pages,
  SUM(content_length) as total_content_length,
  AVG(content_length) as avg_page_length,
  MIN(content_length) as min_page_length,
  MAX(content_length) as max_page_length,
  SUM(num_elements) as total_elements
FROM {parsed_content_table}
GROUP BY file_name, doc_type
ORDER BY file_name
"""

print("Document Statistics:")
spark.sql(stats_sql).show(truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

# Final summary
summary_data = {
    "status": "success",
    "catalog": catalog,
    "schema": schema,
    "raw_files_table": raw_files_table,
    "parsed_content_table": parsed_content_table,
    "total_documents": num_pdfs,
    "total_chunks": total_chunks,
    "avg_content_length": float(avg_content_length)
}

print("=" * 80)
print("PDF Parsing and Chunking Complete!")
print("=" * 80)
print(f"✓ Processed {num_pdfs} PDF documents")
print(f"✓ Created {total_chunks} page chunks")
print(f"✓ Raw files saved to: {raw_files_table}")
print(f"✓ Parsed content saved to: {parsed_content_table}")
print("=" * 80)
print("Ready for next step: Create vector search index")

# Return success status
dbutils.notebook.exit(json.dumps(summary_data))