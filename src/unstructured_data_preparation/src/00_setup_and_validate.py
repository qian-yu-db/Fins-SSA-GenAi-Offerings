# Databricks notebook source
# MAGIC %md
# MAGIC # Setup and Validate PDF Processing Environment
# MAGIC
# MAGIC This notebook:
# MAGIC 1. Sets up Unity Catalog volumes and schemas
# MAGIC 2. Validates PDF documents exist in the UC volume
# MAGIC 3. Creates necessary tables if they don't exist

# COMMAND ----------

# MAGIC %md
# MAGIC ## Import Libraries and Setup

# COMMAND ----------

import os
import sys
import json
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import *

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
dbutils.widgets.text("reset_all_data", "false", "Reset All Data")

# Get widget values
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume = dbutils.widgets.get("volume")
volume_subpath = dbutils.widgets.get("volume_subpath")
table_prefix = dbutils.widgets.get("table_prefix")
reset_all_data = dbutils.widgets.get("reset_all_data").lower() == "true"

print(f"Configuration:")
print(f"  Catalog: {catalog}")
print(f"  Schema: {schema}")
print(f"  Volume: {volume}")
print(f"  Volume Subpath: {volume_subpath}")
print(f"  Table Prefix: {table_prefix}")
print(f"  Reset All Data: {reset_all_data}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup Unity Catalog

# COMMAND ----------

# Set catalog and schema
spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema}")
spark.sql(f"USE SCHEMA {schema}")

# Create volume if it doesn't exist
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{volume}")

# Define volume paths
volume_base_path = f"/Volumes/{catalog}/{schema}/{volume}"
pdf_source_path = f"{volume_base_path}/{volume_subpath}"

print(f"Volume Base Path: {volume_base_path}")
print(f"PDF Source Path: {pdf_source_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Clean Up Existing Data (if requested)

# COMMAND ----------

if reset_all_data:
    print("Cleaning up existing data...")

    # Drop existing tables
    tables_to_drop = [
        f"{table_prefix}_raw_files",
        f"{table_prefix}_parsed_content",
        f"{table_prefix}_gold_content"
    ]

    for table_name in tables_to_drop:
        try:
            spark.sql(f"DROP TABLE IF EXISTS {catalog}.{schema}.{table_name}")
            print(f"  Dropped table: {catalog}.{schema}.{table_name}")
        except Exception as e:
            print(f"  Warning: Could not drop table {table_name}: {e}")

    # Delete vector search index (will be handled in notebook 02)
    print("Note: Vector search index cleanup will be handled in the vector index creation notebook")
else:
    print("Skipping data cleanup (reset_all_data=false)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Validate PDF Documents Exist

# COMMAND ----------

# Check if PDFs exist in the volume
try:
    pdf_files = dbutils.fs.ls(pdf_source_path)
    pdf_count = len([f for f in pdf_files if f.path.endswith('.pdf')])

    print(f"Found {pdf_count} PDF files in {pdf_source_path}:")
    for file in pdf_files:
        if file.path.endswith('.pdf'):
            print(f"  - {file.name} ({file.size} bytes)")

    if pdf_count == 0:
        raise Exception(f"No PDF files found in {pdf_source_path}")

except Exception as e:
    print(f"Error accessing PDFs: {e}")
    print(f"Please ensure PDFs are uploaded to: {pdf_source_path}")
    raise

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Pipeline Configuration Table

# COMMAND ----------

# Create a configuration table to store pipeline metadata
config_data = [(
    catalog,
    schema,
    volume,
    volume_subpath,
    table_prefix,
    pdf_source_path,
    pdf_count
)]

config_schema = """
    catalog STRING,
    schema STRING,
    volume STRING,
    volume_subpath STRING,
    table_prefix STRING,
    pdf_source_path STRING,
    pdf_count INT
"""

config_df = spark.createDataFrame(config_data, schema=config_schema)
config_df.write.mode("overwrite").saveAsTable(f"{catalog}.{schema}.{table_prefix}_pipeline_config")

print(f"Created pipeline configuration table: {catalog}.{schema}.{table_prefix}_pipeline_config")
display(config_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary

# COMMAND ----------

print("=" * 80)
print("Setup and Validation Complete!")
print("=" * 80)
print(f"✓ Catalog '{catalog}' and schema '{schema}' are ready")
print(f"✓ Volume '{volume}' exists at: {volume_base_path}")
print(f"✓ Found {pdf_count} PDF documents to process")
print(f"✓ Pipeline configuration saved to: {catalog}.{schema}.{table_prefix}_pipeline_config")
print("=" * 80)
print("Ready for next step: Parse and chunk PDFs")

# COMMAND ----------

# Return success status
dbutils.notebook.exit(json.dumps({
    "status": "success",
    "catalog": catalog,
    "schema": schema,
    "pdf_count": pdf_count,
    "pdf_source_path": pdf_source_path
}))