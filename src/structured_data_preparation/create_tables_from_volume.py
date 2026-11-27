# Databricks notebook source
# MAGIC %md
# MAGIC # Create Tables from UC Volume Data
# MAGIC
# MAGIC This notebook creates Unity Catalog tables from parquet and JSON files stored in the UC volume.
# MAGIC
# MAGIC ## Tables Created
# MAGIC - `call_transcripts` - Call transcript data with customer and operator linkage
# MAGIC - `customers` - Customer demographics
# MAGIC - `auto_policies` - Auto insurance policies
# MAGIC - `home_policies` - Home insurance policies
# MAGIC - `operators` - Call center operator data
# MAGIC - `operation_guidelines` - Call center operation guidelines

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

# Configuration
CATALOG = "fins_genai"
SCHEMA = "call_center"
VOLUME = "datasets"

# Volume base path
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

# Table definitions: (table_name, source_path, file_format)
TABLE_DEFINITIONS = [
    ("call_transcripts", f"{VOLUME_PATH}/call_transcripts/transcripts_with_linkage.parquet", "parquet"),
    ("customers", f"{VOLUME_PATH}/customer_demographics/customers.parquet", "parquet"),
    ("auto_policies", f"{VOLUME_PATH}/customer_insurance_policies/auto_policies.parquet", "parquet"),
    ("home_policies", f"{VOLUME_PATH}/customer_insurance_policies/home_policies.parquet", "parquet"),
    ("operators", f"{VOLUME_PATH}/operators/operators.parquet", "parquet"),
    ("operation_guidelines", f"{VOLUME_PATH}/operation_guidelines/", "json"),
]

print(f"Catalog: {CATALOG}")
print(f"Schema: {SCHEMA}")
print(f"Volume Path: {VOLUME_PATH}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Set Catalog and Schema

# COMMAND ----------

spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE SCHEMA {SCHEMA}")

print(f"Using: {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create Tables

# COMMAND ----------

def create_table_from_file(table_name: str, source_path: str, file_format: str, overwrite: bool = True):
    """
    Create a Unity Catalog table from a file in the volume.

    Args:
        table_name: Name of the table to create
        source_path: Path to the source file in the volume
        file_format: File format ('parquet' or 'json')
        overwrite: Whether to overwrite existing table
    """
    full_table_name = f"{CATALOG}.{SCHEMA}.{table_name}"

    print(f"\n{'='*60}")
    print(f"Creating table: {full_table_name}")
    print(f"Source: {source_path}")
    print(f"Format: {file_format}")
    print(f"{'='*60}")

    # Read the data
    if file_format == "parquet":
        df = spark.read.parquet(source_path)
    elif file_format == "json":
        df = spark.read.json(source_path)
    else:
        raise ValueError(f"Unsupported format: {file_format}")

    # Show schema and row count
    print(f"\nSchema:")
    df.printSchema()
    row_count = df.count()
    print(f"Row count: {row_count}")

    # Write as managed table
    if overwrite:
        df.write.mode("overwrite").saveAsTable(full_table_name)
    else:
        df.write.saveAsTable(full_table_name)

    print(f"\n✓ Table {full_table_name} created successfully with {row_count} rows")

    return df

# COMMAND ----------

# Create all tables
created_tables = {}

for table_name, source_path, file_format in TABLE_DEFINITIONS:
    created_tables[table_name] = create_table_from_file(
        table_name=table_name,
        source_path=source_path,
        file_format=file_format,
        overwrite=True
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification

# COMMAND ----------

print("=" * 60)
print("TABLE CREATION SUMMARY")
print("=" * 60)

for table_name, _, _ in TABLE_DEFINITIONS:
    full_table_name = f"{CATALOG}.{SCHEMA}.{table_name}"
    count = spark.table(full_table_name).count()
    print(f"  {full_table_name}: {count} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Sample Queries

# COMMAND ----------

# MAGIC %md
# MAGIC ### Join Example: Transcripts with Customer and Operator Info

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     t.transcript_id,
# MAGIC     t.customer_name,
# MAGIC     c.email as customer_email,
# MAGIC     c.phone_number as customer_phone,
# MAGIC     t.agent_name,
# MAGIC     o.experience_level as operator_experience,
# MAGIC     o.primary_department as operator_department,
# MAGIC     t.problem_category,
# MAGIC     t.resolution_status,
# MAGIC     t.call_duration_minutes
# MAGIC FROM call_transcripts t
# MAGIC JOIN customers c ON t.CUST_ID = c.CUST_ID
# MAGIC JOIN operators o ON t.OPERATOR_ID = o.OPERATOR_ID
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ### Join Example: Transcripts with Policy Info

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     t.transcript_id,
# MAGIC     t.customer_name,
# MAGIC     t.policy_number,
# MAGIC     COALESCE(ap.POLICYTYPE, hp.POLICYTYPE) as policy_type,
# MAGIC     COALESCE(ap.premium, hp.premium) as premium,
# MAGIC     t.problem_category,
# MAGIC     t.resolution_status
# MAGIC FROM call_transcripts t
# MAGIC LEFT JOIN auto_policies ap ON t.policy_number = ap.policy_number
# MAGIC LEFT JOIN home_policies hp ON t.policy_number = hp.policy_number
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %md
# MAGIC ### Operator Performance Summary

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     o.agent_name,
# MAGIC     o.experience_level,
# MAGIC     o.primary_department,
# MAGIC     COUNT(t.transcript_id) as total_calls,
# MAGIC     ROUND(AVG(t.call_duration_minutes), 1) as avg_call_duration,
# MAGIC     SUM(CASE WHEN t.resolution_status = 'resolved' THEN 1 ELSE 0 END) as resolved_calls,
# MAGIC     ROUND(SUM(CASE WHEN t.resolution_status = 'resolved' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as resolution_rate_pct
# MAGIC FROM operators o
# MAGIC LEFT JOIN call_transcripts t ON o.OPERATOR_ID = t.OPERATOR_ID
# MAGIC GROUP BY o.agent_name, o.experience_level, o.primary_department
# MAGIC ORDER BY total_calls DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## Table Relationship Diagram
# MAGIC
# MAGIC ```
# MAGIC                     ┌─────────────────┐
# MAGIC                     │    operators    │
# MAGIC                     │ (OPERATOR_ID)   │
# MAGIC                     └────────┬────────┘
# MAGIC                              │
# MAGIC                              │ OPERATOR_ID
# MAGIC                              ▼
# MAGIC ┌───────────────┐    ┌───────────────┐    ┌───────────────┐
# MAGIC │   customers   │◄──►│call_transcripts│◄──►│  auto_policies │
# MAGIC │  (CUST_ID)    │    │               │    │(policy_number) │
# MAGIC └───────────────┘    │  CUST_ID      │    └───────────────┘
# MAGIC        │             │  policy_number │           │
# MAGIC        │             │  OPERATOR_ID   │           │
# MAGIC        │             └───────────────┘           │
# MAGIC        │                                          │
# MAGIC        │             ┌───────────────┐           │
# MAGIC        └────────────►│  home_policies │◄──────────┘
# MAGIC           CUST_ID    │(policy_number) │  CUST_ID
# MAGIC                      └───────────────┘
# MAGIC ```
