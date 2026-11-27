# Databricks notebook source
# MAGIC %md
# MAGIC # The Notebook will perform Unity Catalog Tool Creation
# MAGIC
# MAGIC * UC function tools are managed in Unity Catalog with build-in security and compliance features
# MAGIC * Refer to [AI Agent Tools](https://docs.databricks.com/aws/en/generative-ai/agent-framework/agent-tool)

# COMMAND ----------

# MAGIC %pip install databricks-sdk -U -q
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

dbutils.widgets.text(name="recreate_uc_tools", label="Recreate UC Tools", defaultValue="false")

# COMMAND ----------

recreate_uc_tools = dbutils.widgets.get("recreate_uc_tools")
if recreate_uc_tools == "true":
    recreate_uc_tools = True
else:
    recreate_uc_tools = False
print(f"recreate_uc_tools: {recreate_uc_tools}")

# COMMAND ----------

# MAGIC %md
# MAGIC # Check the existing tools in the target schema

# COMMAND ----------

def show_or_clean_uc_tools(catalog, schema, delete_functions=False):
    df = spark.sql(f"SHOW USER FUNCTIONS IN {catalog}.{schema};")
    count = df.count()
    rows = df.collect()
    functions = [r.function for r in rows]
    print(f"There are {count} user defined UC functions: {functions}")
    if count > 0 and delete_functions:
        for function_name in functions:
            spark.sql(f"DROP FUNCTION if exists {function_name};")
            print(f"Dropped {function_name}")
        print(f'{spark.sql(f"SHOW USER FUNCTIONS IN {catalog}.{schema};").count()} functions exist')

# COMMAND ----------

spark.sql(f"USE CATALOG {catalog}");
spark.sql(f"USE SCHEMA {schema}");
show_or_clean_uc_tools(catalog, schema, delete_functions=recreate_uc_tools)

# COMMAND ----------

# MAGIC %md
# MAGIC # Create UC Functions

# COMMAND ----------

# MAGIC %md
# MAGIC ## Get Customer Policy Profile from Phone Number

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE FUNCTION get_customer_policy_profile_by_phone_number(
# MAGIC   search_name STRING
# MAGIC )
# MAGIC RETURNS TABLE (
# MAGIC   profile STRING
# MAGIC )
# MAGIC COMMENT 'Return a customer policy profile with a given phone number'
# MAGIC LANGUAGE SQL
# MAGIC   RETURN
# MAGIC   SELECT
# MAGIC     CONCAT("The customer ", first_name, " ", last_name, " lives in ", address, " with email address ",
# MAGIC            email, " and phone number", phone_number, " owns a ", make, " ", model_year, " ", model, " has a policy of ",
# MAGIC            policy_type, " (policy number:", policy_number, ") issued on ", issue_date, " and expires on ", expiration_date)
# MAGIC   as policy_profile
# MAGIC   FROM call_center_transcripts_analysis
# MAGIC   where phone_number = search_name
# MAGIC   limit 1
# MAGIC   ;
# MAGIC
# MAGIC select * FROM get_customer_policy_profile_by_phone_number('(227)-636-7543')

# COMMAND ----------

# MAGIC %md
# MAGIC ## Get Customer Intent by Phone Number

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE FUNCTION get_customer_intent_by_phone_number(
# MAGIC   search_name STRING
# MAGIC )
# MAGIC RETURNS TABLE (
# MAGIC   profile STRING
# MAGIC )
# MAGIC COMMENT 'Return the customer intent of the last call transcript with a given phone number'
# MAGIC LANGUAGE SQL
# MAGIC   RETURN
# MAGIC   select
# MAGIC     intent
# MAGIC   from call_center_transcripts_analysis
# MAGIC   where phone_number = search_name
# MAGIC   order by call_timestamp desc
# MAGIC   limit 1
# MAGIC ;
# MAGIC
# MAGIC select * from get_customer_intent_by_phone_number('(875)-209-8555')

# COMMAND ----------

# MAGIC %md
# MAGIC ## Get Customer Sentiment by Phone Number

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE FUNCTION get_customer_sentiment_by_phone_number(
# MAGIC   search_name STRING
# MAGIC )
# MAGIC RETURNS TABLE (
# MAGIC   profile STRING
# MAGIC )
# MAGIC COMMENT 'Return the customer sentiment of the last call transcript with a given phone number'
# MAGIC LANGUAGE SQL
# MAGIC   RETURN
# MAGIC   select
# MAGIC     sentiment
# MAGIC   from call_center_transcripts_analysis
# MAGIC   where phone_number = search_name
# MAGIC   order by call_timestamp desc
# MAGIC   limit 1
# MAGIC ;
# MAGIC
# MAGIC select * from get_customer_sentiment_by_phone_number('(875)-209-8555')

# COMMAND ----------

# MAGIC %md
# MAGIC ## Get Customer call transcript by phone number

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE OR REPLACE FUNCTION get_customer_transcript_by_phone_number(
# MAGIC   search_name STRING
# MAGIC )
# MAGIC RETURNS TABLE (
# MAGIC   profile STRING
# MAGIC )
# MAGIC COMMENT 'Return the customer last call transcript with a given phone number'
# MAGIC LANGUAGE SQL
# MAGIC   RETURN
# MAGIC   select
# MAGIC     transcript
# MAGIC   from call_center_transcripts_analysis
# MAGIC   where phone_number = search_name
# MAGIC   order by call_timestamp desc
# MAGIC   limit 1
# MAGIC ;
# MAGIC
# MAGIC select * from get_customer_transcript_by_phone_number('(875)-209-8555')

# COMMAND ----------


