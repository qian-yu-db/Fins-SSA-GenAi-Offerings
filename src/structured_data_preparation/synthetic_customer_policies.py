# Databricks notebook source
# MAGIC %md
# MAGIC # Synthetic Customer Demographics & Policy Generator
# MAGIC
# MAGIC This notebook generates customer demographics and insurance policies that align with
# MAGIC existing call transcripts. It ensures data consistency across the synthetic dataset.
# MAGIC
# MAGIC ## Approach
# MAGIC 1. Load existing call transcripts from parquet
# MAGIC 2. Extract unique customers and analyze their call history
# MAGIC 3. Generate matching customer demographics
# MAGIC 4. Generate auto/home policies based on call categories
# MAGIC 5. Update transcripts with CUST_ID and policy_number for joining

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

import sys
import os
from pathlib import Path

# Add the parent directory to sys.path to enable imports
project_root = Path(__file__).parent.parent.parent if '__file__' in globals() else Path.cwd().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils.dev_utils import is_running_in_databricks

if not is_running_in_databricks():
    print("Running in local IDE")
    import pandas as pd
else:
    print("Running in Databricks workspace")
    import pandas as pd

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

from dataclasses import dataclass
from typing import Optional
import random
from datetime import datetime, timedelta

@dataclass
class DataPaths:
    """Paths for input/output data."""
    # Input
    transcripts_dir: str = "datasets/call_transcripts"

    # Output
    customers_dir: str = "datasets/customer_demographics"
    auto_policies_dir: str = "datasets/insurance_policies/auto"
    home_policies_dir: str = "datasets/insurance_policies/home"

# Resolve paths relative to project root
paths = DataPaths()
transcripts_path = project_root / paths.transcripts_dir
customers_path = project_root / paths.customers_dir
auto_policies_path = project_root / paths.auto_policies_dir
home_policies_path = project_root / paths.home_policies_dir

print(f"Project root: {project_root}")
print(f"Transcripts path: {transcripts_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load and Analyze Transcripts

# COMMAND ----------

# Load all transcript parquet files
transcript_files = list(transcripts_path.glob("*.parquet"))
print(f"Found {len(transcript_files)} transcript files")

transcripts_df = pd.concat([pd.read_parquet(f) for f in transcript_files], ignore_index=True)
print(f"Loaded {len(transcripts_df)} transcripts")

# COMMAND ----------

# Analyze unique customers and their call history
customer_analysis = transcripts_df.groupby('customer_name').agg({
    'transcript_id': 'count',
    'problem_category': lambda x: list(set(x)),
    'department': lambda x: list(set(x)),
    'customer_emotional_state': lambda x: list(set(x)),
    'resolution_status': lambda x: list(set(x))
}).reset_index()

customer_analysis.columns = ['customer_name', 'call_count', 'problem_categories', 'departments', 'emotional_states', 'resolution_statuses']

print(f"Found {len(customer_analysis)} unique customers")
print(customer_analysis[['customer_name', 'call_count', 'problem_categories']].to_string())

# COMMAND ----------

# Determine policy types needed for each customer
def determine_policy_types(problem_categories: list, departments: list) -> dict:
    """Determine what policy types a customer needs based on their call history."""
    needs_auto = False
    needs_home = False

    auto_indicators = ['Auto Claims', 'Auto', 'Policy Changes', 'Claims Status', 'Billing', 'New Business']
    home_indicators = ['Home Claims', 'Home']

    for cat in problem_categories:
        if 'Auto' in cat or cat in ['Policy Changes', 'Claims Status', 'Billing', 'New Business']:
            needs_auto = True
        if 'Home' in cat:
            needs_home = True

    for dept in departments:
        if 'Auto' in dept:
            needs_auto = True
        if 'Home' in dept:
            needs_home = True

    # Default to auto if nothing specific found
    if not needs_auto and not needs_home:
        needs_auto = True

    return {'auto': needs_auto, 'home': needs_home}

customer_analysis['policy_types'] = customer_analysis.apply(
    lambda row: determine_policy_types(row['problem_categories'], row['departments']),
    axis=1
)

print("\nCustomer Policy Requirements:")
for _, row in customer_analysis.iterrows():
    print(f"  {row['customer_name']}: {row['policy_types']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Generate Customer Demographics

# COMMAND ----------

# Sample data for generating realistic demographics
CITIES = [
    ("Brooklyn", "NY", "112"),
    ("Manhattan", "NY", "100"),
    ("Queens", "NY", "113"),
    ("Bronx", "NY", "104"),
    ("Staten Island", "NY", "103"),
]

STREETS = [
    "Oak Street", "Maple Avenue", "Park Place", "Main Street", "Broadway",
    "First Avenue", "Second Street", "Third Avenue", "Washington Street", "Lincoln Road",
    "Cedar Lane", "Pine Street", "Elm Drive", "Highland Avenue", "River Road"
]

def generate_customer_demographics(customer_analysis_df: pd.DataFrame, start_cust_id: int = 1001) -> pd.DataFrame:
    """Generate customer demographics for each unique customer."""
    customers = []

    for idx, row in customer_analysis_df.iterrows():
        cust_id = start_cust_id + idx
        full_name = row['customer_name']
        name_parts = full_name.split()
        first_name = name_parts[0]
        last_name = name_parts[-1] if len(name_parts) > 1 else "Unknown"

        # Generate email
        email = f"{first_name.lower()}.{last_name.lower()}@email.com"

        # Generate phone
        phone_number = f"{random.randint(200, 999)}-{random.randint(100, 999)}-{random.randint(1000, 9999)}"

        # Generate address
        city, state, zip_prefix = random.choice(CITIES)
        street_num = random.randint(100, 9999)
        street = random.choice(STREETS)
        zip_code = f"{zip_prefix}{random.randint(10, 99)}"
        address = f"{street_num} {street}, {city}, {state} {zip_code}"

        # Generate DOB (age 25-65)
        today = datetime.now()
        age = random.randint(25, 65)
        birth_year = today.year - age
        birth_month = random.randint(1, 12)
        birth_day = random.randint(1, 28)
        dob = datetime(birth_year, birth_month, birth_day).strftime("%d-%m-%Y")

        customers.append({
            'CUST_ID': cust_id,
            'first_name': first_name,
            'last_name': last_name,
            'full_name': full_name,
            'email': email,
            'phone_number': phone_number,
            'address': address,
            'city': city,
            'state': state,
            'zip_code': zip_code,
            'DRV_DOB': dob,
            'needs_auto_policy': row['policy_types']['auto'],
            'needs_home_policy': row['policy_types']['home']
        })

    return pd.DataFrame(customers)

customers_df = generate_customer_demographics(customer_analysis)
print(f"Generated {len(customers_df)} customer records")
print(customers_df[['CUST_ID', 'full_name', 'email', 'needs_auto_policy', 'needs_home_policy']].to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Generate Auto Policies

# COMMAND ----------

# Vehicle data for generating realistic policies
VEHICLES = [
    ("Toyota", "Camry", [2019, 2020, 2021, 2022, 2023]),
    ("Honda", "Accord", [2019, 2020, 2021, 2022, 2023]),
    ("Ford", "F-150", [2019, 2020, 2021, 2022, 2023]),
    ("Chevrolet", "Silverado", [2019, 2020, 2021, 2022]),
    ("Tesla", "Model 3", [2020, 2021, 2022, 2023]),
    ("BMW", "3 Series", [2019, 2020, 2021, 2022]),
    ("Mercedes", "C-Class", [2019, 2020, 2021, 2022]),
    ("Nissan", "Altima", [2019, 2020, 2021, 2022, 2023]),
    ("Hyundai", "Sonata", [2020, 2021, 2022, 2023]),
    ("Subaru", "Outback", [2019, 2020, 2021, 2022, 2023]),
]

def generate_vin() -> str:
    """Generate a realistic-looking VIN."""
    chars = "ABCDEFGHJKLMNPRSTUVWXYZ0123456789"
    return ''.join(random.choice(chars) for _ in range(17))

def generate_auto_policies(customers_df: pd.DataFrame) -> pd.DataFrame:
    """Generate auto policies for customers who need them."""
    policies = []
    policy_counter = 100001

    for _, customer in customers_df.iterrows():
        if not customer['needs_auto_policy']:
            continue

        policy_number = f"AUTO-{policy_counter}"
        policy_counter += 1

        # Select random vehicle
        make, model, years = random.choice(VEHICLES)
        model_year = random.choice(years)

        # Generate policy details
        policy_type = random.choice(["COMP", "COMP", "COMP", "TP"])  # 75% comprehensive
        sum_insured = random.randint(15000, 80000)
        premium = round(sum_insured * random.uniform(0.02, 0.06), 2)
        deductible = random.choice([250, 500, 750, 1000])

        # Generate dates (policy issued within last year, valid for 1 year)
        issue_date = datetime.now() - timedelta(days=random.randint(30, 365))
        eff_date = issue_date + timedelta(days=random.randint(0, 7))
        expiry_date = eff_date + timedelta(days=365)

        policies.append({
            'policy_number': policy_number,
            'CUST_ID': customer['CUST_ID'],
            'POLICYTYPE': policy_type,
            'PRODUCT': 'AUTO STANDARD',
            'MAKE': make,
            'MODEL': model,
            'MODEL_YEAR': model_year,
            'CHASSIS_NO': generate_vin(),
            'USE_OF_VEHICLE': random.choice(['PRIVATE', 'PRIVATE', 'COMMERCIAL']),
            'SUM_INSURED': sum_insured,
            'premium': premium,
            'DEDUCTABLE': deductible,
            'pol_issue_date': issue_date.strftime("%Y-%m-%d"),
            'pol_eff_date': eff_date.strftime("%Y-%m-%d"),
            'pol_expiry_date': expiry_date.strftime("%Y-%m-%d"),
        })

    return pd.DataFrame(policies)

auto_policies_df = generate_auto_policies(customers_df)
print(f"Generated {len(auto_policies_df)} auto policies")
print(auto_policies_df[['policy_number', 'CUST_ID', 'POLICYTYPE', 'MAKE', 'MODEL', 'premium']].to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Generate Home Policies

# COMMAND ----------

PROPERTY_TYPES = ["Single Family", "Condo", "Townhouse", "Multi-Family"]

def generate_home_policies(customers_df: pd.DataFrame) -> pd.DataFrame:
    """Generate home policies for customers who need them."""
    policies = []
    policy_counter = 200001

    for _, customer in customers_df.iterrows():
        if not customer['needs_home_policy']:
            continue

        policy_number = f"HOME-{policy_counter}"
        policy_counter += 1

        # Generate policy details
        policy_type = random.choice(["HO3", "HO3", "HO5"])  # HO3 more common
        property_type = random.choice(PROPERTY_TYPES)
        coverage_amount = random.randint(150000, 750000)
        premium = round(coverage_amount * random.uniform(0.003, 0.008), 2)
        deductible = random.choice([500, 1000, 1500, 2500])

        # Generate dates
        issue_date = datetime.now() - timedelta(days=random.randint(30, 365))
        eff_date = issue_date + timedelta(days=random.randint(0, 7))
        expiry_date = eff_date + timedelta(days=365)

        policies.append({
            'policy_number': policy_number,
            'CUST_ID': customer['CUST_ID'],
            'POLICYTYPE': policy_type,
            'PRODUCT': 'HOME STANDARD',
            'property_address': customer['address'],
            'property_type': property_type,
            'coverage_amount': coverage_amount,
            'premium': premium,
            'deductible': deductible,
            'pol_issue_date': issue_date.strftime("%Y-%m-%d"),
            'pol_eff_date': eff_date.strftime("%Y-%m-%d"),
            'pol_expiry_date': expiry_date.strftime("%Y-%m-%d"),
        })

    return pd.DataFrame(policies)

home_policies_df = generate_home_policies(customers_df)
print(f"Generated {len(home_policies_df)} home policies")
if len(home_policies_df) > 0:
    print(home_policies_df[['policy_number', 'CUST_ID', 'POLICYTYPE', 'property_type', 'premium']].to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Update Transcripts with Linkage

# COMMAND ----------

# Create lookup dictionaries
customer_id_lookup = dict(zip(customers_df['full_name'], customers_df['CUST_ID']))

# Create policy lookup by CUST_ID and type
auto_policy_lookup = dict(zip(auto_policies_df['CUST_ID'], auto_policies_df['policy_number']))
home_policy_lookup = dict(zip(home_policies_df['CUST_ID'], home_policies_df['policy_number']))

def get_policy_number(row, customer_id_lookup, auto_policy_lookup, home_policy_lookup):
    """Determine the appropriate policy number based on call category."""
    cust_id = customer_id_lookup.get(row['customer_name'])
    if cust_id is None:
        return None

    category = row['problem_category']
    department = row['department']

    # Home-related calls get home policy
    if 'Home' in category or 'Home' in department:
        return home_policy_lookup.get(cust_id, auto_policy_lookup.get(cust_id))

    # Everything else gets auto policy (or home if no auto)
    return auto_policy_lookup.get(cust_id, home_policy_lookup.get(cust_id))

# Add CUST_ID and policy_number to transcripts
transcripts_df['CUST_ID'] = transcripts_df['customer_name'].map(customer_id_lookup)
transcripts_df['policy_number'] = transcripts_df.apply(
    lambda row: get_policy_number(row, customer_id_lookup, auto_policy_lookup, home_policy_lookup),
    axis=1
)

print("Updated transcripts with linkage columns:")
print(transcripts_df[['transcript_id', 'customer_name', 'CUST_ID', 'policy_number', 'problem_category']].head(10).to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save Data

# COMMAND ----------

# Create output directories
customers_path.mkdir(parents=True, exist_ok=True)
auto_policies_path.mkdir(parents=True, exist_ok=True)
home_policies_path.mkdir(parents=True, exist_ok=True)

# Save customer demographics
customers_output = customers_path / "customers.parquet"
customers_df.to_parquet(customers_output, index=False)
print(f"Saved {len(customers_df)} customers to {customers_output}")

# Save auto policies
auto_output = auto_policies_path / "auto_policies.parquet"
auto_policies_df.to_parquet(auto_output, index=False)
print(f"Saved {len(auto_policies_df)} auto policies to {auto_output}")

# Save home policies
if len(home_policies_df) > 0:
    home_output = home_policies_path / "home_policies.parquet"
    home_policies_df.to_parquet(home_output, index=False)
    print(f"Saved {len(home_policies_df)} home policies to {home_output}")

# Save updated transcripts (overwrite existing)
updated_transcripts_path = transcripts_path / "transcripts_with_linkage.parquet"
transcripts_df.to_parquet(updated_transcripts_path, index=False)
print(f"Saved {len(transcripts_df)} updated transcripts to {updated_transcripts_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification

# COMMAND ----------

print("=" * 60)
print("DATA GENERATION SUMMARY")
print("=" * 60)

print(f"\nCustomers: {len(customers_df)}")
print(f"Auto Policies: {len(auto_policies_df)}")
print(f"Home Policies: {len(home_policies_df)}")
print(f"Transcripts Updated: {len(transcripts_df)}")

# Verify joins
print("\n" + "=" * 60)
print("JOIN VERIFICATION")
print("=" * 60)

# Check all transcripts have CUST_ID
missing_cust_id = transcripts_df['CUST_ID'].isna().sum()
print(f"Transcripts missing CUST_ID: {missing_cust_id}")

# Check all transcripts have policy_number
missing_policy = transcripts_df['policy_number'].isna().sum()
print(f"Transcripts missing policy_number: {missing_policy}")

# Test join with customers
joined_customers = transcripts_df.merge(customers_df, on='CUST_ID', how='left')
print(f"Transcripts joined with customers: {len(joined_customers)}")

# Test join with policies
all_policies = pd.concat([
    auto_policies_df[['policy_number', 'CUST_ID', 'POLICYTYPE']],
    home_policies_df[['policy_number', 'CUST_ID', 'POLICYTYPE']] if len(home_policies_df) > 0 else pd.DataFrame()
])
joined_policies = transcripts_df.merge(all_policies, on='policy_number', how='left', suffixes=('', '_policy'))
matched_policies = joined_policies['POLICYTYPE'].notna().sum()
print(f"Transcripts matched with policies: {matched_policies}/{len(transcripts_df)}")

print("\n" + "=" * 60)
print("OUTPUT FILES")
print("=" * 60)
print(f"  {customers_output}")
print(f"  {auto_output}")
if len(home_policies_df) > 0:
    print(f"  {home_output}")
print(f"  {updated_transcripts_path}")
