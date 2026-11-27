# Databricks notebook source
# MAGIC %md
# MAGIC # Synthetic Call Center Operator Generator
# MAGIC
# MAGIC This notebook generates operator (call center agent) data aligned with existing transcripts.
# MAGIC Enables downstream performance analysis from a call center manager perspective.
# MAGIC
# MAGIC ## Operator Attributes
# MAGIC - Demographics: ID, name, contact info
# MAGIC - Employment: hire date, experience level, employment status
# MAGIC - Assignment: primary department, shift, team
# MAGIC - Skills: certifications, languages, specializations
# MAGIC - Performance targets: calls per hour target, quality score target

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
import random
from datetime import datetime, timedelta

@dataclass
class DataPaths:
    """Paths for input/output data."""
    transcripts_file: str = "datasets/call_transcripts/transcripts_with_linkage.parquet"
    operators_dir: str = "datasets/operators"

paths = DataPaths()
transcripts_path = project_root / paths.transcripts_file
operators_path = project_root / paths.operators_dir

print(f"Project root: {project_root}")
print(f"Transcripts path: {transcripts_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load and Analyze Transcripts

# COMMAND ----------

# Load transcripts
transcripts_df = pd.read_parquet(transcripts_path)
print(f"Loaded {len(transcripts_df)} transcripts")

# Analyze unique agents
agent_analysis = transcripts_df.groupby('agent_name').agg({
    'transcript_id': 'count',
    'department': lambda x: list(set(x)),
    'resolution_status': list
}).reset_index()
agent_analysis.columns = ['agent_name', 'call_count', 'departments', 'resolutions']

print(f"Found {len(agent_analysis)} unique agents")
print(agent_analysis[['agent_name', 'call_count', 'departments']].to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Generate Operator Data

# COMMAND ----------

# Configuration for operator generation
SHIFTS = ["Morning (6AM-2PM)", "Day (9AM-5PM)", "Evening (2PM-10PM)", "Night (10PM-6AM)"]
TEAMS = ["Alpha", "Beta", "Gamma", "Delta"]
EXPERIENCE_LEVELS = ["Junior", "Mid-Level", "Senior", "Lead"]
CERTIFICATIONS = [
    "Auto Claims Specialist",
    "Home Claims Specialist",
    "Customer Service Excellence",
    "Conflict Resolution",
    "Policy Administration",
    "Billing Systems",
    "New Business Sales",
    "Quality Assurance"
]
LANGUAGES = ["English", "Spanish", "Mandarin", "French", "Korean"]
EMPLOYMENT_STATUS = ["Full-Time", "Part-Time", "Contract"]

def determine_primary_department(departments: list) -> str:
    """Determine primary department based on frequency."""
    # Priority order for primary assignment
    priority = ["Auto Claims", "Home Claims", "Claims Support", "Billing Support", "Policy Services", "New Business Sales"]
    for dept in priority:
        if dept in departments:
            return dept
    return departments[0] if departments else "General Support"

def determine_experience_level(call_count: int, resolution_rate: float) -> str:
    """Determine experience level based on call volume and resolution rate."""
    if call_count >= 12 and resolution_rate >= 0.5:
        return "Lead"
    elif call_count >= 10 or resolution_rate >= 0.4:
        return "Senior"
    elif call_count >= 6:
        return "Mid-Level"
    else:
        return "Junior"

def calculate_resolution_rate(resolutions: list) -> float:
    """Calculate resolution rate from resolution statuses."""
    if not resolutions:
        return 0.0
    resolved = sum(1 for r in resolutions if r in ['resolved', 'partially_resolved'])
    return resolved / len(resolutions)

def generate_certifications(departments: list, experience_level: str) -> list:
    """Generate relevant certifications based on department and experience."""
    certs = ["Customer Service Excellence"]  # Everyone has this

    # Department-specific certs
    if "Auto Claims" in departments:
        certs.append("Auto Claims Specialist")
    if "Home Claims" in departments:
        certs.append("Home Claims Specialist")
    if "Billing Support" in departments:
        certs.append("Billing Systems")
    if "Policy Services" in departments:
        certs.append("Policy Administration")
    if "New Business Sales" in departments:
        certs.append("New Business Sales")

    # Experience-based additional certs
    if experience_level in ["Senior", "Lead"]:
        certs.append("Conflict Resolution")
    if experience_level == "Lead":
        certs.append("Quality Assurance")

    return certs

def generate_operator_data(agent_analysis_df: pd.DataFrame, start_operator_id: int = 5001) -> pd.DataFrame:
    """Generate operator records for each unique agent."""
    operators = []

    for idx, row in agent_analysis_df.iterrows():
        operator_id = start_operator_id + idx
        agent_name = row['agent_name']
        departments = row['departments']
        resolutions = row['resolutions']
        call_count = row['call_count']

        # Calculate metrics
        resolution_rate = calculate_resolution_rate(resolutions)
        experience_level = determine_experience_level(call_count, resolution_rate)
        primary_dept = determine_primary_department(departments)
        certs = generate_certifications(departments, experience_level)

        # Generate hire date based on experience
        today = datetime.now()
        if experience_level == "Lead":
            hire_days_ago = random.randint(1095, 1825)  # 3-5 years
        elif experience_level == "Senior":
            hire_days_ago = random.randint(730, 1095)   # 2-3 years
        elif experience_level == "Mid-Level":
            hire_days_ago = random.randint(365, 730)    # 1-2 years
        else:
            hire_days_ago = random.randint(90, 365)     # 3-12 months

        hire_date = (today - timedelta(days=hire_days_ago)).strftime("%Y-%m-%d")

        # Generate contact info
        email = f"{agent_name.lower()}@safeguard-insurance.com"
        employee_id = f"EMP-{operator_id}"
        extension = f"x{random.randint(1000, 9999)}"

        # Generate performance targets based on experience
        base_calls_target = {"Junior": 8, "Mid-Level": 10, "Senior": 12, "Lead": 10}
        base_quality_target = {"Junior": 80, "Mid-Level": 85, "Senior": 90, "Lead": 92}

        operators.append({
            'OPERATOR_ID': operator_id,
            'employee_id': employee_id,
            'agent_name': agent_name,
            'email': email,
            'phone_extension': extension,
            'primary_department': primary_dept,
            'departments_trained': departments,
            'experience_level': experience_level,
            'hire_date': hire_date,
            'employment_status': random.choices(EMPLOYMENT_STATUS, weights=[0.8, 0.15, 0.05])[0],
            'shift': random.choice(SHIFTS),
            'team': random.choice(TEAMS),
            'certifications': certs,
            'languages': ["English"] + random.sample(LANGUAGES[1:], k=random.randint(0, 2)),
            'calls_per_hour_target': base_calls_target[experience_level],
            'quality_score_target': base_quality_target[experience_level],
            'is_active': True,
            'supervisor_id': None  # Can be populated later
        })

    return pd.DataFrame(operators)

operators_df = generate_operator_data(agent_analysis)
print(f"Generated {len(operators_df)} operator records")
print(operators_df[['OPERATOR_ID', 'agent_name', 'primary_department', 'experience_level', 'shift']].to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Update Transcripts with Operator Linkage

# COMMAND ----------

# Create lookup dictionary
operator_id_lookup = dict(zip(operators_df['agent_name'], operators_df['OPERATOR_ID']))

# Add OPERATOR_ID to transcripts
transcripts_df['OPERATOR_ID'] = transcripts_df['agent_name'].map(operator_id_lookup)

print("Updated transcripts with OPERATOR_ID:")
print(transcripts_df[['transcript_id', 'agent_name', 'OPERATOR_ID', 'CUST_ID', 'policy_number']].head(10).to_string())

# Verify no missing operator IDs
missing_operator = transcripts_df['OPERATOR_ID'].isna().sum()
print(f"\nTranscripts missing OPERATOR_ID: {missing_operator}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Save Data

# COMMAND ----------

# Create output directory
operators_path.mkdir(parents=True, exist_ok=True)

# Save operators
operators_output = operators_path / "operators.parquet"
operators_df.to_parquet(operators_output, index=False)
print(f"Saved {len(operators_df)} operators to {operators_output}")

# Save updated transcripts (overwrite)
transcripts_df.to_parquet(transcripts_path, index=False)
print(f"Updated {len(transcripts_df)} transcripts with OPERATOR_ID at {transcripts_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Verification & Summary

# COMMAND ----------

print("=" * 60)
print("OPERATOR DATA GENERATION SUMMARY")
print("=" * 60)

print(f"\nOperators Generated: {len(operators_df)}")
print(f"Transcripts Updated: {len(transcripts_df)}")

print("\n" + "-" * 40)
print("EXPERIENCE LEVEL DISTRIBUTION")
print("-" * 40)
print(operators_df['experience_level'].value_counts().to_string())

print("\n" + "-" * 40)
print("PRIMARY DEPARTMENT DISTRIBUTION")
print("-" * 40)
print(operators_df['primary_department'].value_counts().to_string())

print("\n" + "-" * 40)
print("SHIFT DISTRIBUTION")
print("-" * 40)
print(operators_df['shift'].value_counts().to_string())

print("\n" + "=" * 60)
print("JOIN VERIFICATION")
print("=" * 60)

# Test join
joined = transcripts_df.merge(operators_df, on='OPERATOR_ID')
print(f"Transcripts joined with operators: {len(joined)}/{len(transcripts_df)}")

print("\n" + "=" * 60)
print("SAMPLE OPERATOR RECORDS")
print("=" * 60)
for _, op in operators_df.iterrows():
    print(f"\n{op['agent_name']} ({op['employee_id']})")
    print(f"  Department: {op['primary_department']}")
    print(f"  Experience: {op['experience_level']}")
    print(f"  Shift: {op['shift']} | Team: {op['team']}")
    print(f"  Certifications: {', '.join(op['certifications'][:3])}...")
    print(f"  Targets: {op['calls_per_hour_target']} calls/hr, {op['quality_score_target']}% quality")

print("\n" + "=" * 60)
print("OUTPUT FILES")
print("=" * 60)
print(f"  {operators_output}")
print(f"  {transcripts_path} (updated)")
