# Structured Data Preparation

This directory contains notebooks for generating synthetic insurance call center data with consistent relationships across datasets.

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `synthetic_call_transcripts.py` | Generate realistic call transcripts using multi-agent LLM simulation |
| `synthetic_customer_policies.py` | Generate customer demographics and policies aligned with transcripts |
| `synthetic_operators.py` | Generate call center operator data for performance analysis |
| `create_tables_from_volume.py` | Create Unity Catalog tables from uploaded volume data (run in Databricks) |

## Workflow: Generate Aligned Data from Scratch

Run notebooks in this order to ensure data can be joined:

```bash
# Step 1: Generate call transcripts (creates customer and agent names)
uv run python src/structured_data_preparation/synthetic_call_transcripts.py

# Step 2: Generate customers & policies (reads transcripts, creates matching data)
uv run python src/structured_data_preparation/synthetic_customer_policies.py

# Step 3: Generate operators (reads transcripts, creates agent/operator data)
uv run python src/structured_data_preparation/synthetic_operators.py

# Step 4: Upload to Databricks UC Volume
datasets/scripts/upload_to_uc_volume.sh DEFAULT fins_genai call_center datasets datasets/call_transcripts
datasets/scripts/upload_to_uc_volume.sh DEFAULT fins_genai call_center datasets datasets/customer_demographics
datasets/scripts/upload_to_uc_volume.sh DEFAULT fins_genai call_center datasets datasets/customer_insurance_policies
datasets/scripts/upload_to_uc_volume.sh DEFAULT fins_genai call_center datasets datasets/operators
datasets/scripts/upload_to_uc_volume.sh DEFAULT fins_genai call_center datasets datasets/operation_guidelines

# Step 5: Create tables in Databricks (run in Databricks workspace)
# Import and run: src/structured_data_preparation/create_tables_from_volume.py
```

## Data Flow

```
synthetic_call_transcripts.py
    │
    ▼
datasets/call_transcripts/*.parquet
    │  (contains customer_name, agent_name, problem_category, etc.)
    │
    ├───────────────────────────────┐
    ▼                               ▼
synthetic_customer_policies.py    synthetic_operators.py
    │                               │
    ├──► customers.parquet          └──► operators.parquet
    ├──► auto_policies.parquet
    ├──► home_policies.parquet
    │
    └──► transcripts_with_linkage.parquet (CUST_ID, policy_number, OPERATOR_ID)
```

## Output Datasets

| Dataset | Location | Records | Description |
|---------|----------|---------|-------------|
| Transcripts | `datasets/call_transcripts/` | ~100 | Call transcripts with linkage columns |
| Customers | `datasets/customer_demographics/` | 12 | Customer demographics |
| Auto Policies | `datasets/insurance_policies/auto/` | 12 | Auto insurance policies |
| Home Policies | `datasets/insurance_policies/home/` | ~9 | Home insurance policies |
| Operators | `datasets/operators/` | 10 | Call center agent data |

## Join Keys

```
                    ┌─────────────┐
                    │  operators  │
                    └──────┬──────┘
                           │ OPERATOR_ID
                           ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  customers  │◄───►│ transcripts │◄───►│   policies  │
└─────────────┘     └─────────────┘     └─────────────┘
     CUST_ID          CUST_ID           policy_number
                    policy_number           CUST_ID
                    OPERATOR_ID
```

**Join Examples:**
```python
# Transcripts ↔ Customers
transcripts.merge(customers, on='CUST_ID')

# Transcripts ↔ Policies
transcripts.merge(auto_policies, on='policy_number')

# Transcripts ↔ Operators
transcripts.merge(operators, on='OPERATOR_ID')

# Customers ↔ Policies
customers.merge(auto_policies, on='CUST_ID')

# Full join: Transcript + Customer + Operator + Policy
transcripts \
    .merge(customers, on='CUST_ID') \
    .merge(operators, on='OPERATOR_ID') \
    .merge(all_policies, on='policy_number')
```

## Operator Schema

| Field | Description |
|-------|-------------|
| `OPERATOR_ID` | Primary key |
| `employee_id` | Employee ID (EMP-XXXX) |
| `agent_name` | Agent name (matches transcripts) |
| `primary_department` | Main department assignment |
| `experience_level` | Junior, Mid-Level, Senior, Lead |
| `hire_date` | Employment start date |
| `shift` | Work shift (Morning, Day, Evening, Night) |
| `team` | Team assignment (Alpha, Beta, Gamma, Delta) |
| `certifications` | List of certifications held |
| `languages` | Languages spoken |
| `calls_per_hour_target` | Performance target |
| `quality_score_target` | Quality target percentage |

## Configuration

### Transcript Generation (`synthetic_call_transcripts.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_duration_minutes` | 5 | Minimum call duration |
| `max_duration_minutes` | 20 | Maximum call duration |
| `outlier_probability` | 0.1 | Chance of extra-long call |
| `compliance_rate` | 0.9 | Rate agents follow all compliance steps |

### Scenarios

6 insurance scenarios are supported:
- `auto_accident_claim` - Auto collision claims
- `policy_adjustment` - Policy changes, adding vehicles/drivers
- `home_damage_claim` - Storm/water damage claims
- `claim_status_inquiry` - Claim status follow-ups
- `new_policy_inquiry` - New policy quotes
- `billing_payment` - Payment issues, autopay setup

## Unity Catalog Tables

After running `create_tables_from_volume.py` in Databricks, the following tables are created in `fins_genai.call_center`:

| Table | Source | Description |
|-------|--------|-------------|
| `call_transcripts` | transcripts_with_linkage.parquet | Call transcripts with CUST_ID, policy_number, OPERATOR_ID |
| `customers` | customers.parquet | Customer demographics |
| `auto_policies` | auto_policies.parquet | Auto insurance policies |
| `home_policies` | home_policies.parquet | Home insurance policies |
| `operators` | operators.parquet | Call center operator data |
| `operation_guidelines` | *.json | Call center operation guidelines |

## Requirements

- Python >= 3.11
- Databricks workspace with Foundation Model API access (for transcript generation)
- Models used: `claude-sonnet-4-5`, `gpt-5-2`
