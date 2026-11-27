# Databricks notebook source
# MAGIC %md
# MAGIC # Insurance Call Center Transcript Generator
# MAGIC
# MAGIC This notebook generates realistic synthetic insurance call center transcripts using a multi-agent
# MAGIC persona simulation approach with Databricks Foundation Model APIs.
# MAGIC
# MAGIC ## Approach
# MAGIC - **Two-Agent Simulation**: Customer LLM and Agent LLM interact turn-by-turn
# MAGIC - **Persona Injection**: Configurable customer profiles (emotional state, problem complexity, communication style)
# MAGIC - **Protocol Constraints**: Agent follows company policies, compliance requirements, and troubleshooting guides
# MAGIC - **Word Count Control**: Target 700-2800 words (5-20 min conversations at ~140 WPM)
# MAGIC - **Compliance Tracking**: Configurable compliance rate (90% follow all rules, 10% miss some)
# MAGIC
# MAGIC ## Insurance Scenarios
# MAGIC - Auto accident claims
# MAGIC - Policy adjustments
# MAGIC - Home damage/theft claims
# MAGIC - Claim status inquiries
# MAGIC - New policy inquiries
# MAGIC - Billing and payment issues
# MAGIC
# MAGIC ## Supported Models
# MAGIC - Claude (claude-sonnet-4-5)
# MAGIC - GPT (gpt-5-2)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------
import sys
import os
from pathlib import Path

# Add the parent directory to sys.path to enable imports
project_root = Path(__file__).parent.parent if '__file__' in globals() else Path.cwd().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Now import from src.utils
from src.utils.dev_utils import is_running_in_databricks
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

if not is_running_in_databricks():
    print("Running in local IDE - setting up Databricks Connect")
    from databricks.connect import DatabricksSession

    # Clear conflicting environment variables
    for env_var in ['DATABRICKS_AUTH_TYPE', 'DATABRICKS_METADATA_SERVICE_URL', 'DATABRICKS_SERVERLESS_COMPUTE_ID']:
        os.environ.pop(env_var, None)

    # Connect using profile - update with your profile name
    profile = "DEFAULT"
    os.environ['DATABRICKS_CONFIG_PROFILE'] = profile
    spark = DatabricksSession.builder.profile(profile).getOrCreate()
    print(f"Connected to Databricks using profile: {profile}")

    # Setup worksplace client
    dbutils = w.dbutils

else:
    print("Running in Databricks workspace")
# COMMAND ----------

from dataclasses import dataclass, field
from typing import Literal, Optional
import random

# Standard compliance steps for insurance call center
INSURANCE_COMPLIANCE_STEPS = [
    "Inform customer: 'This call may be recorded for quality and training purposes'",
    "Greet with professional tone and introduce yourself and department",
    "Verify customer identity (policy number, name, date of birth)",
    "Provide clear explanation of actions taken and next steps",
    "Close with: 'If you have any questions, you can always call us at 1-800-555-0199'"
]

@dataclass
class TranscriptConfig:
    """Configuration for transcript generation."""

    # Target duration in minutes
    min_duration_minutes: float = 5.0
    max_duration_minutes: float = 20.0
    avg_duration_minutes: float = 7.5

    # Words per minute for natural conversation
    words_per_minute: int = 140

    # Outlier configuration (for generating some extra-long calls)
    outlier_probability: float = 0.1  # 10% chance of long call
    outlier_duration_minutes: float = 25.0  # Target for outlier calls

    # Derived word counts
    @property
    def min_words(self) -> int:
        return int(self.min_duration_minutes * self.words_per_minute)

    @property
    def max_words(self) -> int:
        return int(self.max_duration_minutes * self.words_per_minute)

    @property
    def avg_words(self) -> int:
        return int(self.avg_duration_minutes * self.words_per_minute)

    @property
    def outlier_words(self) -> int:
        return int(self.outlier_duration_minutes * self.words_per_minute)

    def sample_target_words(self, force_outlier: bool = False) -> int:
        """Sample a target word count from a distribution centered on average."""
        # Check if this should be an outlier call
        if force_outlier or random.random() < self.outlier_probability:
            # Outlier: target longer duration with some variance
            return int(random.triangular(self.max_words, self.outlier_words * 1.2, self.outlier_words))
        # Normal: use triangular distribution (min, mode (avg), max)
        return int(random.triangular(self.min_words, self.max_words, self.avg_words))


@dataclass
class CustomerPersona:
    """Customer persona for simulation."""
    name: str
    problem_category: str
    problem_description: str
    emotional_state: Literal["calm", "mildly_frustrated", "frustrated", "angry", "confused", "anxious"]
    communication_style: Literal["verbose", "concise", "rambling", "technical", "non_technical"]
    background_info: str = ""
    escalation_tendency: Literal["low", "medium", "high"] = "medium"
    
    def to_system_prompt(self) -> str:
        emotion_descriptions = {
            "calm": "You are calm and patient, willing to follow instructions.",
            "mildly_frustrated": "You're slightly annoyed but still polite. You may sigh occasionally.",
            "frustrated": "You're frustrated and express it. You interrupt sometimes and want quick solutions.",
            "angry": "You're angry about the situation. You raise your voice (in caps) occasionally and demand resolution.",
            "confused": "You're confused about technology and need things explained simply. You ask clarifying questions.",
            "anxious": "You're worried and need reassurance. You sometimes repeat concerns."
        }
        
        style_descriptions = {
            "verbose": "You tend to over-explain and provide lots of context, sometimes going off on tangents.",
            "concise": "You keep responses brief and to the point.",
            "rambling": "You tend to ramble, mixing multiple issues together and sometimes losing track.",
            "technical": "You're technically savvy and use technical terminology correctly.",
            "non_technical": "You're not comfortable with technology and need simple explanations."
        }
        
        return f"""You are playing the role of a customer named {self.name} calling a company's customer service line.

## Your Problem
{self.problem_description}

Category: {self.problem_category}

## Your Emotional State
{emotion_descriptions[self.emotional_state]}

## Your Communication Style  
{style_descriptions[self.communication_style]}

## Background
{self.background_info if self.background_info else "You are a regular customer with no special circumstances."}

## Important Guidelines
- Stay in character throughout the conversation
- React naturally to the agent's responses
- If the agent resolves your issue, express appropriate satisfaction (or continued frustration if only partially resolved)
- Include natural conversational elements: "um", "uh", brief pauses indicated by "...", interruptions
- If frustrated/angry, you may escalate if the agent isn't helping, but can also de-escalate if they're being genuinely helpful
- Don't resolve too quickly - you have follow-up questions and want to make sure the issue is fully addressed
- Express emotions through tone and word choice, not stage directions
"""


@dataclass
class AgentPersona:
    """Customer service agent persona."""
    name: str
    company_name: str
    department: str
    experience_level: Literal["new", "experienced", "senior"] = "experienced"
    policies: list[str] = field(default_factory=list)
    troubleshooting_steps: list[str] = field(default_factory=list)
    available_actions: list[str] = field(default_factory=list)
    compliance_steps: list[str] = field(default_factory=lambda: INSURANCE_COMPLIANCE_STEPS.copy())
    compliance_rate: float = 0.9  # 90% follow all compliance, 10% miss some

    def _get_active_compliance_steps(self) -> list[str]:
        """Get compliance steps for this call, possibly omitting some based on compliance_rate."""
        if random.random() < self.compliance_rate:
            # Follow all compliance steps
            return self.compliance_steps.copy()
        else:
            # Randomly omit 1-2 compliance steps (but always keep at least 2)
            steps = self.compliance_steps.copy()
            num_to_skip = random.randint(1, min(2, len(steps) - 2))
            indices_to_skip = random.sample(range(len(steps)), num_to_skip)
            return [s for i, s in enumerate(steps) if i not in indices_to_skip]

    def to_system_prompt(self) -> str:
        experience_descriptions = {
            "new": "You're relatively new and sometimes need to put customers on hold to check policies.",
            "experienced": "You're confident and know the common issues well.",
            "senior": "You're a senior agent who can make exceptions and handle escalations."
        }

        policies_text = "\n".join(f"- {p}" for p in self.policies) if self.policies else "- Follow standard customer service best practices"
        steps_text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(self.troubleshooting_steps)) if self.troubleshooting_steps else "Use your judgment to troubleshoot the issue."
        actions_text = "\n".join(f"- {a}" for a in self.available_actions) if self.available_actions else "- Standard support actions available"

        # Get compliance steps for this call (may omit some based on compliance_rate)
        active_compliance = self._get_active_compliance_steps()
        compliance_text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(active_compliance))

        return f"""You are {self.name}, a customer service agent at {self.company_name} in the {self.department} department.

## Your Experience Level
{experience_descriptions[self.experience_level]}

## REQUIRED Compliance Protocol (MUST follow in order)
{compliance_text}

## Company Policies You Must Follow
{policies_text}

## Troubleshooting Guide
{steps_text}

## Actions You Can Take
{actions_text}

## Important Guidelines
- START the call by informing about call recording, then greet professionally
- Verify the customer's identity (policy number, name, DOB) before discussing account details
- Follow the troubleshooting steps in order when applicable
- Explain what you're doing at each step
- Be empathetic but professional
- If you can't resolve an issue, explain why and offer alternatives or escalation
- Include natural elements: "Let me check that for you", "One moment please", "I understand"
- Summarize the resolution at the end and ask if there's anything else
- END the call with the closing statement about callback number
- Provide a claim/reference number when appropriate
"""

# COMMAND ----------

# MAGIC %md
# MAGIC ## Databricks Foundation Model API Client

# COMMAND ----------
from openai import OpenAI
import os
from typing import Generator

class DatabricksLLMClient:
    """Client for Databricks Foundation Model APIs using OpenAI-compatible interface."""
    
    # Available models on Databricks Foundation Model APIs
    AVAILABLE_MODELS = {
        # Claude models
        "claude-sonnet-4-5": "databricks-claude-sonnet-4-5",
        
        # Llama models
        "gpt-5-2": "databricks-gpt-5-2",
    }
    
    def __init__(self, model_key: str = "claude-sonnet-4-5"):
        """
        Initialize the client.
        
        Args:
            model_key: Key from AVAILABLE_MODELS or full model name
        """
        self.model = self.AVAILABLE_MODELS.get(model_key, model_key)
        
        # Get workspace URL and token from Databricks context
        # In a Databricks notebook, these are available via dbutils
        try:
            workspace_url = spark.conf.get("spark.databricks.workspaceUrl")
            # Token is automatically available in Databricks notebooks
            token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
        except:
            # Fallback for local testing
            # Try environment variables first
            workspace_url = os.environ.get("DATABRICKS_HOST", "").replace("https://", "")
            token = os.environ.get("DATABRICKS_TOKEN", "")

            # If not set, read from .databrickscfg
            if not token or not workspace_url:
                from configparser import ConfigParser
                config = ConfigParser()
                config.read(os.path.expanduser("~/.databrickscfg"))
                profile = os.environ.get("DATABRICKS_CONFIG_PROFILE", "DEFAULT")
                workspace_url = config[(profile)]['host']
                token = config[(profile)]['token']
        
        self.client = OpenAI(
            api_key=token,
            base_url=f"{workspace_url}/serving-endpoints"
        )
    
    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        max_tokens: int = 1024
    ) -> str:
        """
        Send a chat completion request.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens in response
            
        Returns:
            The assistant's response text
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content

# COMMAND ----------

# MAGIC %md
# MAGIC ## Multi-Agent Transcript Generator

# COMMAND ----------

import re
from datetime import datetime, timedelta
import json

@dataclass
class TranscriptTurn:
    """A single turn in the conversation."""
    speaker: Literal["customer", "agent"]
    speaker_name: str
    speaker_role: Literal["Customer", "Agent"]
    text: str
    timestamp: str
    word_count: int


@dataclass
class GeneratedTranscript:
    """Complete generated transcript with metadata."""
    transcript_id: str
    turns: list[TranscriptTurn]
    customer_persona: CustomerPersona
    agent_persona: AgentPersona
    total_word_count: int
    call_duration_minutes: float
    customer_model: str
    agent_model: str
    generation_timestamp: str
    resolution_status: Literal["resolved", "partially_resolved", "escalated", "unresolved"]
    requires_followup: bool = False
    followup_reason: Optional[str] = None

    def to_text(self, include_timestamps: bool = True) -> str:
        """Convert to plain text transcript format."""
        lines = []
        for turn in self.turns:
            if include_timestamps:
                lines.append(f"[{turn.timestamp}] {turn.speaker_role} ({turn.speaker_name}): {turn.text}")
            else:
                lines.append(f"{turn.speaker_role} ({turn.speaker_name}): {turn.text}")
        return "\n\n".join(lines)

    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        return {
            "transcript_id": self.transcript_id,
            "customer_name": self.customer_persona.name,
            "agent_name": self.agent_persona.name,
            "company": self.agent_persona.company_name,
            "department": self.agent_persona.department,
            "problem_category": self.customer_persona.problem_category,
            "customer_emotional_state": self.customer_persona.emotional_state,
            "total_word_count": self.total_word_count,
            "call_duration_minutes": self.call_duration_minutes,
            "turn_count": len(self.turns),
            "customer_model": self.customer_model,
            "agent_model": self.agent_model,
            "generation_timestamp": self.generation_timestamp,
            "resolution_status": self.resolution_status,
            "requires_followup": self.requires_followup,
            "followup_reason": self.followup_reason,
            "transcript_text": self.to_text(include_timestamps=True),
            "turns": [
                {
                    "speaker": t.speaker,
                    "speaker_name": t.speaker_name,
                    "speaker_role": t.speaker_role,
                    "text": t.text,
                    "timestamp": t.timestamp,
                    "word_count": t.word_count
                }
                for t in self.turns
            ]
        }


class TranscriptGenerator:
    """Generates synthetic call transcripts using multi-agent simulation."""
    
    def __init__(
        self,
        customer_model: str = "claude-sonnet-4",
        agent_model: str = "llama-3-3-70b",
        config: Optional[TranscriptConfig] = None
    ):
        """
        Initialize the generator.
        
        Args:
            customer_model: Model key for customer persona
            agent_model: Model key for agent persona
            config: Transcript configuration
        """
        self.customer_client = DatabricksLLMClient(customer_model)
        self.agent_client = DatabricksLLMClient(agent_model)
        self.customer_model = customer_model
        self.agent_model = agent_model
        self.config = config or TranscriptConfig()
    
    def _count_words(self, text: str) -> int:
        """Count words in text."""
        return len(text.split())
    
    def _generate_timestamp(self, start_time: datetime, word_count_so_far: int) -> str:
        """Generate a timestamp based on words spoken."""
        seconds_elapsed = (word_count_so_far / self.config.words_per_minute) * 60
        current_time = start_time + timedelta(seconds=seconds_elapsed)
        return current_time.strftime("%H:%M:%S")
    
    def _should_continue(
        self,
        total_words: int,
        target_words: int,
        turn_count: int,
        last_response: str
    ) -> bool:
        """Determine if conversation should continue."""
        # Must have minimum words
        if total_words < self.config.min_words:
            return True
        
        # Stop if we've exceeded maximum
        if total_words >= self.config.max_words:
            return False
        
        # Check for natural ending indicators
        ending_phrases = [
            "have a great day",
            "goodbye",
            "thank you for calling",
            "is there anything else",
            "that's all i needed",
            "you've been very helpful",
            "take care"
        ]
        
        # If we're past target and see ending phrases, can stop
        if total_words >= target_words:
            last_lower = last_response.lower()
            if any(phrase in last_lower for phrase in ending_phrases):
                return False
        
        # Continue by default if under target
        return total_words < target_words
    
    def _detect_resolution_status(self, conversation_history: list[dict]) -> str:
        """Analyze conversation to determine resolution status."""
        full_text = " ".join(m["content"].lower() for m in conversation_history)

        if any(phrase in full_text for phrase in ["supervisor", "manager", "escalate"]):
            return "escalated"
        elif any(phrase in full_text for phrase in ["resolved", "fixed", "taken care of", "processed your claim", "approved"]):
            return "resolved"
        elif any(phrase in full_text for phrase in ["partially", "for now", "temporary", "workaround", "pending review"]):
            return "partially_resolved"
        else:
            return "unresolved"

    def _detect_followup_requirement(self, conversation_history: list[dict]) -> tuple[bool, Optional[str]]:
        """Detect if the call requires follow-up and why."""
        full_text = " ".join(m["content"].lower() for m in conversation_history)

        followup_indicators = {
            "adjuster will contact": "Adjuster visit scheduled",
            "adjuster will call": "Adjuster callback scheduled",
            "send an adjuster": "Adjuster visit scheduled",
            "inspector will": "Inspection scheduled",
            "call you back": "Callback required",
            "follow up": "Follow-up call required",
            "send you the documents": "Documentation to be sent",
            "upload the documents": "Customer documentation required",
            "submit the photos": "Customer photos required",
            "police report": "Police report required",
            "repair estimate": "Repair estimate required",
            "within 24 hours": "24-hour follow-up",
            "within 48 hours": "48-hour follow-up",
            "3-5 business days": "Review in progress",
            "under review": "Claim under review",
        }

        for phrase, reason in followup_indicators.items():
            if phrase in full_text:
                return True, reason

        return False, None
    
    def generate(
        self,
        customer_persona: CustomerPersona,
        agent_persona: AgentPersona,
        target_words: Optional[int] = None,
        force_outlier: bool = False
    ) -> GeneratedTranscript:
        """
        Generate a synthetic transcript.

        Args:
            customer_persona: The customer's persona
            agent_persona: The agent's persona
            target_words: Target word count (sampled from config if not provided)
            force_outlier: If True, force this to be an outlier (long) call

        Returns:
            GeneratedTranscript object
        """
        target_words = target_words or self.config.sample_target_words(force_outlier=force_outlier)

        # Initialize conversation state
        customer_messages = [{"role": "system", "content": customer_persona.to_system_prompt()}]
        agent_messages = [{"role": "system", "content": agent_persona.to_system_prompt()}]

        turns: list[TranscriptTurn] = []
        total_words = 0
        start_time = datetime.now().replace(hour=9, minute=0, second=0)
        transcript_id = f"CLM-{datetime.now().strftime('%Y%m%d%H%M%S')}-{random.randint(1000, 9999)}"

        # Agent opens the call with compliance (call recording notice + greeting)
        agent_opening = f"Thank you for calling {agent_persona.company_name}. This call may be recorded for quality and training purposes. My name is {agent_persona.name} with the {agent_persona.department} department. How may I assist you today?"

        turns.append(TranscriptTurn(
            speaker="agent",
            speaker_name=agent_persona.name,
            speaker_role="Agent",
            text=agent_opening,
            timestamp=self._generate_timestamp(start_time, 0),
            word_count=self._count_words(agent_opening)
        ))
        total_words += self._count_words(agent_opening)

        # Add to message histories
        agent_messages.append({"role": "assistant", "content": agent_opening})
        customer_messages.append({"role": "user", "content": f"[Agent says]: {agent_opening}"})

        # Conversation loop
        turn_count = 0
        max_turns = 50  # Safety limit

        while turn_count < max_turns:
            turn_count += 1

            # Customer responds
            customer_prompt = customer_messages.copy()

            # Add guidance to maintain conversation length
            if total_words < target_words * 0.7:
                customer_prompt.append({
                    "role": "user",
                    "content": "[Continue the conversation naturally. You still have concerns and questions to address.]"
                })

            customer_response = self.customer_client.chat(
                customer_prompt,
                temperature=0.85,
                max_tokens=512
            )

            # Clean up response
            customer_response = customer_response.strip()

            turns.append(TranscriptTurn(
                speaker="customer",
                speaker_name=customer_persona.name,
                speaker_role="Customer",
                text=customer_response,
                timestamp=self._generate_timestamp(start_time, total_words),
                word_count=self._count_words(customer_response)
            ))
            total_words += self._count_words(customer_response)

            # Update histories
            customer_messages.append({"role": "assistant", "content": customer_response})
            agent_messages.append({"role": "user", "content": customer_response})

            # Check if we should stop
            if not self._should_continue(total_words, target_words, turn_count, customer_response):
                break

            # Agent responds
            agent_prompt = agent_messages.copy()

            agent_response = self.agent_client.chat(
                agent_prompt,
                temperature=0.7,
                max_tokens=512
            )

            # Clean up response
            agent_response = agent_response.strip()

            turns.append(TranscriptTurn(
                speaker="agent",
                speaker_name=agent_persona.name,
                speaker_role="Agent",
                text=agent_response,
                timestamp=self._generate_timestamp(start_time, total_words),
                word_count=self._count_words(agent_response)
            ))
            total_words += self._count_words(agent_response)

            # Update histories
            agent_messages.append({"role": "assistant", "content": agent_response})
            customer_messages.append({"role": "user", "content": f"[Agent says]: {agent_response}"})

            # Check if we should stop
            if not self._should_continue(total_words, target_words, turn_count, agent_response):
                break

        # Determine resolution status and follow-up requirement
        all_messages = [{"content": t.text} for t in turns]
        resolution_status = self._detect_resolution_status(all_messages)
        requires_followup, followup_reason = self._detect_followup_requirement(all_messages)
        
        return GeneratedTranscript(
            transcript_id=transcript_id,
            turns=turns,
            customer_persona=customer_persona,
            agent_persona=agent_persona,
            total_word_count=total_words,
            call_duration_minutes=round(total_words / self.config.words_per_minute, 1),
            customer_model=self.customer_model,
            agent_model=self.agent_model,
            generation_timestamp=datetime.now().isoformat(),
            resolution_status=resolution_status,
            requires_followup=requires_followup,
            followup_reason=followup_reason
        )

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scenario Templates

# COMMAND ----------

# Pre-defined scenario templates for insurance call center

SCENARIO_TEMPLATES = {
    "auto_accident_claim": {
        "customer": {
            "problem_category": "Auto Claims",
            "problem_description": """You were involved in a car accident yesterday. Another driver ran a red light and hit your vehicle on the driver's side. You have photos of the damage and a police report number. Your car is currently undriveable and you need a rental car. You're shaken up but not seriously injured. This is your first time filing a claim.""",
            "emotional_states": ["anxious", "frustrated", "calm"],
            "communication_styles": ["verbose", "rambling", "concise"]
        },
        "agent": {
            "department": "Auto Claims",
            "policies": [
                "Verify policy is active and covers the incident type",
                "Collect all relevant accident details before proceeding",
                "Offer rental car coverage if included in policy",
                "Provide claim number and adjuster contact information",
                "Advise customer not to admit fault to other parties"
            ],
            "troubleshooting_steps": [
                "Verify customer identity (policy number, name, DOB)",
                "Confirm policy is active and review coverage details",
                "Collect accident details: date, time, location, other driver info",
                "Ask about injuries and recommend medical attention if needed",
                "Document police report number and photos submitted",
                "Explain next steps and adjuster assignment",
                "Set up rental car if covered under policy"
            ],
            "available_actions": [
                "File new auto claim",
                "Assign claims adjuster",
                "Arrange rental car through partner",
                "Schedule vehicle inspection",
                "Provide towing service information",
                "Send claim documentation packet"
            ]
        }
    },

    "policy_adjustment": {
        "customer": {
            "problem_category": "Policy Changes",
            "problem_description": """You recently bought a new car and need to add it to your policy. You also want to review your coverage options because you feel you might be paying too much. Your teenage child is about to start driving and you're wondering about adding them to the policy. You've been a customer for 5 years with no claims.""",
            "emotional_states": ["calm", "mildly_frustrated", "confused"],
            "communication_styles": ["verbose", "concise", "technical"]
        },
        "agent": {
            "department": "Policy Services",
            "policies": [
                "Verify customer identity before making policy changes",
                "Provide quotes for all coverage options",
                "Explain multi-policy and good driver discounts",
                "Document all policy change requests",
                "Require VIN for adding new vehicles"
            ],
            "troubleshooting_steps": [
                "Verify customer identity (policy number, name, DOB)",
                "Review current policy coverage and premium",
                "Collect new vehicle information (year, make, model, VIN)",
                "Discuss coverage options for new vehicle",
                "Explain requirements for adding young driver",
                "Provide updated premium quotes",
                "Process requested changes if customer agrees"
            ],
            "available_actions": [
                "Add vehicle to policy",
                "Remove vehicle from policy",
                "Add or remove drivers",
                "Adjust coverage limits",
                "Apply available discounts",
                "Generate updated policy documents",
                "Schedule effective date for changes"
            ]
        }
    },

    "home_damage_claim": {
        "customer": {
            "problem_category": "Home Claims",
            "problem_description": """A severe storm last night caused a tree to fall on your roof, and now you have significant water damage in your living room and bedroom. You've already tarped the roof temporarily. You're worried about mold and need to know if you can start repairs or need to wait for an adjuster. You also need temporary housing because parts of your home are unsafe.""",
            "emotional_states": ["anxious", "frustrated", "angry"],
            "communication_styles": ["rambling", "verbose", "non_technical"]
        },
        "agent": {
            "department": "Home Claims",
            "policies": [
                "Verify homeowner's policy covers storm and water damage",
                "Advise customer to prevent further damage (temporary repairs ok)",
                "Arrange emergency housing if home is uninhabitable",
                "Assign adjuster for in-person inspection",
                "Document all damage with photos before repairs"
            ],
            "troubleshooting_steps": [
                "Verify customer identity (policy number, name, DOB)",
                "Confirm policy covers storm/water damage",
                "Document the incident details and current damage",
                "Advise on emergency repairs vs. waiting for adjuster",
                "Check for additional living expense (ALE) coverage",
                "Assign claims adjuster and schedule inspection",
                "Provide emergency housing assistance if needed"
            ],
            "available_actions": [
                "File new home claim",
                "Assign field adjuster for inspection",
                "Authorize emergency repairs",
                "Arrange temporary housing",
                "Send water mitigation company",
                "Provide list of approved contractors",
                "Advance partial claim payment for emergency needs"
            ]
        }
    },

    "claim_status_inquiry": {
        "customer": {
            "problem_category": "Claims Status",
            "problem_description": """You filed a claim two weeks ago after a minor fender bender, and you haven't heard anything since then. You submitted all the requested documents but don't know if they were received. The repair shop is asking for authorization to proceed. You're frustrated with the lack of communication.""",
            "emotional_states": ["frustrated", "anxious", "calm"],
            "communication_styles": ["concise", "verbose", "non_technical"]
        },
        "agent": {
            "department": "Claims Support",
            "policies": [
                "Provide clear status updates on all claim stages",
                "Confirm receipt of all submitted documents",
                "Escalate delayed claims to supervisor if needed",
                "Provide direct adjuster contact information",
                "Set clear expectations for timeline"
            ],
            "troubleshooting_steps": [
                "Verify customer identity (policy number, name, DOB)",
                "Pull up claim details and current status",
                "Confirm all documents have been received",
                "Explain any pending items or delays",
                "Provide adjuster contact for direct follow-up",
                "Set expectations for next steps and timeline"
            ],
            "available_actions": [
                "Provide claim status update",
                "Confirm document receipt",
                "Transfer to assigned adjuster",
                "Escalate for expedited review",
                "Send repair authorization to shop",
                "Resend claim documentation",
                "Schedule callback from adjuster"
            ]
        }
    },

    "new_policy_inquiry": {
        "customer": {
            "problem_category": "New Business",
            "problem_description": """You're shopping for auto insurance because your current provider raised your rates significantly. You want to get a quote for yourself, your spouse, and two vehicles. You have a clean driving record and are looking for good coverage at a reasonable price. You're also interested in bundling with home insurance.""",
            "emotional_states": ["calm", "confused", "mildly_frustrated"],
            "communication_styles": ["concise", "verbose", "technical"]
        },
        "agent": {
            "department": "New Business Sales",
            "policies": [
                "Collect all driver and vehicle information for accurate quote",
                "Explain all available discounts upfront",
                "Provide comparison of coverage levels",
                "Offer bundle discount for home + auto",
                "Never pressure customer to make immediate decision"
            ],
            "troubleshooting_steps": [
                "Collect customer information (name, DOB, address)",
                "Gather driver information for all household members",
                "Collect vehicle details (year, make, model, VIN if available)",
                "Ask about current coverage and reason for shopping",
                "Check for applicable discounts",
                "Generate quote and explain coverage options",
                "Discuss bundling options if interested"
            ],
            "available_actions": [
                "Generate auto insurance quote",
                "Generate bundled home/auto quote",
                "Apply multi-policy discount",
                "Apply good driver discount",
                "Email quote summary to customer",
                "Schedule follow-up call",
                "Transfer to home insurance specialist"
            ]
        }
    },

    "billing_payment": {
        "customer": {
            "problem_category": "Billing",
            "problem_description": """You received a notice that your payment didn't go through and your policy is at risk of cancellation. You updated your credit card information online last month but it seems like the old card was still charged. You also want to set up autopay to avoid this happening again. You've been with the company for 3 years and have never missed a payment before.""",
            "emotional_states": ["mildly_frustrated", "frustrated", "anxious"],
            "communication_styles": ["concise", "verbose", "non_technical"]
        },
        "agent": {
            "department": "Billing Support",
            "policies": [
                "Verify payment history before discussing account",
                "Can reinstate policies cancelled within 30 days",
                "Waive late fees for first-time occurrences",
                "Set up payment plans for past due amounts",
                "Confirm updated payment info is correctly saved"
            ],
            "troubleshooting_steps": [
                "Verify customer identity (policy number, name, DOB)",
                "Review payment history and failed payment details",
                "Verify current payment method on file",
                "Update payment information if needed",
                "Process outstanding payment",
                "Set up automatic payments if requested",
                "Confirm policy status is active"
            ],
            "available_actions": [
                "Update payment method",
                "Process immediate payment",
                "Set up automatic payments",
                "Waive late payment fee",
                "Set up payment plan",
                "Send payment confirmation email",
                "Reinstate cancelled policy"
            ]
        }
    }
}


def create_scenario(
    scenario_type: str,
    customer_name: str,
    agent_name: str,
    company_name: str = "SafeGuard Insurance",
    customer_emotional_state: Optional[str] = None,
    customer_communication_style: Optional[str] = None,
    agent_experience_level: str = "experienced",
    compliance_rate: float = 0.9
) -> tuple[CustomerPersona, AgentPersona]:
    """
    Create customer and agent personas from a scenario template.

    Args:
        scenario_type: Key from SCENARIO_TEMPLATES
        customer_name: Name for customer
        agent_name: Name for agent
        company_name: Insurance company name (default: SafeGuard Insurance)
        customer_emotional_state: Override emotional state (random from template if not specified)
        customer_communication_style: Override communication style (random from template if not specified)
        agent_experience_level: Agent experience level
        compliance_rate: Rate at which agent follows all compliance steps (0.0-1.0, default 0.9)

    Returns:
        Tuple of (CustomerPersona, AgentPersona)
    """
    template = SCENARIO_TEMPLATES[scenario_type]

    # Select emotional state and communication style
    emotional_state = customer_emotional_state or random.choice(template["customer"]["emotional_states"])
    communication_style = customer_communication_style or random.choice(template["customer"]["communication_styles"])

    customer = CustomerPersona(
        name=customer_name,
        problem_category=template["customer"]["problem_category"],
        problem_description=template["customer"]["problem_description"],
        emotional_state=emotional_state,
        communication_style=communication_style
    )

    agent = AgentPersona(
        name=agent_name,
        company_name=company_name,
        department=template["agent"]["department"],
        experience_level=agent_experience_level,
        policies=template["agent"]["policies"],
        troubleshooting_steps=template["agent"]["troubleshooting_steps"],
        available_actions=template["agent"]["available_actions"],
        compliance_rate=compliance_rate
    )

    return customer, agent

# COMMAND ----------

# MAGIC %md
# MAGIC ## Example: Generate Single Transcript

# COMMAND ----------

# Example: Generate a single insurance call transcript

# Create personas from an insurance scenario template
customer, agent = create_scenario(
    scenario_type="auto_accident_claim",
    customer_name="Sarah Johnson",
    agent_name="Mike",
    company_name="SafeGuard Insurance",
    customer_emotional_state="anxious",
    customer_communication_style="verbose",
    agent_experience_level="experienced",
    compliance_rate=0.9  # 90% follow all compliance, 10% miss some
)

# Print the system prompts (for debugging)
print("=" * 80)
print("CUSTOMER PERSONA PROMPT")
print("=" * 80)
print(customer.to_system_prompt())
print("\n")
print("=" * 80)
print("AGENT PERSONA PROMPT")
print("=" * 80)
print(agent.to_system_prompt())

# COMMAND ----------

# Generate the transcript
# Using different models for customer and agent to add variety

generator = TranscriptGenerator(
    customer_model="claude-sonnet-4-5",  # Claude as customer
    agent_model="gpt-5-2",       # Llama as agent
    config=TranscriptConfig(
        min_duration_minutes=5,
        max_duration_minutes=20,
        avg_duration_minutes=7.5,
        outlier_probability=0.1,  # 10% chance of extra-long call
        outlier_duration_minutes=25.0
    )
)

transcript = generator.generate(customer, agent)

# Display the transcript
print(f"Transcript ID: {transcript.transcript_id}")
print(f"Duration: {transcript.call_duration_minutes} minutes ({transcript.total_word_count} words)")
print(f"Turns: {len(transcript.turns)}")
print(f"Resolution: {transcript.resolution_status}")
print(f"Requires Follow-up: {transcript.requires_followup}")
if transcript.followup_reason:
    print(f"Follow-up Reason: {transcript.followup_reason}")
print("\n" + "=" * 80 + "\n")
print(transcript.to_text())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Batch Generation

# COMMAND ----------

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterator
import uuid

def generate_batch(
    scenarios: list[tuple[CustomerPersona, AgentPersona]],
    customer_models: list[str] = ["claude-sonnet-4-5", "gpt-5-2"],
    agent_models: list[str] = ["gpt-5-2", "claude-sonnet-4-5"],
    config: Optional[TranscriptConfig] = None,
    max_workers: int = 4
) -> list[GeneratedTranscript]:
    """
    Generate multiple transcripts in parallel.
    
    Args:
        scenarios: List of (customer_persona, agent_persona) tuples
        customer_models: List of models to sample from for customer
        agent_models: List of models to sample from for agent
        config: Transcript configuration
        max_workers: Maximum parallel workers
        
    Returns:
        List of generated transcripts
    """
    results = []
    
    def generate_one(scenario):
        customer, agent = scenario
        customer_model = random.choice(customer_models)
        agent_model = random.choice(agent_models)
        
        generator = TranscriptGenerator(
            customer_model=customer_model,
            agent_model=agent_model,
            config=config or TranscriptConfig()
        )
        
        return generator.generate(customer, agent)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(generate_one, s): i for i, s in enumerate(scenarios)}
        
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
                print(f"Generated: {result.transcript_id} ({result.total_word_count} words)")
            except Exception as e:
                print(f"Error generating transcript: {e}")
    
    return results


def generate_random_scenarios(
    count: int,
    company_name: str = "SafeGuard Insurance",
    customer_names: Optional[list[str]] = None,
    agent_names: Optional[list[str]] = None,
    compliance_rate: float = 0.9
) -> list[tuple[CustomerPersona, AgentPersona]]:
    """Generate random insurance scenario combinations.

    Args:
        count: Number of scenarios to generate
        company_name: Insurance company name
        customer_names: Optional list of customer names to sample from
        agent_names: Optional list of agent names to sample from
        compliance_rate: Rate at which agents follow all compliance steps (0.0-1.0)

    Returns:
        List of (CustomerPersona, AgentPersona) tuples
    """

    default_customer_names = [
        "James Wilson", "Maria Garcia", "Sarah Johnson", "Michael Chen",
        "Emily Brown", "David Kim", "Jennifer Lee", "Robert Taylor",
        "Lisa Martinez", "John Anderson", "Patricia Adams", "William Thompson"
    ]

    default_agent_names = [
        "Alex", "Jordan", "Sam", "Taylor", "Morgan",
        "Casey", "Riley", "Jamie", "Quinn", "Drew"
    ]

    customer_names = customer_names or default_customer_names
    agent_names = agent_names or default_agent_names

    scenarios = []
    scenario_types = list(SCENARIO_TEMPLATES.keys())

    for _ in range(count):
        scenario_type = random.choice(scenario_types)
        customer_name = random.choice(customer_names)
        agent_name = random.choice(agent_names)

        customer, agent = create_scenario(
            scenario_type=scenario_type,
            customer_name=customer_name,
            agent_name=agent_name,
            company_name=company_name,
            compliance_rate=compliance_rate
        )
        scenarios.append((customer, agent))

    return scenarios

# COMMAND ----------

# Example: Generate a batch of 5 insurance call transcripts

# Generate random insurance scenarios
scenarios = generate_random_scenarios(
    count=5,
    company_name="SafeGuard Insurance",
    compliance_rate=0.9  # 90% follow all compliance steps
)

# Generate transcripts (this will use parallel execution)
transcripts = generate_batch(
    scenarios,
    customer_models=["claude-sonnet-4-5"],
    agent_models=["gpt-5-2"],
    config=TranscriptConfig(
        outlier_probability=0.1,  # 10% chance of extra-long calls
        outlier_duration_minutes=25.0
    ),
    max_workers=2  # Adjust based on your endpoint capacity
)

print(f"\nGenerated {len(transcripts)} transcripts")
for t in transcripts:
    print(f"  - {t.transcript_id}: {t.customer_persona.problem_category} ({t.call_duration_minutes} min, {t.resolution_status})")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save to Delta Table

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, StringType, IntegerType, FloatType, ArrayType

# Convert transcripts to Spark DataFrame
def transcripts_to_dataframe(transcripts: list[GeneratedTranscript]):
    """Convert transcripts to a Spark DataFrame."""
    data = [t.to_dict() for t in transcripts]
    
    # For simplicity, we'll flatten the structure
    flat_data = []
    for t in data:
        flat_t = {k: v for k, v in t.items() if k != "turns"}
        flat_t["turns_json"] = json.dumps(t["turns"])
        flat_data.append(flat_t)
    
    return spark.createDataFrame(flat_data)

# Create DataFrame
df = transcripts_to_dataframe(transcripts)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save to Delta table
# COMMAND ----------

catalog = "fins_genai"
schema = "call_center"
table_name = "customer_call_transcripts"

df.write.mode("append").saveAsTable(f"{catalog}.{schema}.{table_name}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Advanced: Custom Persona Builder

# COMMAND ----------

def build_custom_persona(
    # Customer attributes
    customer_name: str,
    customer_issue: str,
    customer_context: str = "",
    emotional_state: str = "frustrated",
    communication_style: str = "verbose",

    # Agent attributes
    agent_name: str = "Representative",
    company_name: str = "SafeGuard Insurance",
    department: str = "Customer Service",
    custom_policies: Optional[list[str]] = None,
    custom_steps: Optional[list[str]] = None,
    custom_actions: Optional[list[str]] = None,
    compliance_rate: float = 0.9
) -> tuple[CustomerPersona, AgentPersona]:
    """
    Build fully custom personas for specialized insurance scenarios.

    Example use cases:
    - Specific insurance types (life, health, commercial)
    - Company-specific policies and procedures
    - Unusual or edge-case claim situations

    Args:
        customer_name: Customer's name
        customer_issue: Description of the customer's problem
        customer_context: Background information about the customer
        emotional_state: Customer's emotional state
        communication_style: Customer's communication style
        agent_name: Agent's name
        company_name: Insurance company name
        department: Agent's department
        custom_policies: Custom company policies for the agent
        custom_steps: Custom troubleshooting steps
        custom_actions: Custom available actions
        compliance_rate: Rate at which agent follows compliance (0.0-1.0)
    """

    customer = CustomerPersona(
        name=customer_name,
        problem_category="Custom",
        problem_description=customer_issue,
        emotional_state=emotional_state,
        communication_style=communication_style,
        background_info=customer_context
    )

    agent = AgentPersona(
        name=agent_name,
        company_name=company_name,
        department=department,
        policies=custom_policies or ["Follow standard insurance claim procedures"],
        troubleshooting_steps=custom_steps or ["Address customer's concern", "Provide resolution"],
        available_actions=custom_actions or ["Standard insurance support actions"],
        compliance_rate=compliance_rate
    )

    return customer, agent


# Example: Life insurance claim scenario
life_insurance_customer, life_insurance_agent = build_custom_persona(
    customer_name="Margaret Thompson",
    customer_issue="""
    Your spouse passed away 3 weeks ago and you're calling to file a life insurance
    claim. You have the death certificate and policy number. This is an extremely
    difficult time and you're unsure of all the steps involved in the claims process.
    You need to understand the timeline and what documentation is required.
    """,
    customer_context="You are 62 years old and have been the policy beneficiary for 25 years.",
    emotional_state="anxious",
    communication_style="verbose",

    agent_name="Patricia",
    company_name="SafeGuard Insurance",
    department="Life Claims",
    custom_policies=[
        "Handle with extra sensitivity and empathy",
        "Verify beneficiary status before discussing claim details",
        "Clearly explain all required documentation",
        "Offer to send claim forms via mail or email",
        "Provide direct callback number for follow-up"
    ],
    custom_steps=[
        "Express condolences appropriately",
        "Verify beneficiary identity (name, DOB, relationship to insured)",
        "Confirm policy number and coverage amount",
        "Explain required documents (death certificate, claim form)",
        "Describe the claims process timeline",
        "Offer multiple ways to submit documentation"
    ],
    custom_actions=[
        "File life insurance claim",
        "Send claim forms to beneficiary",
        "Assign dedicated claims specialist",
        "Schedule follow-up call",
        "Expedite claim processing when appropriate"
    ],
    compliance_rate=1.0  # Always follow full compliance for sensitive claims
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary & Recommendations
# MAGIC
# MAGIC ### Current Implementation
# MAGIC - Multi-agent turn-by-turn generation using Databricks Foundation Model APIs
# MAGIC - **6 Insurance-specific scenarios**: Auto accident claims, policy adjustments, home damage claims, claim status inquiries, new policy inquiries, billing/payment issues
# MAGIC - Configurable personas with emotional states and communication styles
# MAGIC - **Compliance tracking**: 90% follow all compliance steps, 10% miss some (configurable)
# MAGIC - **Follow-up detection**: Automatically detects if calls require follow-up actions
# MAGIC - **Duration outliers**: 10% chance of generating extra-long calls (25+ min)
# MAGIC - Word count targeting for realistic call durations (5-20 min)
# MAGIC - Pre-built scenario templates + custom persona builder
# MAGIC - Batch generation with parallel execution
# MAGIC - Delta table export for downstream use
# MAGIC
# MAGIC ### Compliance Steps Tracked
# MAGIC 1. Call recording notice
# MAGIC 2. Professional greeting with introduction
# MAGIC 3. Customer identity verification (policy number, name, DOB)
# MAGIC 4. Clear explanation of actions/next steps
# MAGIC 5. Closing with callback number
# MAGIC
# MAGIC ### Output Schema
# MAGIC Each transcript includes:
# MAGIC - `transcript_id`: Unique identifier (CLM-YYYYMMDDHHMMSS-XXXX)
# MAGIC - `call_duration_minutes`: Estimated call duration
# MAGIC - `resolution_status`: resolved, partially_resolved, escalated, unresolved
# MAGIC - `requires_followup`: Boolean indicating if follow-up is needed
# MAGIC - `followup_reason`: Reason for follow-up (if applicable)
# MAGIC - `turns`: Array with speaker labels (speaker, speaker_name, speaker_role)
# MAGIC
# MAGIC ### Downstream Use Cases
# MAGIC - **Customer satisfaction scoring**: Use transcripts to train/evaluate satisfaction models
# MAGIC - **Agent performance evaluation**: Score politeness, compliance adherence, call efficiency
# MAGIC - **Compliance monitoring**: Detect missing compliance steps
# MAGIC - **Call duration analysis**: Identify outliers and efficiency opportunities
# MAGIC
# MAGIC ### Additional Recommendations
# MAGIC
# MAGIC 1. **Model Diversity**: Use different model combinations to add variety:
# MAGIC    - Claude + Llama produces more diverse conversations
# MAGIC    - Same model for both can create more coherent but potentially repetitive outputs
# MAGIC
# MAGIC 2. **Quality Control**:
# MAGIC    - Add a validation step to filter out low-quality transcripts
# MAGIC    - Check for minimum turn count, word distribution, natural endings
# MAGIC    - Consider using a separate LLM to rate transcript quality
# MAGIC
# MAGIC 3. **Scaling**:
# MAGIC    - For large-scale generation, use Databricks Jobs with parallel tasks
# MAGIC    - Consider rate limits on Foundation Model APIs
# MAGIC    - Use checkpointing to resume interrupted batch jobs
# MAGIC
# MAGIC 4. **Augmentation**:
# MAGIC    - Add speech disfluencies programmatically (um, uh, pauses)
# MAGIC    - Inject hold music/wait time markers
# MAGIC    - Add background noise annotations for audio synthesis
# MAGIC
# MAGIC 5. **Evaluation**:
# MAGIC    - Compare synthetic transcripts against real transcripts (if available)
# MAGIC    - Use embedding similarity to measure distribution coverage
# MAGIC    - Human evaluation for realism scoring