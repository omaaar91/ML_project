import re
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class GuardResult(BaseModel):
    """Result from Llama Prompt Guard 2 security check."""
    is_safe: bool
    injection_score: float = Field(ge=0.0, le=1.0)
    blocked_reason: Optional[str] = None


class RetentionPlaybook(BaseModel):
    """
    Structured, business-validated retention playbook returned by the LLM.
    Enforces strict constraints: max 25% discount, bounded urgency, and jargon-free customer SMS.
    """
    sentiment: Literal["غاضب جداً", "مستاء", "محايد", "إيجابي"] = Field(
        description="Detected emotional tone of the customer."
    )
    urgency_level: int = Field(
        ge=1, le=5,
        description="Retention urgency from 1 (low) to 5 (critical)."
    )
    root_cause: str = Field(
        min_length=5, max_length=350,
        description="Concise explanation of why the customer is at risk."
    )
    agent_talking_track: str = Field(
        min_length=10, max_length=600,
        description="Actionable guidance for the call center agent."
    )
    recommended_discount_pct: float = Field(
        ge=0.0, le=25.0,
        description="Approved retention discount percentage (strictly capped at 25%)."
    )
    sms_message: str = Field(
        min_length=10, max_length=360,
        description="Customer-facing Egyptian Arabic SMS without internal ML jargon."
    )
    crm_next_action: str = Field(
        min_length=5, max_length=250,
        description="Concrete next step to log in the CRM."
    )

    @field_validator("sms_message")
    @classmethod
    def check_no_jargon_or_cjk(cls, v: str) -> str:
        forbidden = ["churn", "lift", "apriori", "cosine", "نسبة تسرب", "معدل تسرب"]
        lower_v = v.lower()
        for term in forbidden:
            if term in lower_v:
                raise ValueError(f"Customer SMS leaked internal jargon: '{term}'")
        if re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", v):
            raise ValueError("Customer SMS contains invalid non-Arabic/CJK characters.")
        return v.strip()


class CEOCallResult(BaseModel):
    """Validated response structure for Text-to-Pandas CEO Data Chat."""
    is_safe: bool
    injection_score: float = Field(ge=0.0, le=1.0)
    pandas_expression: Optional[str] = None
    raw_result: Optional[str] = None
    executive_answer: str


class BundleOfferMessage(BaseModel):
    """Validated cross-sell offer message generated from Cosine Similarity recommendations."""
    bundle_title: str = Field(min_length=4, max_length=100)
    discount_pct: float = Field(ge=0.0, le=25.0)
    value_proposition: str = Field(min_length=10, max_length=300)
    sms_offer_message: str = Field(min_length=10, max_length=360)

    @field_validator("sms_offer_message")
    @classmethod
    def check_clean_offer_sms(cls, v: str) -> str:
        forbidden = ["cosine", "similarity", "apriori", "lift", "churn", "affinity"]
        lower_v = v.lower()
        for term in forbidden:
            if term in lower_v:
                raise ValueError(f"Offer SMS leaked internal term: '{term}'")
        if re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", v):
            raise ValueError("Offer SMS contains invalid non-Arabic/CJK characters.")
        return v.strip()
