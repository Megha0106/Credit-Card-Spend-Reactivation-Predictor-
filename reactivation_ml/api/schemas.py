"""Request/response schemas for the inference API (good API design: typed I/O)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Validated input for a single dormant credit-card customer."""

    Customer_Age: int = Field(..., ge=18, le=100, examples=[45])
    Gender: str = Field(..., examples=["M"])
    Dependent_count: int = Field(..., ge=0, examples=[3])
    Education_Level: str = Field(..., examples=["Graduate"])
    Marital_Status: str = Field(..., examples=["Married"])
    Income_Category: str = Field(..., examples=["$60K - $80K"])
    Card_Category: str = Field(..., examples=["Blue"])
    Months_on_book: int = Field(..., ge=0, examples=[39])
    Total_Relationship_Count: int = Field(..., ge=0, examples=[5])
    Contacts_Count_12_mon: int = Field(..., ge=0, examples=[3])
    Credit_Limit: float = Field(..., gt=0, examples=[12691.0])
    Total_Revolving_Bal: float = Field(..., ge=0, examples=[777])
    Avg_Open_To_Buy: float = Field(..., ge=0, examples=[11914.0])
    Total_Amt_Chng_Q4_Q1: float = Field(..., ge=0, examples=[1.335])
    Total_Trans_Amt: float = Field(..., ge=0, examples=[1144])
    Total_Trans_Ct: int = Field(..., ge=0, examples=[42])
    Total_Ct_Chng_Q4_Q1: float = Field(..., ge=0, examples=[1.625])
    Avg_Utilization_Ratio: float = Field(..., ge=0, le=1, examples=[0.061])


class PredictionResponse(BaseModel):
    """Model output returned to the caller."""

    reactivation_score: float = Field(..., description="Probability in [0, 1]")
    segment: str = Field(..., description="high / medium / low")


class HealthResponse(BaseModel):
    status: str
    model_trained_at: str
    n_features: int
