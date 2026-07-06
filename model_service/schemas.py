"""Shared request/response schemas (Pydantic) used across services."""
from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    Customer_Age: int = Field(..., ge=18, le=100)
    Gender: str
    Dependent_count: int = Field(..., ge=0)
    Education_Level: str
    Marital_Status: str
    Income_Category: str
    Card_Category: str
    Months_on_book: int = Field(..., ge=0)
    Total_Relationship_Count: int = Field(..., ge=0)
    Contacts_Count_12_mon: int = Field(..., ge=0)
    Credit_Limit: float = Field(..., gt=0)
    Total_Revolving_Bal: float = Field(..., ge=0)
    Avg_Open_To_Buy: float = Field(..., ge=0)
    Total_Amt_Chng_Q4_Q1: float = Field(..., ge=0)
    Total_Trans_Amt: float = Field(..., ge=0)
    Total_Trans_Ct: int = Field(..., ge=0)
    Total_Ct_Chng_Q4_Q1: float = Field(..., ge=0)
    Avg_Utilization_Ratio: float = Field(..., ge=0, le=1)


class ReactivationResponse(BaseModel):
    reactivation_score: float
    segment: str
