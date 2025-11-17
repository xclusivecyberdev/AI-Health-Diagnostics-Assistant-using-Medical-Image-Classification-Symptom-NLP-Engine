"""
Pydantic models for API requests and responses
"""
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class RiskLevel(str, Enum):
    """Risk level enumeration"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ImageType(str, Enum):
    """Medical image types"""
    CHEST_XRAY = "chest_xray"
    RETINAL_SCAN = "retinal_scan"
    SKIN_LESION = "skin_lesion"


class Severity(str, Enum):
    """Symptom severity levels"""
    MILD = "mild"
    MODERATE = "moderate"
    SEVERE = "severe"


class Prediction(BaseModel):
    """Single prediction result"""
    condition: str = Field(..., description="Predicted medical condition")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score (0-1)")
    risk_level: RiskLevel = Field(..., description="Risk category")
    description: Optional[str] = Field(None, description="Condition description")
    icd10_code: Optional[str] = Field(None, description="ICD-10 code if available")


class ImageAnalysisResponse(BaseModel):
    """Response for image analysis"""
    analysis_id: str = Field(..., description="Unique analysis identifier")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    image_type: str = Field(..., description="Type of medical image analyzed")
    predictions: List[Prediction] = Field(..., description="List of predictions")
    heatmap_url: Optional[str] = Field(None, description="URL to Grad-CAM heatmap")
    recommendations: List[str] = Field(..., description="Recommended next steps")
    disclaimer: str = Field(
        default="⚠️ This is not a medical diagnosis. Consult healthcare professionals.",
        description="Medical disclaimer"
    )


class SymptomAnalysisRequest(BaseModel):
    """Request for symptom analysis"""
    symptoms: str = Field(..., min_length=3, description="Text description of symptoms")
    duration: Optional[str] = Field(None, description="How long symptoms have persisted")
    severity: Optional[Severity] = Field(None, description="Severity level")
    age: Optional[int] = Field(None, ge=0, le=120, description="Patient age")
    gender: Optional[str] = Field(None, description="Patient gender")

    @validator('symptoms')
    def validate_symptoms(cls, v):
        """Validate symptoms text"""
        if len(v.strip()) < 3:
            raise ValueError("Symptoms must be at least 3 characters long")
        return v.strip()


class ExtractedSymptom(BaseModel):
    """Extracted symptom entity"""
    term: str = Field(..., description="Symptom term")
    normalized_term: str = Field(..., description="Normalized/canonical term")
    snomed_code: Optional[str] = Field(None, description="SNOMED CT code")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Extraction confidence")


class ConditionMatch(BaseModel):
    """Matched condition from symptom analysis"""
    condition: str = Field(..., description="Condition name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Match confidence")
    risk_level: RiskLevel = Field(..., description="Risk category")
    matched_symptoms: List[str] = Field(..., description="Symptoms that matched this condition")
    prevalence: Optional[str] = Field(None, description="Condition prevalence information")
    icd10_code: Optional[str] = Field(None, description="ICD-10 code")


class SymptomAnalysisResponse(BaseModel):
    """Response for symptom analysis"""
    analysis_id: str = Field(..., description="Unique analysis identifier")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    extracted_symptoms: List[ExtractedSymptom] = Field(..., description="Extracted symptom entities")
    possible_conditions: List[ConditionMatch] = Field(..., description="Possible conditions")
    recommendations: List[str] = Field(..., description="Recommended next steps")
    disclaimer: str = Field(
        default="⚠️ This is not a medical diagnosis. Consult healthcare professionals.",
        description="Medical disclaimer"
    )


class CombinedAssessment(BaseModel):
    """Combined multi-modal assessment"""
    primary_diagnosis: str = Field(..., description="Most likely condition")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall confidence")
    risk_level: RiskLevel = Field(..., description="Overall risk level")
    image_findings: List[Prediction] = Field(..., description="Image analysis findings")
    symptom_findings: List[ConditionMatch] = Field(..., description="Symptom analysis findings")
    correlation_score: float = Field(..., ge=0.0, le=1.0, description="Image-symptom correlation")
    supporting_evidence: List[str] = Field(..., description="Supporting evidence for diagnosis")


class ExplanationDetails(BaseModel):
    """Explanation for AI decisions"""
    image_explanation: Optional[str] = Field(None, description="Explanation of image findings")
    symptom_explanation: Optional[str] = Field(None, description="Explanation of symptom matching")
    fusion_rationale: Optional[str] = Field(None, description="How modalities were combined")


class CombinedAnalysisResponse(BaseModel):
    """Response for combined multi-modal analysis"""
    analysis_id: str = Field(..., description="Unique analysis identifier")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    combined_assessment: CombinedAssessment = Field(..., description="Combined assessment")
    recommendations: List[str] = Field(..., description="Recommended next steps")
    explanations: ExplanationDetails = Field(..., description="AI decision explanations")
    heatmap_url: Optional[str] = Field(None, description="URL to Grad-CAM heatmap")
    confidence_breakdown: Optional[Dict[str, float]] = Field(None, description="Confidence breakdown")
    disclaimer: str = Field(
        default="⚠️ This is not a medical diagnosis. Consult healthcare professionals.",
        description="Medical disclaimer"
    )


class HealthCheckResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="Application version")
    environment: str = Field(..., description="Environment name")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ErrorResponse(BaseModel):
    """Error response"""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Error details")
    disclaimer: str = Field(
        default="This is not medical advice. Consult healthcare professionals.",
        description="Medical disclaimer"
    )
