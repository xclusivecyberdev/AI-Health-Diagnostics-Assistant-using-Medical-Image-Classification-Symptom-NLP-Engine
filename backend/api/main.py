"""
Main FastAPI application
"""
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
from typing import Optional, List
import logging
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import get_settings, initialize_directories
from services.image_classifier import ImageClassifierService
from services.nlp_analyzer import NLPSymptomAnalyzer
from services.multi_modal_fusion import MultiModalFusion
from services.security import SecurityService
from utils.logger import setup_logging
from api.models import (
    ImageAnalysisResponse,
    SymptomAnalysisRequest,
    SymptomAnalysisResponse,
    CombinedAnalysisResponse,
    HealthCheckResponse
)

# Initialize settings
settings = get_settings()
initialize_directories()
setup_logging(settings.log_level, settings.log_file)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    logger.info("Starting AI Health Diagnostics Assistant...")
    logger.info(f"Environment: {settings.environment}")
    logger.info(f"GPU Enabled: {settings.use_gpu}")

    # Initialize services
    app.state.image_classifier = ImageClassifierService()
    app.state.nlp_analyzer = NLPSymptomAnalyzer()
    app.state.multi_modal = MultiModalFusion(
        app.state.image_classifier,
        app.state.nlp_analyzer
    )
    app.state.security = SecurityService()

    logger.info("All services initialized successfully")

    yield

    # Cleanup
    logger.info("Shutting down application...")


# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-powered health diagnostics assistant for medical image analysis and symptom evaluation",
    lifespan=lifespan,
    docs_url=f"{settings.api_prefix}/docs",
    redoc_url=f"{settings.api_prefix}/redoc",
    openapi_url=f"{settings.api_prefix}/openapi.json"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Disclaimer middleware
@app.middleware("http")
async def add_disclaimer_header(request, call_next):
    """Add medical disclaimer to all responses"""
    response = await call_next(request)
    response.headers["X-Medical-Disclaimer"] = (
        "This is not medical advice. Consult healthcare professionals."
    )
    return response


# Health check endpoint
@app.get(f"{settings.api_prefix}/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint"""
    return HealthCheckResponse(
        status="healthy",
        version=settings.app_version,
        environment=settings.environment
    )


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with disclaimer"""
    return {
        "message": "AI Health Diagnostics Assistant API",
        "version": settings.app_version,
        "disclaimer": "⚠️ THIS IS NOT A MEDICAL DIAGNOSIS TOOL. This application provides AI-powered preliminary risk indicators for educational purposes only. Always consult qualified healthcare professionals for medical advice.",
        "docs": f"{settings.api_prefix}/docs"
    }


# Image analysis endpoint
@app.post(f"{settings.api_prefix}/analyze/image", response_model=ImageAnalysisResponse)
async def analyze_image(
    image: UploadFile = File(...),
    image_type: str = Form(...),
    patient_id: Optional[str] = Form(None)
):
    """
    Analyze medical image for potential conditions

    Args:
        image: Medical image file (JPEG, PNG)
        image_type: Type of medical image (chest_xray, retinal_scan, skin_lesion)
        patient_id: Optional anonymized patient identifier

    Returns:
        Analysis results with predictions, confidence scores, and recommendations
    """
    try:
        logger.info(f"Analyzing {image_type} image: {image.filename}")

        # Validate image type
        if image_type not in ["chest_xray", "retinal_scan", "skin_lesion"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid image_type. Must be: chest_xray, retinal_scan, or skin_lesion"
            )

        # Validate file type
        if not image.content_type.startswith("image/"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File must be an image (JPEG, PNG)"
            )

        # Read image file
        image_data = await image.read()

        # Validate file size
        if len(image_data) > settings.max_upload_size:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File size exceeds maximum of {settings.max_upload_size} bytes"
            )

        # Anonymize patient ID if provided
        if patient_id and settings.enable_anonymization:
            patient_id = app.state.security.anonymize_id(patient_id)

        # Perform analysis
        result = await app.state.image_classifier.analyze_image(
            image_data=image_data,
            image_type=image_type,
            filename=image.filename
        )

        logger.info(f"Image analysis completed: {result['analysis_id']}")

        return ImageAnalysisResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing image: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error analyzing image: {str(e)}"
        )


# Symptom analysis endpoint
@app.post(f"{settings.api_prefix}/analyze/symptoms", response_model=SymptomAnalysisResponse)
async def analyze_symptoms(request: SymptomAnalysisRequest):
    """
    Analyze text-based symptoms for potential conditions

    Args:
        request: Symptom analysis request with symptoms text, duration, and severity

    Returns:
        Analysis results with extracted symptoms, possible conditions, and recommendations
    """
    try:
        logger.info(f"Analyzing symptoms: {request.symptoms[:50]}...")

        # Perform NLP analysis
        result = await app.state.nlp_analyzer.analyze_symptoms(
            symptoms=request.symptoms,
            duration=request.duration,
            severity=request.severity,
            age=request.age,
            gender=request.gender
        )

        logger.info(f"Symptom analysis completed: {result['analysis_id']}")

        return SymptomAnalysisResponse(**result)

    except Exception as e:
        logger.error(f"Error analyzing symptoms: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error analyzing symptoms: {str(e)}"
        )


# Combined multi-modal analysis
@app.post(f"{settings.api_prefix}/analyze/combined", response_model=CombinedAnalysisResponse)
async def analyze_combined(
    image: UploadFile = File(...),
    image_type: str = Form(...),
    symptoms: str = Form(...),
    duration: Optional[str] = Form(None),
    severity: Optional[str] = Form(None),
    patient_id: Optional[str] = Form(None)
):
    """
    Combined multi-modal analysis of medical image and symptoms

    Args:
        image: Medical image file
        image_type: Type of medical image
        symptoms: Text description of symptoms
        duration: How long symptoms have persisted
        severity: Severity level (mild, moderate, severe)
        patient_id: Optional anonymized patient identifier

    Returns:
        Combined analysis with integrated findings from both modalities
    """
    try:
        logger.info(f"Performing multi-modal analysis: {image_type} + symptoms")

        # Read image
        image_data = await image.read()

        # Validate file size
        if len(image_data) > settings.max_upload_size:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File size exceeds maximum of {settings.max_upload_size} bytes"
            )

        # Anonymize patient ID
        if patient_id and settings.enable_anonymization:
            patient_id = app.state.security.anonymize_id(patient_id)

        # Perform combined analysis
        result = await app.state.multi_modal.analyze_combined(
            image_data=image_data,
            image_type=image_type,
            symptoms=symptoms,
            duration=duration,
            severity=severity,
            filename=image.filename
        )

        logger.info(f"Multi-modal analysis completed: {result['analysis_id']}")

        return CombinedAnalysisResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in multi-modal analysis: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error in multi-modal analysis: {str(e)}"
        )


# Get heatmap image
@app.get(f"{settings.api_prefix}/results/{{analysis_id}}/heatmap")
async def get_heatmap(analysis_id: str):
    """Retrieve Grad-CAM heatmap for image analysis"""
    try:
        heatmap_path = os.path.join(settings.result_dir, "heatmaps", f"{analysis_id}_heatmap.png")

        if not os.path.exists(heatmap_path):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Heatmap not found"
            )

        return FileResponse(heatmap_path, media_type="image/png")

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving heatmap: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving heatmap"
        )


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "disclaimer": "This is not medical advice. Consult healthcare professionals."
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "disclaimer": "This is not medical advice. Consult healthcare professionals."
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )
