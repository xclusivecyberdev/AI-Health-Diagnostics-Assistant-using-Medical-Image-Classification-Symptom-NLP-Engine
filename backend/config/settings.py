"""
Application configuration settings
"""
from pydantic_settings import BaseSettings
from typing import List, Optional
from functools import lru_cache
import os


class Settings(BaseSettings):
    """Application settings"""

    # Application
    app_name: str = "AI Health Diagnostics Assistant"
    app_version: str = "1.0.0"
    environment: str = "development"
    debug: bool = True

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_prefix: str = "/api/v1"
    allowed_origins: str = "http://localhost:3000,http://localhost:8000"

    # Security
    secret_key: str = "change-this-secret-key-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    encryption_key: str = "change-this-encryption-key-32-bytes"

    # Database
    database_url: str = "postgresql://healthai:password@localhost:5432/healthdiagnostics"
    redis_url: str = "redis://localhost:6379/0"

    # File Storage
    upload_dir: str = "./data/uploads"
    model_dir: str = "./data/models"
    result_dir: str = "./data/results"
    max_upload_size: int = 10485760  # 10MB

    # Model Configuration
    default_image_model: str = "resnet50"
    default_nlp_model: str = "spacy_medical"
    confidence_threshold: float = 0.5
    high_risk_threshold: float = 0.7

    # Model Paths
    chest_xray_model_path: str = "./data/models/resnet50_chest_xray.pth"
    retinal_model_path: str = "./data/models/resnet50_retinal.pth"
    skin_lesion_model_path: str = "./data/models/efficientnet_skin.pth"
    nlp_model_path: str = "./data/models/symptom_classifier"

    # Medical Knowledge Base
    snomed_db_path: str = "./data/knowledge/snomed_ct.db"
    icd10_db_path: str = "./data/knowledge/icd10.db"
    knowledge_graph_path: str = "./data/knowledge/medical_kg.json"

    # Logging
    log_level: str = "INFO"
    log_file: str = "./logs/app.log"

    # Monitoring
    enable_metrics: bool = True
    metrics_port: int = 9090

    # Privacy & Compliance
    enable_anonymization: bool = True
    data_retention_days: int = 90
    audit_log_enabled: bool = True

    # Rate Limiting
    rate_limit_per_minute: int = 30
    rate_limit_per_hour: int = 500

    # GPU Configuration
    use_gpu: bool = True
    gpu_device_id: int = 0

    # External APIs
    umls_api_key: Optional[str] = None

    class Config:
        env_file = ".env"
        case_sensitive = False

    @property
    def allowed_origins_list(self) -> List[str]:
        """Parse allowed origins into list"""
        return [origin.strip() for origin in self.allowed_origins.split(",")]

    @property
    def is_production(self) -> bool:
        """Check if running in production"""
        return self.environment.lower() == "production"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


# Create necessary directories
def initialize_directories():
    """Create required directories if they don't exist"""
    settings = get_settings()
    directories = [
        settings.upload_dir,
        settings.model_dir,
        settings.result_dir,
        os.path.dirname(settings.log_file),
        os.path.join(settings.result_dir, "heatmaps"),
        os.path.join(settings.upload_dir, "images"),
        os.path.join(settings.upload_dir, "temp"),
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
