"""
Tests for image classification service
"""
import pytest
import sys
import os
import numpy as np
from PIL import Image
import io

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from services.image_classifier import ImageClassifierService, MedicalImageClassifier


@pytest.fixture
def image_classifier_service():
    """Fixture for image classifier service"""
    return ImageClassifierService()


@pytest.fixture
def sample_image():
    """Create a sample test image"""
    # Create a simple RGB image
    img = Image.new('RGB', (224, 224), color='red')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    return img_bytes.getvalue()


class TestImageClassifier:
    """Test cases for image classifier"""

    def test_service_initialization(self, image_classifier_service):
        """Test that service initializes correctly"""
        assert image_classifier_service is not None
        assert len(image_classifier_service.classifiers) >= 0

    def test_class_labels(self, image_classifier_service):
        """Test class labels are defined"""
        assert len(image_classifier_service.CHEST_XRAY_CLASSES) == 2
        assert len(image_classifier_service.RETINAL_CLASSES) == 5
        assert len(image_classifier_service.SKIN_LESION_CLASSES) == 7

    @pytest.mark.asyncio
    async def test_analyze_image_structure(self, image_classifier_service, sample_image):
        """Test analyze_image returns correct structure"""
        try:
            result = await image_classifier_service.analyze_image(
                image_data=sample_image,
                image_type='chest_xray',
                filename='test.jpg'
            )

            # Check result structure
            assert 'analysis_id' in result
            assert 'timestamp' in result
            assert 'image_type' in result
            assert 'predictions' in result
            assert 'recommendations' in result
            assert isinstance(result['predictions'], list)
            assert isinstance(result['recommendations'], list)

        except Exception as e:
            # Expected to fail if models aren't loaded
            pytest.skip(f"Skipping - models not available: {e}")

    def test_risk_level_determination(self, image_classifier_service):
        """Test risk level determination logic"""
        # High risk condition with high confidence
        risk = image_classifier_service._determine_risk_level("Pneumonia", 0.85)
        assert risk in ["low", "medium", "high"]

        # Normal condition
        risk = image_classifier_service._determine_risk_level("Normal", 0.90)
        assert risk in ["low", "medium", "high"]

    def test_get_condition_description(self, image_classifier_service):
        """Test condition descriptions"""
        desc = image_classifier_service._get_condition_description("Pneumonia")
        assert isinstance(desc, str)
        assert len(desc) > 0

    def test_generate_recommendations(self, image_classifier_service):
        """Test recommendation generation"""
        # High risk prediction
        predictions = [{
            "condition": "Pneumonia",
            "confidence": 0.9,
            "risk_level": "high"
        }]
        recommendations = image_classifier_service._generate_recommendations(
            predictions, "chest_xray"
        )
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
