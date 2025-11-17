"""
Medical Image Classification Service
Supports ResNet, EfficientNet with transfer learning
"""
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import numpy as np
import cv2
import io
import os
import uuid
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class GradCAM:
    """Gradient-weighted Class Activation Mapping for model explainability"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        """Save forward pass activations"""
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        """Save backward pass gradients"""
        self.gradients = grad_output[0].detach()

    def generate_heatmap(self, input_image: torch.Tensor, class_idx: int) -> np.ndarray:
        """
        Generate Grad-CAM heatmap

        Args:
            input_image: Input tensor
            class_idx: Target class index

        Returns:
            Heatmap as numpy array
        """
        # Forward pass
        output = self.model(input_image)

        # Zero gradients
        self.model.zero_grad()

        # Backward pass for target class
        class_score = output[0, class_idx]
        class_score.backward()

        # Get gradients and activations
        gradients = self.gradients.cpu().numpy()[0]
        activations = self.activations.cpu().numpy()[0]

        # Calculate weights
        weights = np.mean(gradients, axis=(1, 2))

        # Generate heatmap
        heatmap = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            heatmap += w * activations[i]

        # Apply ReLU
        heatmap = np.maximum(heatmap, 0)

        # Normalize
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap


class MedicalImageClassifier:
    """Base medical image classifier"""

    def __init__(self, model_path: str, num_classes: int, model_type: str = "resnet50"):
        self.device = torch.device("cuda" if settings.use_gpu and torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        self.num_classes = num_classes

        # Load model
        self.model = self._load_model(model_path, num_classes)
        self.model.to(self.device)
        self.model.eval()

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        logger.info(f"Initialized {model_type} on {self.device}")

    def _load_model(self, model_path: str, num_classes: int):
        """Load pre-trained model"""
        if self.model_type == "resnet50":
            model = models.resnet50(pretrained=False)
            num_features = model.fc.in_features
            model.fc = nn.Linear(num_features, num_classes)
        elif self.model_type == "efficientnet":
            model = models.efficientnet_b0(pretrained=False)
            num_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_features, num_classes)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        # Load weights if available
        if os.path.exists(model_path):
            try:
                state_dict = torch.load(model_path, map_location=self.device)
                model.load_state_dict(state_dict)
                logger.info(f"Loaded model weights from {model_path}")
            except Exception as e:
                logger.warning(f"Could not load model weights: {e}. Using random initialization.")
        else:
            logger.warning(f"Model file not found: {model_path}. Using random initialization.")

        return model

    def predict(self, image: Image.Image) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Make prediction on image

        Args:
            image: PIL Image

        Returns:
            Tuple of (probabilities, input_tensor)
        """
        # Preprocess
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1).cpu().numpy()[0]

        return probabilities, input_tensor

    def get_grad_cam_layer(self):
        """Get target layer for Grad-CAM"""
        if self.model_type == "resnet50":
            return self.model.layer4[-1]
        elif self.model_type == "efficientnet":
            return self.model.features[-1]
        else:
            raise ValueError(f"Grad-CAM not supported for {self.model_type}")


class ImageClassifierService:
    """Main image classification service"""

    # Class labels for different image types
    CHEST_XRAY_CLASSES = ["Normal", "Pneumonia"]
    RETINAL_CLASSES = ["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]
    SKIN_LESION_CLASSES = [
        "Melanocytic nevi",
        "Melanoma",
        "Benign keratosis",
        "Basal cell carcinoma",
        "Actinic keratoses",
        "Vascular lesions",
        "Dermatofibroma"
    ]

    def __init__(self):
        """Initialize classifiers for different image types"""
        self.classifiers = {}

        # Initialize chest X-ray classifier
        try:
            self.classifiers["chest_xray"] = {
                "model": MedicalImageClassifier(
                    settings.chest_xray_model_path,
                    len(self.CHEST_XRAY_CLASSES),
                    "resnet50"
                ),
                "classes": self.CHEST_XRAY_CLASSES
            }
        except Exception as e:
            logger.error(f"Failed to initialize chest X-ray classifier: {e}")

        # Initialize retinal scan classifier
        try:
            self.classifiers["retinal_scan"] = {
                "model": MedicalImageClassifier(
                    settings.retinal_model_path,
                    len(self.RETINAL_CLASSES),
                    "resnet50"
                ),
                "classes": self.RETINAL_CLASSES
            }
        except Exception as e:
            logger.error(f"Failed to initialize retinal classifier: {e}")

        # Initialize skin lesion classifier
        try:
            self.classifiers["skin_lesion"] = {
                "model": MedicalImageClassifier(
                    settings.skin_lesion_model_path,
                    len(self.SKIN_LESION_CLASSES),
                    "efficientnet"
                ),
                "classes": self.SKIN_LESION_CLASSES
            }
        except Exception as e:
            logger.error(f"Failed to initialize skin lesion classifier: {e}")

        logger.info(f"Initialized {len(self.classifiers)} image classifiers")

    async def analyze_image(
        self,
        image_data: bytes,
        image_type: str,
        filename: str
    ) -> Dict:
        """
        Analyze medical image

        Args:
            image_data: Raw image bytes
            image_type: Type of image (chest_xray, retinal_scan, skin_lesion)
            filename: Original filename

        Returns:
            Analysis results dictionary
        """
        try:
            # Load image
            image = Image.open(io.BytesIO(image_data)).convert("RGB")

            # Get classifier
            if image_type not in self.classifiers:
                raise ValueError(f"No classifier available for {image_type}")

            classifier_info = self.classifiers[image_type]
            model = classifier_info["model"]
            classes = classifier_info["classes"]

            # Make prediction
            probabilities, input_tensor = model.predict(image)

            # Generate predictions list
            predictions = []
            for idx, class_name in enumerate(classes):
                confidence = float(probabilities[idx])
                if confidence > settings.confidence_threshold:
                    risk_level = self._determine_risk_level(class_name, confidence)
                    predictions.append({
                        "condition": class_name,
                        "confidence": confidence,
                        "risk_level": risk_level,
                        "description": self._get_condition_description(class_name)
                    })

            # Sort by confidence
            predictions.sort(key=lambda x: x["confidence"], reverse=True)

            # Generate Grad-CAM heatmap
            analysis_id = str(uuid.uuid4())
            heatmap_url = None

            if predictions:
                top_class_idx = np.argmax(probabilities)
                heatmap_path = await self._generate_gradcam(
                    model,
                    input_tensor,
                    image,
                    top_class_idx,
                    analysis_id
                )
                if heatmap_path:
                    heatmap_url = f"{settings.api_prefix}/results/{analysis_id}/heatmap"

            # Generate recommendations
            recommendations = self._generate_recommendations(predictions, image_type)

            return {
                "analysis_id": analysis_id,
                "timestamp": datetime.utcnow(),
                "image_type": image_type,
                "predictions": predictions,
                "heatmap_url": heatmap_url,
                "recommendations": recommendations
            }

        except Exception as e:
            logger.error(f"Error in image analysis: {e}", exc_info=True)
            raise

    async def _generate_gradcam(
        self,
        model: MedicalImageClassifier,
        input_tensor: torch.Tensor,
        original_image: Image.Image,
        class_idx: int,
        analysis_id: str
    ) -> Optional[str]:
        """Generate and save Grad-CAM heatmap"""
        try:
            # Get target layer
            target_layer = model.get_grad_cam_layer()

            # Create Grad-CAM
            grad_cam = GradCAM(model.model, target_layer)

            # Generate heatmap
            heatmap = grad_cam.generate_heatmap(input_tensor, class_idx)

            # Resize heatmap to match original image
            heatmap_resized = cv2.resize(heatmap, (original_image.width, original_image.height))

            # Convert to colormap
            heatmap_colored = cv2.applyColorMap(
                (heatmap_resized * 255).astype(np.uint8),
                cv2.COLORMAP_JET
            )

            # Overlay on original image
            original_np = np.array(original_image.convert("RGB"))
            overlay = cv2.addWeighted(original_np, 0.6, heatmap_colored, 0.4, 0)

            # Save heatmap
            heatmap_path = os.path.join(settings.result_dir, "heatmaps", f"{analysis_id}_heatmap.png")
            cv2.imwrite(heatmap_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

            logger.info(f"Generated Grad-CAM heatmap: {heatmap_path}")
            return heatmap_path

        except Exception as e:
            logger.error(f"Error generating Grad-CAM: {e}", exc_info=True)
            return None

    def _determine_risk_level(self, condition: str, confidence: float) -> str:
        """Determine risk level based on condition and confidence"""
        high_risk_conditions = [
            "Pneumonia", "Melanoma", "Basal cell carcinoma",
            "Severe DR", "Proliferative DR"
        ]

        if any(high_risk in condition for high_risk in high_risk_conditions):
            if confidence >= settings.high_risk_threshold:
                return "high"
            elif confidence >= settings.confidence_threshold:
                return "medium"

        if confidence >= settings.high_risk_threshold:
            return "medium"

        return "low"

    def _get_condition_description(self, condition: str) -> str:
        """Get brief description of condition"""
        descriptions = {
            "Pneumonia": "Lung infection causing inflammation of air sacs",
            "Normal": "No significant abnormalities detected",
            "Melanoma": "Serious form of skin cancer",
            "No DR": "No diabetic retinopathy detected",
            "Mild DR": "Early stage diabetic retinopathy",
            "Moderate DR": "Progressive diabetic retinopathy",
            "Severe DR": "Advanced diabetic retinopathy",
            "Proliferative DR": "Most advanced stage of diabetic retinopathy"
        }
        return descriptions.get(condition, "Medical condition detected")

    def _generate_recommendations(self, predictions: List[Dict], image_type: str) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []

        if not predictions:
            recommendations.append("Image quality insufficient for confident analysis")
            recommendations.append("Consider retaking the image with better quality")
            return recommendations

        top_prediction = predictions[0]
        risk_level = top_prediction["risk_level"]

        if risk_level == "high":
            recommendations.append("⚠️ HIGH RISK: Seek immediate medical attention")
            recommendations.append("Schedule urgent consultation with a healthcare provider")
            recommendations.append("Share these results with your doctor")
        elif risk_level == "medium":
            recommendations.append("Schedule medical consultation within 1-2 weeks")
            recommendations.append("Monitor symptoms closely")
            recommendations.append("Share results with healthcare provider")
        else:
            recommendations.append("Results appear normal or low risk")
            recommendations.append("Continue routine health monitoring")
            recommendations.append("Consult healthcare provider if symptoms develop")

        # Image-specific recommendations
        if image_type == "chest_xray" and "Pneumonia" in top_prediction["condition"]:
            recommendations.append("Request laboratory tests (CBC, blood culture)")
            recommendations.append("Monitor temperature and breathing")
        elif image_type == "retinal_scan" and "DR" in top_prediction["condition"]:
            recommendations.append("Schedule comprehensive eye examination")
            recommendations.append("Ensure diabetes management is optimal")
        elif image_type == "skin_lesion":
            recommendations.append("Schedule dermatology examination")
            recommendations.append("Avoid sun exposure to affected area")

        return recommendations
