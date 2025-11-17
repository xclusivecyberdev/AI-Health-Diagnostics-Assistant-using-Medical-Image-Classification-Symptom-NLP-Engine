"""
Multi-Modal Fusion Service
Combines image and symptom analysis for comprehensive assessment
"""
import logging
import uuid
from typing import Dict, List, Optional
from datetime import datetime

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class MultiModalFusion:
    """Fuses image and symptom analysis for integrated diagnosis"""

    def __init__(self, image_classifier, nlp_analyzer):
        """
        Initialize multi-modal fusion

        Args:
            image_classifier: ImageClassifierService instance
            nlp_analyzer: NLPSymptomAnalyzer instance
        """
        self.image_classifier = image_classifier
        self.nlp_analyzer = nlp_analyzer

        # Condition correlation rules
        self.correlation_rules = self._build_correlation_rules()

        logger.info("Multi-Modal Fusion service initialized")

    def _build_correlation_rules(self) -> Dict[str, Dict]:
        """
        Build rules for correlating image and symptom findings

        Returns:
            Dictionary of correlation rules
        """
        return {
            "Pneumonia": {
                "image_conditions": ["Pneumonia"],
                "symptom_conditions": ["Pneumonia", "COVID-19", "Bronchitis"],
                "supporting_symptoms": ["fever", "cough", "dyspnea", "chest pain"],
                "correlation_weight": 0.85
            },
            "COVID-19": {
                "image_conditions": ["Pneumonia"],
                "symptom_conditions": ["COVID-19", "Pneumonia", "Influenza"],
                "supporting_symptoms": ["fever", "cough", "dyspnea", "fatigue"],
                "correlation_weight": 0.8
            },
            "Diabetic Retinopathy": {
                "image_conditions": ["Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"],
                "symptom_conditions": ["Diabetes Mellitus"],
                "supporting_symptoms": ["blurred vision", "vision loss"],
                "correlation_weight": 0.9
            },
            "Melanoma": {
                "image_conditions": ["Melanoma"],
                "symptom_conditions": ["Malignancy"],
                "supporting_symptoms": ["skin lesion", "changing mole"],
                "correlation_weight": 0.85
            }
        }

    async def analyze_combined(
        self,
        image_data: bytes,
        image_type: str,
        symptoms: str,
        duration: Optional[str] = None,
        severity: Optional[str] = None,
        filename: str = "image"
    ) -> Dict:
        """
        Perform combined multi-modal analysis

        Args:
            image_data: Raw image bytes
            image_type: Type of medical image
            symptoms: Text description of symptoms
            duration: Symptom duration
            severity: Symptom severity
            filename: Image filename

        Returns:
            Combined analysis results
        """
        try:
            logger.info("Starting multi-modal analysis")

            # Perform image analysis
            image_results = await self.image_classifier.analyze_image(
                image_data=image_data,
                image_type=image_type,
                filename=filename
            )

            # Perform symptom analysis
            symptom_results = await self.nlp_analyzer.analyze_symptoms(
                symptoms=symptoms,
                duration=duration,
                severity=severity
            )

            # Fuse results
            combined_assessment = self._fuse_analyses(
                image_results,
                symptom_results,
                image_type
            )

            # Generate combined recommendations
            recommendations = self._generate_combined_recommendations(
                combined_assessment,
                image_results,
                symptom_results
            )

            # Generate explanations
            explanations = self._generate_explanations(
                combined_assessment,
                image_results,
                symptom_results
            )

            # Calculate confidence breakdown
            confidence_breakdown = {
                "image_confidence": self._average_confidence(image_results["predictions"]),
                "symptom_confidence": self._average_confidence(symptom_results["possible_conditions"]),
                "correlation_score": combined_assessment["correlation_score"],
                "overall_confidence": combined_assessment["confidence"]
            }

            analysis_id = str(uuid.uuid4())

            return {
                "analysis_id": analysis_id,
                "timestamp": datetime.utcnow(),
                "combined_assessment": combined_assessment,
                "recommendations": recommendations,
                "explanations": explanations,
                "heatmap_url": image_results.get("heatmap_url"),
                "confidence_breakdown": confidence_breakdown
            }

        except Exception as e:
            logger.error(f"Error in multi-modal analysis: {e}", exc_info=True)
            raise

    def _fuse_analyses(
        self,
        image_results: Dict,
        symptom_results: Dict,
        image_type: str
    ) -> Dict:
        """
        Fuse image and symptom analyses

        Args:
            image_results: Image analysis results
            symptom_results: Symptom analysis results
            image_type: Type of medical image

        Returns:
            Combined assessment dictionary
        """
        # Extract predictions
        image_predictions = image_results["predictions"]
        symptom_conditions = symptom_results["possible_conditions"]

        # Find correlated conditions
        correlations = self._calculate_correlations(
            image_predictions,
            symptom_conditions
        )

        if not correlations:
            # No strong correlation, use image findings as primary
            if image_predictions:
                primary = image_predictions[0]
                return {
                    "primary_diagnosis": primary["condition"],
                    "confidence": primary["confidence"] * 0.7,  # Lower confidence due to lack of correlation
                    "risk_level": primary["risk_level"],
                    "image_findings": image_predictions,
                    "symptom_findings": symptom_conditions,
                    "correlation_score": 0.3,
                    "supporting_evidence": [
                        f"Image analysis detected: {primary['condition']}",
                        "Symptoms do not strongly correlate with image findings"
                    ]
                }
            else:
                # Use symptom findings
                primary = symptom_conditions[0] if symptom_conditions else None
                if primary:
                    return {
                        "primary_diagnosis": primary["condition"],
                        "confidence": primary["confidence"] * 0.6,
                        "risk_level": primary["risk_level"],
                        "image_findings": [],
                        "symptom_findings": symptom_conditions,
                        "correlation_score": 0.2,
                        "supporting_evidence": [
                            "Image analysis inconclusive",
                            f"Symptoms suggest: {primary['condition']}"
                        ]
                    }

        # Use strongest correlation
        best_correlation = max(correlations, key=lambda x: x["combined_score"])

        # Calculate combined confidence
        combined_confidence = self._calculate_combined_confidence(
            best_correlation["image_confidence"],
            best_correlation["symptom_confidence"],
            best_correlation["correlation_score"]
        )

        # Determine overall risk level
        risk_level = self._determine_combined_risk(
            best_correlation["image_risk"],
            best_correlation["symptom_risk"],
            combined_confidence
        )

        # Build supporting evidence
        evidence = []
        evidence.append(
            f"Image analysis: {best_correlation['condition']} "
            f"(confidence: {best_correlation['image_confidence']:.2f})"
        )
        evidence.append(
            f"Symptom analysis: {best_correlation['condition']} "
            f"(confidence: {best_correlation['symptom_confidence']:.2f})"
        )
        evidence.append(
            f"Strong correlation between image and symptom findings "
            f"(correlation: {best_correlation['correlation_score']:.2f})"
        )

        if best_correlation.get("matched_symptoms"):
            evidence.append(
                f"Supporting symptoms: {', '.join(best_correlation['matched_symptoms'])}"
            )

        return {
            "primary_diagnosis": best_correlation["condition"],
            "confidence": combined_confidence,
            "risk_level": risk_level,
            "image_findings": image_predictions,
            "symptom_findings": symptom_conditions,
            "correlation_score": best_correlation["correlation_score"],
            "supporting_evidence": evidence
        }

    def _calculate_correlations(
        self,
        image_predictions: List[Dict],
        symptom_conditions: List[Dict]
    ) -> List[Dict]:
        """Calculate correlations between image and symptom findings"""
        correlations = []

        for img_pred in image_predictions:
            for symp_cond in symptom_conditions:
                # Check if conditions match or are related
                correlation_score = self._get_correlation_score(
                    img_pred["condition"],
                    symp_cond["condition"]
                )

                if correlation_score > 0.5:
                    combined_score = (
                        img_pred["confidence"] * 0.4 +
                        symp_cond["confidence"] * 0.4 +
                        correlation_score * 0.2
                    )

                    correlations.append({
                        "condition": img_pred["condition"],
                        "image_confidence": img_pred["confidence"],
                        "symptom_confidence": symp_cond["confidence"],
                        "correlation_score": correlation_score,
                        "combined_score": combined_score,
                        "image_risk": img_pred["risk_level"],
                        "symptom_risk": symp_cond["risk_level"],
                        "matched_symptoms": symp_cond.get("matched_symptoms", [])
                    })

        return correlations

    def _get_correlation_score(self, image_condition: str, symptom_condition: str) -> float:
        """Get correlation score between image and symptom conditions"""
        # Exact match
        if image_condition.lower() == symptom_condition.lower():
            return 1.0

        # Check correlation rules
        for condition, rules in self.correlation_rules.items():
            if (image_condition in rules["image_conditions"] and
                symptom_condition in rules["symptom_conditions"]):
                return rules["correlation_weight"]

        # Partial match
        if image_condition.lower() in symptom_condition.lower() or \
           symptom_condition.lower() in image_condition.lower():
            return 0.7

        return 0.0

    def _calculate_combined_confidence(
        self,
        image_conf: float,
        symptom_conf: float,
        correlation: float
    ) -> float:
        """Calculate combined confidence score"""
        # Weighted average with correlation boost
        base_confidence = (image_conf * 0.45 + symptom_conf * 0.45 + correlation * 0.1)

        # Boost if both modalities are confident
        if image_conf > 0.7 and symptom_conf > 0.7:
            base_confidence = min(base_confidence * 1.15, 1.0)

        return round(base_confidence, 3)

    def _determine_combined_risk(
        self,
        image_risk: str,
        symptom_risk: str,
        confidence: float
    ) -> str:
        """Determine combined risk level"""
        risk_values = {"low": 1, "medium": 2, "high": 3}

        # Use higher risk level
        max_risk = max(risk_values.get(image_risk, 1), risk_values.get(symptom_risk, 1))

        # Boost if confidence is high
        if confidence >= 0.8 and max_risk >= 2:
            max_risk = 3

        # Convert back to string
        for risk_str, risk_val in risk_values.items():
            if risk_val == max_risk:
                return risk_str

        return "medium"

    def _generate_combined_recommendations(
        self,
        combined_assessment: Dict,
        image_results: Dict,
        symptom_results: Dict
    ) -> List[str]:
        """Generate combined recommendations"""
        recommendations = []
        risk_level = combined_assessment["risk_level"]
        confidence = combined_assessment["confidence"]
        correlation = combined_assessment["correlation_score"]

        # Emergency cases
        if risk_level == "high" and confidence >= 0.75:
            recommendations.append("🚨 HIGH RISK: Seek immediate medical attention")
            recommendations.append("Multiple diagnostic modalities indicate serious condition")
            recommendations.append("Do not delay medical consultation")

        elif risk_level == "high":
            recommendations.append("⚠️ HIGH RISK: Urgent medical evaluation needed")
            recommendations.append("Schedule appointment within 24 hours")

        elif risk_level == "medium":
            recommendations.append("Moderate risk detected - medical consultation recommended")
            recommendations.append("Schedule appointment within 2-3 days")

        else:
            recommendations.append("Low risk - monitor symptoms")
            recommendations.append("Consult healthcare provider if symptoms worsen")

        # Correlation-based recommendations
        if correlation >= 0.8:
            recommendations.append(
                "Image and symptom analyses are highly correlated, "
                "strengthening diagnostic confidence"
            )
        elif correlation < 0.5:
            recommendations.append(
                "Image and symptom findings show weak correlation - "
                "comprehensive medical evaluation recommended"
            )

        # Add specific recommendations from individual analyses
        if image_results.get("recommendations"):
            recommendations.extend(image_results["recommendations"][:2])

        return list(set(recommendations))  # Remove duplicates

    def _generate_explanations(
        self,
        combined_assessment: Dict,
        image_results: Dict,
        symptom_results: Dict
    ) -> Dict:
        """Generate explanations for AI decisions"""
        image_explanation = None
        if image_results["predictions"]:
            top_img = image_results["predictions"][0]
            image_explanation = (
                f"Image analysis detected {top_img['condition']} with "
                f"{top_img['confidence']:.1%} confidence. "
                f"Grad-CAM heatmap highlights the regions of interest that influenced this prediction."
            )

        symptom_explanation = None
        if symptom_results["possible_conditions"]:
            top_symp = symptom_results["possible_conditions"][0]
            matched = ", ".join(top_symp.get("matched_symptoms", [])[:3])
            symptom_explanation = (
                f"Symptom analysis identified {top_symp['condition']} as the most likely condition "
                f"based on symptoms: {matched}. "
                f"Confidence: {top_symp['confidence']:.1%}"
            )

        fusion_rationale = (
            f"Multi-modal fusion combined image and symptom analyses with a "
            f"correlation score of {combined_assessment['correlation_score']:.1%}. "
            f"The final diagnosis of {combined_assessment['primary_diagnosis']} "
            f"has an overall confidence of {combined_assessment['confidence']:.1%} "
            f"based on evidence from both modalities."
        )

        return {
            "image_explanation": image_explanation,
            "symptom_explanation": symptom_explanation,
            "fusion_rationale": fusion_rationale
        }

    def _average_confidence(self, predictions: List[Dict]) -> float:
        """Calculate average confidence from predictions"""
        if not predictions:
            return 0.0

        total = sum(p.get("confidence", 0) for p in predictions)
        return round(total / len(predictions), 3)
