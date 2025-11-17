"""
NLP Symptom Analysis Engine
Uses spaCy, medical NER, and knowledge graphs
"""
import spacy
import re
import uuid
import logging
from typing import Dict, List, Tuple, Optional, Set
from datetime import datetime
from collections import defaultdict
import json
import os

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class MedicalKnowledgeGraph:
    """Medical knowledge graph for symptom-condition mapping"""

    def __init__(self):
        """Initialize knowledge graph"""
        self.symptom_to_conditions = self._build_knowledge_base()
        self.condition_info = self._build_condition_database()
        self.symptom_synonyms = self._build_synonym_map()

    def _build_knowledge_base(self) -> Dict[str, List[Dict]]:
        """Build symptom-to-condition mappings"""
        # This is a simplified knowledge base
        # In production, this would be loaded from SNOMED CT, UMLS, or similar
        knowledge_base = {
            # Respiratory symptoms
            "fever": [
                {"condition": "Pneumonia", "weight": 0.7, "specificity": 0.5},
                {"condition": "COVID-19", "weight": 0.75, "specificity": 0.6},
                {"condition": "Influenza", "weight": 0.8, "specificity": 0.6},
                {"condition": "Bronchitis", "weight": 0.6, "specificity": 0.4}
            ],
            "cough": [
                {"condition": "Pneumonia", "weight": 0.8, "specificity": 0.6},
                {"condition": "COVID-19", "weight": 0.7, "specificity": 0.5},
                {"condition": "Bronchitis", "weight": 0.85, "specificity": 0.7},
                {"condition": "Asthma", "weight": 0.7, "specificity": 0.6}
            ],
            "dyspnea": [
                {"condition": "Pneumonia", "weight": 0.85, "specificity": 0.8},
                {"condition": "COVID-19", "weight": 0.8, "specificity": 0.7},
                {"condition": "Heart Failure", "weight": 0.75, "specificity": 0.7},
                {"condition": "Pulmonary Embolism", "weight": 0.8, "specificity": 0.75}
            ],
            "shortness of breath": [
                {"condition": "Pneumonia", "weight": 0.85, "specificity": 0.8},
                {"condition": "COVID-19", "weight": 0.8, "specificity": 0.7},
                {"condition": "Asthma", "weight": 0.75, "specificity": 0.7}
            ],
            "chest pain": [
                {"condition": "Pneumonia", "weight": 0.6, "specificity": 0.5},
                {"condition": "Myocardial Infarction", "weight": 0.85, "specificity": 0.8},
                {"condition": "Pulmonary Embolism", "weight": 0.7, "specificity": 0.6}
            ],
            # Cardiovascular
            "palpitations": [
                {"condition": "Atrial Fibrillation", "weight": 0.8, "specificity": 0.7},
                {"condition": "Anxiety Disorder", "weight": 0.6, "specificity": 0.4}
            ],
            # Gastrointestinal
            "nausea": [
                {"condition": "Gastroenteritis", "weight": 0.75, "specificity": 0.6},
                {"condition": "Food Poisoning", "weight": 0.7, "specificity": 0.5},
                {"condition": "Appendicitis", "weight": 0.5, "specificity": 0.4}
            ],
            "vomiting": [
                {"condition": "Gastroenteritis", "weight": 0.8, "specificity": 0.7},
                {"condition": "Food Poisoning", "weight": 0.75, "specificity": 0.6}
            ],
            "diarrhea": [
                {"condition": "Gastroenteritis", "weight": 0.85, "specificity": 0.8},
                {"condition": "Food Poisoning", "weight": 0.8, "specificity": 0.7},
                {"condition": "Inflammatory Bowel Disease", "weight": 0.6, "specificity": 0.5}
            ],
            "abdominal pain": [
                {"condition": "Appendicitis", "weight": 0.8, "specificity": 0.7},
                {"condition": "Gastroenteritis", "weight": 0.6, "specificity": 0.5}
            ],
            # Neurological
            "headache": [
                {"condition": "Migraine", "weight": 0.7, "specificity": 0.6},
                {"condition": "Tension Headache", "weight": 0.75, "specificity": 0.6},
                {"condition": "Meningitis", "weight": 0.5, "specificity": 0.4}
            ],
            "dizziness": [
                {"condition": "Vertigo", "weight": 0.8, "specificity": 0.7},
                {"condition": "Hypotension", "weight": 0.6, "specificity": 0.5}
            ],
            # Dermatological
            "rash": [
                {"condition": "Eczema", "weight": 0.7, "specificity": 0.6},
                {"condition": "Psoriasis", "weight": 0.6, "specificity": 0.5},
                {"condition": "Allergic Reaction", "weight": 0.65, "specificity": 0.5}
            ],
            "itching": [
                {"condition": "Eczema", "weight": 0.75, "specificity": 0.6},
                {"condition": "Allergic Reaction", "weight": 0.7, "specificity": 0.6}
            ],
            # General
            "fatigue": [
                {"condition": "Anemia", "weight": 0.7, "specificity": 0.5},
                {"condition": "Hypothyroidism", "weight": 0.65, "specificity": 0.5},
                {"condition": "Depression", "weight": 0.6, "specificity": 0.4}
            ],
            "weight loss": [
                {"condition": "Hyperthyroidism", "weight": 0.7, "specificity": 0.6},
                {"condition": "Diabetes Mellitus", "weight": 0.65, "specificity": 0.6},
                {"condition": "Malignancy", "weight": 0.6, "specificity": 0.5}
            ]
        }

        return knowledge_base

    def _build_condition_database(self) -> Dict[str, Dict]:
        """Build condition information database"""
        return {
            "Pneumonia": {
                "icd10": "J18.9",
                "prevalence": "Common",
                "severity": "Moderate to High",
                "description": "Infection of the lungs causing inflammation"
            },
            "COVID-19": {
                "icd10": "U07.1",
                "prevalence": "Variable",
                "severity": "Mild to Severe",
                "description": "Viral respiratory illness caused by SARS-CoV-2"
            },
            "Influenza": {
                "icd10": "J11.1",
                "prevalence": "Common (seasonal)",
                "severity": "Mild to Moderate",
                "description": "Viral infection affecting respiratory system"
            },
            "Bronchitis": {
                "icd10": "J40",
                "prevalence": "Common",
                "severity": "Mild to Moderate",
                "description": "Inflammation of bronchial tubes"
            },
            "Asthma": {
                "icd10": "J45.9",
                "prevalence": "Common",
                "severity": "Chronic",
                "description": "Chronic inflammatory airway disease"
            },
            "Heart Failure": {
                "icd10": "I50.9",
                "prevalence": "Common in elderly",
                "severity": "High",
                "description": "Heart unable to pump blood effectively"
            },
            "Myocardial Infarction": {
                "icd10": "I21.9",
                "prevalence": "Common",
                "severity": "High/Emergency",
                "description": "Heart attack due to blocked coronary artery"
            },
            "Gastroenteritis": {
                "icd10": "K52.9",
                "prevalence": "Very Common",
                "severity": "Mild to Moderate",
                "description": "Inflammation of stomach and intestines"
            },
            "Appendicitis": {
                "icd10": "K35.80",
                "prevalence": "Common",
                "severity": "High/Surgical",
                "description": "Inflammation of the appendix"
            },
            "Migraine": {
                "icd10": "G43.9",
                "prevalence": "Common",
                "severity": "Moderate",
                "description": "Recurrent severe headaches"
            }
        }

    def _build_synonym_map(self) -> Dict[str, str]:
        """Build symptom synonym mappings"""
        return {
            # Respiratory
            "breathlessness": "dyspnea",
            "shortness of breath": "dyspnea",
            "difficulty breathing": "dyspnea",
            "sob": "dyspnea",
            "persistent cough": "cough",
            "dry cough": "cough",
            "productive cough": "cough",
            "high temperature": "fever",
            "pyrexia": "fever",
            "elevated temperature": "fever",

            # Pain
            "stomach pain": "abdominal pain",
            "belly pain": "abdominal pain",
            "tummy ache": "abdominal pain",

            # Gastrointestinal
            "throwing up": "vomiting",
            "emesis": "vomiting",
            "loose stools": "diarrhea",
            "stomach upset": "nausea",

            # General
            "tiredness": "fatigue",
            "exhaustion": "fatigue",
            "weakness": "fatigue",
            "lightheadedness": "dizziness",
            "vertigo": "dizziness",

            # Dermatological
            "skin rash": "rash",
            "hives": "rash",
            "pruritus": "itching"
        }

    def normalize_symptom(self, symptom: str) -> str:
        """Normalize symptom using synonym mapping"""
        symptom_lower = symptom.lower().strip()
        return self.symptom_synonyms.get(symptom_lower, symptom_lower)

    def get_conditions_for_symptoms(self, symptoms: List[str]) -> Dict[str, Dict]:
        """
        Get possible conditions for given symptoms

        Args:
            symptoms: List of symptom terms

        Returns:
            Dictionary of conditions with aggregated scores
        """
        condition_scores = defaultdict(lambda: {
            "score": 0.0,
            "matched_symptoms": [],
            "specificity": 0.0,
            "count": 0
        })

        # Normalize symptoms
        normalized_symptoms = [self.normalize_symptom(s) for s in symptoms]

        # Aggregate scores
        for symptom in normalized_symptoms:
            if symptom in self.symptom_to_conditions:
                for condition_data in self.symptom_to_conditions[symptom]:
                    condition = condition_data["condition"]
                    weight = condition_data["weight"]
                    specificity = condition_data["specificity"]

                    condition_scores[condition]["score"] += weight
                    condition_scores[condition]["matched_symptoms"].append(symptom)
                    condition_scores[condition]["specificity"] += specificity
                    condition_scores[condition]["count"] += 1

        # Calculate averages and confidence
        results = {}
        for condition, data in condition_scores.items():
            count = data["count"]
            avg_specificity = data["specificity"] / count if count > 0 else 0

            # Confidence combines score and specificity
            # More symptoms matched = higher confidence
            base_confidence = min(data["score"] / (len(normalized_symptoms) + 1), 1.0)
            confidence = (base_confidence * 0.7) + (avg_specificity * 0.3)

            results[condition] = {
                "confidence": round(confidence, 3),
                "matched_symptoms": list(set(data["matched_symptoms"])),
                "symptom_count": count
            }

        return results


class NLPSymptomAnalyzer:
    """Main NLP symptom analysis service"""

    def __init__(self):
        """Initialize NLP analyzer"""
        try:
            # Load spaCy model
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.warning("spaCy model not found. Using blank model.")
                self.nlp = spacy.blank("en")

            # Initialize knowledge graph
            self.knowledge_graph = MedicalKnowledgeGraph()

            # Add custom medical entity ruler
            self._add_medical_patterns()

            logger.info("NLP Symptom Analyzer initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing NLP analyzer: {e}")
            raise

    def _add_medical_patterns(self):
        """Add custom medical term patterns"""
        if "entity_ruler" not in self.nlp.pipe_names:
            ruler = self.nlp.add_pipe("entity_ruler", before="ner" if "ner" in self.nlp.pipe_names else None)

            patterns = [
                # Respiratory
                {"label": "SYMPTOM", "pattern": [{"LOWER": "shortness"}, {"LOWER": "of"}, {"LOWER": "breath"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "chest"}, {"LOWER": "pain"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "persistent"}, {"LOWER": "cough"}]},
                {"label": "SYMPTOM", "pattern": [{"LOWER": "difficulty"}, {"LOWER": "breathing"}]},

                # Single word symptoms
                {"label": "SYMPTOM", "pattern": "fever"},
                {"label": "SYMPTOM", "pattern": "cough"},
                {"label": "SYMPTOM", "pattern": "fatigue"},
                {"label": "SYMPTOM", "pattern": "nausea"},
                {"label": "SYMPTOM", "pattern": "vomiting"},
                {"label": "SYMPTOM", "pattern": "diarrhea"},
                {"label": "SYMPTOM", "pattern": "headache"},
                {"label": "SYMPTOM", "pattern": "dizziness"},
                {"label": "SYMPTOM", "pattern": "rash"},
                {"label": "SYMPTOM", "pattern": "itching"},

                # Medical terms
                {"label": "SYMPTOM", "pattern": "dyspnea"},
                {"label": "SYMPTOM", "pattern": "pyrexia"},
                {"label": "SYMPTOM", "pattern": "palpitations"},
            ]

            ruler.add_patterns(patterns)

    def extract_symptoms(self, text: str) -> List[Dict]:
        """
        Extract symptom entities from text

        Args:
            text: Input symptom description

        Returns:
            List of extracted symptoms with metadata
        """
        doc = self.nlp(text)
        symptoms = []

        # Extract using entity recognition
        for ent in doc.ents:
            if ent.label_ == "SYMPTOM":
                normalized = self.knowledge_graph.normalize_symptom(ent.text)
                symptoms.append({
                    "term": ent.text,
                    "normalized_term": normalized,
                    "confidence": 0.9,
                    "start": ent.start_char,
                    "end": ent.end_char
                })

        # Also extract using keyword matching for common symptoms
        common_symptoms = [
            "fever", "cough", "pain", "ache", "fatigue", "nausea",
            "vomiting", "diarrhea", "headache", "dizziness", "rash",
            "shortness of breath", "chest pain", "abdominal pain"
        ]

        text_lower = text.lower()
        for symptom in common_symptoms:
            if symptom in text_lower and not any(s["normalized_term"] == symptom for s in symptoms):
                normalized = self.knowledge_graph.normalize_symptom(symptom)
                symptoms.append({
                    "term": symptom,
                    "normalized_term": normalized,
                    "confidence": 0.85,
                    "start": text_lower.index(symptom),
                    "end": text_lower.index(symptom) + len(symptom)
                })

        return symptoms

    async def analyze_symptoms(
        self,
        symptoms: str,
        duration: Optional[str] = None,
        severity: Optional[str] = None,
        age: Optional[int] = None,
        gender: Optional[str] = None
    ) -> Dict:
        """
        Analyze symptoms and return possible conditions

        Args:
            symptoms: Text description of symptoms
            duration: How long symptoms have persisted
            severity: Severity level
            age: Patient age
            gender: Patient gender

        Returns:
            Analysis results dictionary
        """
        try:
            # Extract symptoms
            extracted_symptoms = self.extract_symptoms(symptoms)

            # Get symptom terms
            symptom_terms = [s["normalized_term"] for s in extracted_symptoms]

            # Get possible conditions from knowledge graph
            condition_matches = self.knowledge_graph.get_conditions_for_symptoms(symptom_terms)

            # Build response
            possible_conditions = []
            for condition, data in sorted(
                condition_matches.items(),
                key=lambda x: x[1]["confidence"],
                reverse=True
            ):
                # Get condition info
                condition_info = self.knowledge_graph.condition_info.get(condition, {})

                # Determine risk level
                risk_level = self._determine_risk_level(
                    condition,
                    data["confidence"],
                    severity,
                    condition_info.get("severity", "")
                )

                possible_conditions.append({
                    "condition": condition,
                    "confidence": data["confidence"],
                    "risk_level": risk_level,
                    "matched_symptoms": data["matched_symptoms"],
                    "prevalence": condition_info.get("prevalence", "Unknown"),
                    "icd10_code": condition_info.get("icd10")
                })

            # Generate recommendations
            recommendations = self._generate_recommendations(
                possible_conditions,
                severity,
                duration
            )

            # Format extracted symptoms
            formatted_symptoms = [
                {
                    "term": s["term"],
                    "normalized_term": s["normalized_term"],
                    "confidence": s["confidence"],
                    "snomed_code": None  # Would be populated with real SNOMED integration
                }
                for s in extracted_symptoms
            ]

            analysis_id = str(uuid.uuid4())

            return {
                "analysis_id": analysis_id,
                "timestamp": datetime.utcnow(),
                "extracted_symptoms": formatted_symptoms,
                "possible_conditions": possible_conditions[:5],  # Top 5
                "recommendations": recommendations
            }

        except Exception as e:
            logger.error(f"Error in symptom analysis: {e}", exc_info=True)
            raise

    def _determine_risk_level(
        self,
        condition: str,
        confidence: float,
        severity: Optional[str],
        condition_severity: str
    ) -> str:
        """Determine risk level"""
        emergency_conditions = [
            "Myocardial Infarction",
            "Pulmonary Embolism",
            "Appendicitis"
        ]

        if condition in emergency_conditions:
            return "high"

        high_severity_conditions = ["Pneumonia", "Heart Failure", "COVID-19"]

        if condition in high_severity_conditions and confidence >= 0.7:
            return "high"
        elif confidence >= 0.6:
            return "medium"
        else:
            return "low"

    def _generate_recommendations(
        self,
        possible_conditions: List[Dict],
        severity: Optional[str],
        duration: Optional[str]
    ) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []

        if not possible_conditions:
            recommendations.append("Symptoms are non-specific")
            recommendations.append("Monitor symptoms and consult doctor if they worsen")
            return recommendations

        top_condition = possible_conditions[0]
        risk_level = top_condition["risk_level"]

        # Emergency conditions
        emergency_conditions = ["Myocardial Infarction", "Pulmonary Embolism", "Appendicitis"]

        if top_condition["condition"] in emergency_conditions:
            recommendations.append("🚨 EMERGENCY: Seek immediate medical attention")
            recommendations.append("Call emergency services (911)")
            recommendations.append("Do not drive yourself to the hospital")
            return recommendations

        # High risk
        if risk_level == "high" or severity == "severe":
            recommendations.append("⚠️ HIGH RISK: Seek medical attention within 24 hours")
            recommendations.append("Contact your healthcare provider immediately")
            recommendations.append("Monitor symptoms closely")

        # Medium risk
        elif risk_level == "medium":
            recommendations.append("Schedule medical consultation within 1-3 days")
            recommendations.append("Monitor symptoms for any worsening")
            recommendations.append("Keep a symptom diary")

        # Low risk
        else:
            recommendations.append("Symptoms suggest low-risk conditions")
            recommendations.append("Monitor symptoms for 2-3 days")
            recommendations.append("Consult doctor if symptoms persist or worsen")

        # Condition-specific recommendations
        if "Pneumonia" in top_condition["condition"]:
            recommendations.append("Consider chest X-ray")
            recommendations.append("Stay hydrated and rest")
        elif "Gastroenteritis" in top_condition["condition"]:
            recommendations.append("Stay hydrated with electrolyte solutions")
            recommendations.append("Follow BRAT diet (bananas, rice, applesauce, toast)")

        return recommendations
