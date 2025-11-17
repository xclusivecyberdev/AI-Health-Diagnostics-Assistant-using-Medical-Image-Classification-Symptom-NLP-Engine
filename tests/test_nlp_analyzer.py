"""
Tests for NLP symptom analyzer
"""
import pytest
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from services.nlp_analyzer import NLPSymptomAnalyzer, MedicalKnowledgeGraph


@pytest.fixture
def nlp_analyzer():
    """Fixture for NLP analyzer"""
    return NLPSymptomAnalyzer()


@pytest.fixture
def knowledge_graph():
    """Fixture for knowledge graph"""
    return MedicalKnowledgeGraph()


class TestMedicalKnowledgeGraph:
    """Test cases for medical knowledge graph"""

    def test_initialization(self, knowledge_graph):
        """Test knowledge graph initializes"""
        assert knowledge_graph is not None
        assert len(knowledge_graph.symptom_to_conditions) > 0
        assert len(knowledge_graph.condition_info) > 0

    def test_normalize_symptom(self, knowledge_graph):
        """Test symptom normalization"""
        normalized = knowledge_graph.normalize_symptom("shortness of breath")
        assert normalized == "dyspnea"

        normalized = knowledge_graph.normalize_symptom("fever")
        assert normalized == "fever"

    def test_get_conditions_for_symptoms(self, knowledge_graph):
        """Test condition retrieval for symptoms"""
        symptoms = ["fever", "cough", "dyspnea"]
        conditions = knowledge_graph.get_conditions_for_symptoms(symptoms)

        assert isinstance(conditions, dict)
        assert len(conditions) > 0

        # Should find pneumonia
        assert any("Pneumonia" in cond for cond in conditions.keys())


class TestNLPSymptomAnalyzer:
    """Test cases for NLP analyzer"""

    def test_initialization(self, nlp_analyzer):
        """Test analyzer initializes"""
        assert nlp_analyzer is not None
        assert nlp_analyzer.nlp is not None
        assert nlp_analyzer.knowledge_graph is not None

    def test_extract_symptoms(self, nlp_analyzer):
        """Test symptom extraction"""
        text = "I have fever, cough, and shortness of breath"
        symptoms = nlp_analyzer.extract_symptoms(text)

        assert isinstance(symptoms, list)
        # Should extract at least some symptoms
        assert len(symptoms) > 0

    @pytest.mark.asyncio
    async def test_analyze_symptoms(self, nlp_analyzer):
        """Test symptom analysis"""
        result = await nlp_analyzer.analyze_symptoms(
            symptoms="I have fever, persistent cough, and shortness of breath",
            duration="3 days",
            severity="moderate"
        )

        # Check structure
        assert 'analysis_id' in result
        assert 'timestamp' in result
        assert 'extracted_symptoms' in result
        assert 'possible_conditions' in result
        assert 'recommendations' in result

        assert isinstance(result['extracted_symptoms'], list)
        assert isinstance(result['possible_conditions'], list)
        assert isinstance(result['recommendations'], list)

    def test_determine_risk_level(self, nlp_analyzer):
        """Test risk level determination"""
        risk = nlp_analyzer._determine_risk_level(
            "Pneumonia", 0.8, "severe", "High"
        )
        assert risk in ["low", "medium", "high"]

    def test_generate_recommendations(self, nlp_analyzer):
        """Test recommendation generation"""
        conditions = [{
            "condition": "Pneumonia",
            "confidence": 0.8,
            "risk_level": "high"
        }]

        recommendations = nlp_analyzer._generate_recommendations(
            conditions, "severe", "3 days"
        )

        assert isinstance(recommendations, list)
        assert len(recommendations) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
