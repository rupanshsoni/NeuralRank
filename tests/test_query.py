"""Unit tests for query understanding — intent classification and entity extraction."""

import pytest
from query.understanding.query_understanding import IntentClassifier, EntityExtractor


class TestIntentClassifier:
    @pytest.fixture
    def config(self):
        return {"query": {"understanding": {"intent_classifier": {"labels": ["navigational", "informational", "transactional"]}}}}

    def test_transactional(self, config):
        classifier = IntentClassifier(config)
        intent, conf = classifier.classify("buy cheap laptop")
        assert intent == "transactional"
        assert conf > 0.5

    def test_informational(self, config):
        classifier = IntentClassifier(config)
        intent, conf = classifier.classify("how to train a neural network")
        assert intent == "informational"


class TestEntityExtractor:
    @pytest.fixture
    def config(self):
        return {"query": {"understanding": {"entity_extraction": {"use_spacy": False}}}}

    def test_extract_brand(self, config):
        extractor = EntityExtractor(config)
        entities = extractor.extract("best apple laptop 2024")
        assert len(entities) > 0
