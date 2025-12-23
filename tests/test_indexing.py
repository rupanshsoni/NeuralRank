"""Unit tests for the inverted index and document model."""

import pytest
from indexing.inverted_index.inverted_index import InvertedIndex, Document


class TestInvertedIndex:
    @pytest.fixture
    def config(self):
        return {
            "indexing": {"inverted_index": {"stopwords_filter": True}},
            "retrieval": {"bm25": {"field_weights": {"title": 3.0, "body": 1.0}}},
        }

    def test_add_and_search(self, config):
        index = InvertedIndex(config)
        index.add_document(Document(1, {"title": "test document", "body": "this is a test"}))
        index.add_document(Document(2, {"title": "another doc", "body": "completely different content"}))
        results = index.search("test", top_k=10)
        assert len(results) >= 1
        assert results[0][0] == 1

    def test_bm25_scoring(self, config):
        index = InvertedIndex(config)
        index.add_document(Document(1, {"title": "cat dog", "body": "cat dog mouse"}))
        index.add_document(Document(2, {"title": "elephant", "body": "elephant tiger lion"}))
        results = index.search("cat", top_k=10)
        assert results[0][0] == 1


class TestDocument:
    def test_create(self):
        doc = Document(1, {"title": "test"}, {"source": "web"}, timestamp=100.0)
        assert doc.doc_id == 1
        assert doc.fields["title"] == "test"
        assert doc.metadata["source"] == "web"
        assert doc.timestamp == 100.0
