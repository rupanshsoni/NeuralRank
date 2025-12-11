"""
NeuralRank — Query Understanding

Combines intent classification, named-entity extraction, and query
expansion to enrich raw user queries before they reach the retrieval stage.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class QueryIntent:
    """Enriched query representation produced by the QueryProcessor."""

    query: str
    intent: str  # navigational, informational, transactional, commercial
    confidence: float
    entities: Dict[str, str]
    tokens: List[str]
    expanded_queries: List[str]


class IntentClassifier:
    """
    Rule-based intent classifier that assigns one of four intent labels
    (navigational, informational, transactional, commercial) to a query
    using keyword-signal matching.
    """

    def __init__(self, config: dict):
        self.config = config
        self.query_config = config["query"]["understanding"]
        self.labels = self.query_config.get("intent_classifier", {}).get(
            "labels", ["navigational", "informational", "transactional", "commercial"]
        )

    def classify(self, query: str) -> Tuple[str, float]:
        """Return the predicted intent label and confidence score."""
        query_lower = query.lower()

        navigational_signals = ["login", "sign in", "homepage", "official", "website", "go to"]
        transactional_signals = ["buy", "order", "purchase", "price", "cost", "cheap", "discount", "deal"]
        commercial_signals = ["best", "top", "review", "compare", "vs", "versus", "recommend"]
        informational_signals = ["how", "what", "why", "when", "where", "tutorial", "guide", "learn", "define"]

        query_lower = query.lower()
        for signal in navigational_signals:
            if signal in query_lower:
                return "navigational", 0.85

        for signal in transactional_signals:
            if signal in query_lower:
                return "transactional", 0.80

        for signal in commercial_signals:
            if signal in query_lower:
                return "commercial", 0.75

        for signal in informational_signals:
            if signal in query_lower:
                return "informational", 0.85

        if len(query.split()) <= 2:
            return "navigational", 0.60

        return "informational", 0.50

    def classify_batch(self, queries: List[str]) -> List[Tuple[str, float]]:
        """Classify a batch of queries and return (intent, confidence) pairs."""
        return [self.classify(q) for q in queries]


class EntityExtractor:
    """
    Extracts named entities from a query.  Uses spaCy when available,
    otherwise falls back to a lightweight regex-based approach.
    """

    def __init__(self, config: dict):
        self.config = config
        self._nlp = None

    @property
    def nlp(self):
        if self._nlp is None and self.config["query"]["understanding"].get("entity_extraction", {}).get("use_spacy"):
            import spacy
            try:
                self._nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.warning("spaCy model not found, using regex fallback")
        return self._nlp

    def extract(self, query: str) -> Dict[str, str]:
        """Return a dict mapping entity types to their text spans."""
        entities = {}

        if self.nlp:
            doc = self.nlp(query)
            for ent in doc.ents:
                entities[ent.label_] = ent.text
        else:
            patterns = {
                "PRODUCT": r'\b(iphone|macbook|galaxy|pixel|thinkpad|surface)\b',
                "BRAND": r'\b(apple|samsung|google|microsoft|amazon|sony|nike|adidas)\b',
                "CATEGORY": r'\b(laptop|phone|shoes|books|electronics|clothing)\b',
                "LOCATION": r'\b(USA|UK|NYC|London|Paris|Tokyo|Berlin)\b',
            }
            for entity_type, pattern in patterns.items():
                match = re.search(pattern, query, re.IGNORECASE)
                if match:
                    entities[entity_type] = match.group(0)

        return entities


class QueryExpander:
    """Expands a query with synonyms to improve recall at retrieval time."""

    def __init__(self, config: dict):
        self.config = config
        self.expand_config = config["query"]["processing"].get("query_expansion", {})

    def expand(self, query: str, intent: str) -> List[str]:
        """Generate synonym-based query expansions."""
        expansions = [query]

        if not self.expand_config.get("enabled", False):
            return expansions

        synonyms = {
            "laptop": ["notebook", "computer", "macbook", "thinkpad"],
            "phone": ["smartphone", "mobile", "iphone", "android"],
            "shoes": ["sneakers", "footwear", "boots"],
            "buy": ["purchase", "order", "get"],
            "cheap": ["affordable", "budget", "inexpensive", "low-cost"],
            "best": ["top", "highest-rated", "popular", "recommended"],
        }

        query_lower = query.lower()
        for word, syns in synonyms.items():
            if word in query_lower:
                for syn in syns[:self.expand_config.get("top_k", 5)]:
                    expanded = query.lower().replace(word, syn)
                    if expanded != query_lower:
                        expansions.append(expanded)

        return expansions[:self.expand_config.get("top_k", 5)]


class QueryProcessor:
    """
    Orchestrates the full query-understanding pipeline: normalisation →
    intent classification → entity extraction → query expansion.
    """

    def __init__(self, config: dict):
        self.config = config
        self.intent_classifier = IntentClassifier(config)
        self.entity_extractor = EntityExtractor(config)
        self.query_expander = QueryExpander(config)
        self.process_config = config["query"]["processing"]

    def process(self, raw_query: str) -> QueryIntent:
        """Run the full query-understanding pipeline and return an enriched QueryIntent."""
        query = raw_query.strip()

        if self.process_config.get("lowercase", True):
            query = query.lower()

        if self.process_config.get("remove_stopwords", True):
            stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
                         "to", "for", "of", "and", "or", "it", "its", "this", "that",
                         "with", "as", "be", "by", "from", "has", "have", "not"}
            tokens = [t for t in query.split() if t not in stopwords]
        else:
            tokens = query.split()

        intent, confidence = self.intent_classifier.classify(query)
        entities = self.entity_extractor.extract(query)
        expanded = self.query_expander.expand(query, intent)

        return QueryIntent(
            query=raw_query,
            intent=intent,
            confidence=confidence,
            entities=entities,
            tokens=tokens,
            expanded_queries=expanded,
        )
