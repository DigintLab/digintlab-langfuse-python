"""Optional Presidio dependencies, loaded only when a policy selects PII entities."""

from functools import cache

from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NoOpNlpEngine
from presidio_analyzer.predefined_recognizers import EmailRecognizer
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig
from presidio_anonymizer.entities import RecognizerResult as AnonymizerRecognizerResult
from tldextract import TLDExtract

from digintlab_langfuse.redaction import SensitiveDataRedactionConfig


@cache
def analyzer() -> AnalyzerEngine:
    """Use bundled suffix data to keep email detection offline."""
    domain_extractor = TLDExtract(cache_dir=None, suffix_list_urls=())

    class OfflineEmailRecognizer(EmailRecognizer):
        def __init__(self) -> None:
            super().__init__(name="OfflineEmailRecognizer")

        def validate_result(self, pattern_text: str) -> bool:
            return domain_extractor(pattern_text).fqdn != ""

    nlp_engine = NoOpNlpEngine(models=[{"lang_code": "en", "model_name": "no-op"}])
    engine = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
    engine.registry.remove_recognizer("EmailRecognizer", language="en")
    engine.registry.add_recognizer(OfflineEmailRecognizer())
    return engine


_anonymizer = AnonymizerEngine()  # type: ignore[no-untyped-call]


def redact_pii(value: str, config: SensitiveDataRedactionConfig) -> str:
    results = analyzer().analyze(
        text=value,
        language="en",
        entities=sorted(config.pii_entities),
        score_threshold=config.pii_score_threshold,
    )
    if not results:
        return value
    anonymizer_results = [
        AnonymizerRecognizerResult(entity_type=result.entity_type, start=result.start, end=result.end, score=result.score) for result in results
    ]
    operators = {"DEFAULT": OperatorConfig("replace", {"new_value": config.replacement})}
    return _anonymizer.anonymize(text=value, analyzer_results=anonymizer_results, operators=operators).text
