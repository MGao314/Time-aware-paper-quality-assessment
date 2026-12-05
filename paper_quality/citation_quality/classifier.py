"""Interpretable citation-function baseline with explicit unknowns."""

import re


# Specific reuse patterns take precedence over broader language in a context.
_RULES = (
    ("deep_use", r"\b(?:extend(?:ed|s)?|adapt(?:ed|s)?|reproduc(?:e|ed)|reimplement(?:ed|s)?)\b"
                 r".{0,80}\b(?:proof|approach|method|framework|algorithm|analysis|result)s?\b"),
    ("method", r"\b(?:us(?:e|ed|ing)|adopt(?:ed|s)?|follow(?:ed|s)?|appl(?:y|ied))\b"
               r".{0,80}\b(?:method|protocol|algorithm|procedure|estimator|dataset|tool)s?\b"),
    ("result", r"\b(?:confirm|compare|replicat|support|contradict|match)\w*\b"
               r".{0,80}\b(?:result|finding|estimate|conclusion)s?\b"),
    ("review_mention", r"\b(?:survey|review|overview)\b"),
    ("background", r"\b(?:background|prior work|previous work|related work|context|see also)\b"),
)
_PATTERNS = tuple((label, re.compile(pattern, re.I | re.S)) for label, pattern in _RULES)


def classify_context(context: str) -> str:
    for label, pattern in _PATTERNS:
        if pattern.search(context):
            return label
    return "unknown"
