from __future__ import annotations

from typing import Any

from ....core.exceptions import ConfigurationError
from .arxiv import ArxivAdapter, ArxivLiteratureAdapter, ArXivAdapter
from .base import LiteratureSourceAdapter
from .crossref import CrossrefAdapter, CrossrefLiteratureAdapter
from .europe_pmc import EuropePMCAdapter, EuropePmcAdapter, EuropePMCLiteratureAdapter
from .openalex import OpenAlexAdapter, OpenAlexLiteratureAdapter
from .pubmed import PubMedAdapter, PubmedAdapter, PubMedLiteratureAdapter
from .semantic_scholar import SemanticScholarAdapter, SemanticScholarLiteratureAdapter

ADAPTERS: dict[str, type[LiteratureSourceAdapter]] = {
    "crossref": CrossrefAdapter,
    "openalex": OpenAlexAdapter,
    "pubmed": PubMedAdapter,
    "europepmc": EuropePMCAdapter,
    "arxiv": ArxivAdapter,
    "semantic_scholar": SemanticScholarAdapter,
}


def create_adapter(name: str, **kwargs: Any) -> LiteratureSourceAdapter:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in ADAPTERS:
        raise ConfigurationError(f"Unknown literature source adapter: {name}")
    return ADAPTERS[key](**kwargs)


__all__ = [
    "ADAPTERS",
    "ArxivAdapter",
    "ArxivLiteratureAdapter",
    "ArXivAdapter",
    "CrossrefAdapter",
    "CrossrefLiteratureAdapter",
    "EuropePMCAdapter",
    "EuropePmcAdapter",
    "EuropePMCLiteratureAdapter",
    "LiteratureSourceAdapter",
    "OpenAlexAdapter",
    "OpenAlexLiteratureAdapter",
    "PubMedAdapter",
    "PubmedAdapter",
    "PubMedLiteratureAdapter",
    "SemanticScholarAdapter",
    "SemanticScholarLiteratureAdapter",
    "create_adapter",
]
