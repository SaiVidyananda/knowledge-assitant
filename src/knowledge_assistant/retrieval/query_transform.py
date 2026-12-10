from collections.abc import Mapping, Sequence

from knowledge_assistant.retrieval.models import TransformedQuery


class QueryTransformer:
    """Applies optional, auditable query transformations."""

    def __init__(
        self,
        *,
        expansion_terms: Mapping[str, Sequence[str]] | None = None,
        metadata_filters: Mapping[str, object] | None = None,
    ) -> None:
        self._expansion_terms = {
            term.casefold(): tuple(expanded) for term, expanded in (expansion_terms or {}).items()
        }
        self._metadata_filters = metadata_filters

    def transform(self, query: str) -> TransformedQuery:
        queries = [query]
        normalized = query.casefold()

        for trigger, expansions in self._expansion_terms.items():
            if trigger in normalized:
                for expansion in expansions:
                    expanded_query = f"{query} {expansion}".strip()
                    if expanded_query not in queries:
                        queries.append(expanded_query)

        return TransformedQuery(
            original_query=query,
            queries=tuple(queries),
            metadata_filters=self._metadata_filters,
        )


def passthrough_query(query: str) -> TransformedQuery:
    return TransformedQuery(original_query=query, queries=(query,))
