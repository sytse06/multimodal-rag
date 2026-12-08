"""Retrieval: embed query, search Weaviate, return SearchResults."""

import logging

from multimodal_rag.logging_config import text_fingerprint
from multimodal_rag.models.chunks import SourceType, visual_chunk_id
from multimodal_rag.models.query import SearchResult
from multimodal_rag.store.weaviate import WeaviateStore

logger = logging.getLogger(__name__)


def _distance_to_score(distance: float | None) -> float:
    """Convert Weaviate cosine distance to a 0-1 relevance score."""
    if distance is None:
        return 0.0
    # Weaviate cosine distance: 0 = identical, 2 = opposite
    return max(0.0, 1.0 - distance)


def _build_results(raw: list[dict]) -> list[SearchResult]:
    results = []
    for hit in raw:
        score = _distance_to_score(hit.get("_distance"))
        ts = hit.get("timestamp_seconds")
        results.append(
            SearchResult(
                text=str(hit.get("text", "")),
                source_type=SourceType(str(hit.get("source_type", "web"))),
                source_url=str(hit.get("source_url", "")),
                source_name=str(hit.get("source_name", "")),
                timestamp_seconds=int(ts) if ts is not None else None,
                section_heading=str(hit.get("section_heading") or "") or None,
                relevance_score=score,
                chunk_id=str(hit.get("_uuid", "")),
            )
        )
    return results


def _one_source_per_window(
    results: list[SearchResult], store: WeaviateStore
) -> list[SearchResult]:
    """Give every picked video window its on-screen description, as one source.

    A window's narration and description are separate chunks, and questions mostly
    match the narration. The description is therefore looked up by its id, whether or
    not it ranked. The narration of a picked description is not looked up.
    """
    # A window is (url, start); anything else stays a group of its own.
    groups: dict[tuple[str, int] | int, list[SearchResult]] = {}
    for position, result in enumerate(results):
        key: tuple[str, int] | int = position
        if (
            result.source_type == SourceType.VIDEO
            and result.timestamp_seconds is not None
        ):
            key = (result.source_url, result.timestamp_seconds)
        groups.setdefault(key, []).append(result)

    visual_ids: dict[tuple[str, int] | int, str] = {
        key: str(visual_chunk_id(*key)) for key in groups if isinstance(key, tuple)
    }
    missing = [
        visual_id
        for key, visual_id in visual_ids.items()
        if all(r.chunk_id != visual_id for r in groups[key])
    ]
    try:
        partners = store.fetch_texts(missing)
    except Exception:
        logger.warning("Could not fetch frame descriptions", exc_info=True)
        partners = {}

    merged = []
    for key, group in groups.items():
        visual_id = visual_ids.get(key, "")
        texts = [r.text for r in sorted(group, key=lambda r: r.chunk_id == visual_id)]
        if visual_id in partners:
            texts.append(partners[visual_id])
        # The group's first result is its best ranked: it keeps the place and score.
        merged.append(group[0].model_copy(update={"text": "\n".join(texts)}))
    return merged


def retrieve(
    query: str,
    store: WeaviateStore,
    top_k: int = 5,
) -> list[SearchResult]:
    """Embed query, search Weaviate, return ranked SearchResults.

    Fetches a larger candidate pool and guarantees at least half the results
    are video chunks, so video content is not crowded out by web chunks. A video
    window is one result with its narration and description, so fewer than ``top_k``
    results come back when both ranked.
    """
    pool = _build_results(store.search(query, top_k=top_k * 4))

    videos = [r for r in pool if r.source_type == SourceType.VIDEO]
    web = [r for r in pool if r.source_type != SourceType.VIDEO]

    n_video = min(len(videos), (top_k + 1) // 2)
    n_web = min(len(web), top_k - n_video)

    selected = _one_source_per_window(
        sorted(
            videos[:n_video] + web[:n_web],
            key=lambda r: r.relevance_score,
            reverse=True,
        ),
        store,
    )

    n_windows = sum(r.source_type == SourceType.VIDEO for r in selected)
    logger.info(
        "Retrieved %d results (%d video, %d web) for query_len=%d query_hash=%s",
        len(selected),
        n_windows,
        n_web,
        len(query),
        text_fingerprint(query),
    )
    logger.debug("Query text: %s", query)
    return selected


def format_context(results: list[SearchResult]) -> str:
    """Format retrieved results as numbered context for the LLM prompt."""
    parts: list[str] = []
    for i, r in enumerate(results, 1):
        label = r.citation_label
        parts.append(f"[{i}] {label}\n{r.text}")
    return "\n\n".join(parts)
