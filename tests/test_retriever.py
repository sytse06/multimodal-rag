"""Tests for the retrieval module."""

from unittest.mock import MagicMock

from multimodal_rag.models.chunks import SourceType, visual_chunk_id
from multimodal_rag.query.retriever import (
    _distance_to_score,
    format_context,
    retrieve,
)


class TestDistanceToScore:
    def test_zero_distance(self) -> None:
        assert _distance_to_score(0.0) == 1.0

    def test_max_distance(self) -> None:
        assert _distance_to_score(2.0) == 0.0

    def test_mid_distance(self) -> None:
        assert _distance_to_score(0.5) == 0.5

    def test_none_returns_zero(self) -> None:
        assert _distance_to_score(None) == 0.0

    def test_over_two_clamps_to_zero(self) -> None:
        assert _distance_to_score(2.5) == 0.0


class TestRetrieve:
    def _mock_store(self, hits: list[dict]) -> MagicMock:
        store = MagicMock()
        store.search.return_value = hits
        return store

    def test_returns_search_results(self) -> None:
        store = self._mock_store([
            {
                "text": "How to configure",
                "source_type": "video",
                "source_url": "https://yt.com/watch?v=abc",
                "source_name": "Tutorial",
                "timestamp_seconds": 42,
                "section_heading": "",
                "_distance": 0.3,
                "_uuid": "some-uuid",
            }
        ])
        results = retrieve("how to configure", store, top_k=5)
        assert len(results) == 1
        assert results[0].source_type == SourceType.VIDEO
        assert results[0].timestamp_seconds == 42
        assert results[0].relevance_score == 0.7
        store.search.assert_called_once_with("how to configure", top_k=20)

    def test_web_result(self) -> None:
        store = self._mock_store([
            {
                "text": "Installation guide",
                "source_type": "web",
                "source_url": "https://docs.example.com/install",
                "source_name": "Docs",
                "timestamp_seconds": None,
                "section_heading": "Setup",
                "_distance": 0.1,
                "_uuid": "uuid-2",
            }
        ])
        results = retrieve("install", store)
        assert results[0].source_type == SourceType.WEB
        assert results[0].section_heading == "Setup"
        assert results[0].timestamp_seconds is None

    def test_empty_results(self) -> None:
        store = self._mock_store([])
        results = retrieve("anything", store)
        assert results == []

    def test_respects_top_k(self) -> None:
        store = self._mock_store([])
        retrieve("q", store, top_k=3)
        store.search.assert_called_once_with("q", top_k=12)


URL = "https://yt.com/watch?v=abc"


def _hit(uuid: str, text: str, distance: float, **extra: object) -> dict:
    return {
        "text": text,
        "source_type": "video",
        "source_url": URL,
        "source_name": "Tutorial",
        "timestamp_seconds": 30,
        "_distance": distance,
        "_uuid": uuid,
        **extra,
    }


class TestWindowPartner:
    visual = str(visual_chunk_id(URL, 30))

    def _store(self, hits: list[dict], partners: dict[str, str]) -> MagicMock:
        store = MagicMock()
        store.search.return_value = hits
        store.fetch_texts.return_value = partners
        return store

    def test_a_picked_window_brings_its_description(self) -> None:
        store = self._store(
            [_hit("n", "[Transcript] said", 0.2)], {self.visual: "[Visual] shown"}
        )
        [result] = retrieve("q", store)
        assert result.text == "[Transcript] said\n[Visual] shown"
        assert result.relevance_score == 0.8
        store.fetch_texts.assert_called_once_with([self.visual])

    def test_both_ranked_become_one_source_narration_first(self) -> None:
        store = self._store(
            [
                _hit(self.visual, "[Visual] shown", 0.1),
                _hit("n", "[Transcript] said", 0.3),
            ],
            {},
        )
        [result] = retrieve("q", store)
        assert result.text == "[Transcript] said\n[Visual] shown"
        assert result.relevance_score == 0.9
        store.fetch_texts.assert_called_once_with([])

    def test_a_ranked_description_alone_stays_as_it_is(self) -> None:
        store = self._store([_hit(self.visual, "[Visual] shown", 0.1)], {})
        [result] = retrieve("q", store)
        assert result.text == "[Visual] shown"
        store.fetch_texts.assert_called_once_with([])

    def test_a_window_without_description_stays_as_it_is(self) -> None:
        store = self._store([_hit("n", "[Transcript] said", 0.2)], {})
        [result] = retrieve("q", store)
        assert result.text == "[Transcript] said"

    def test_web_chunks_of_one_page_are_left_apart(self) -> None:
        web = {"source_type": "web", "timestamp_seconds": None}
        store = self._store(
            [_hit("a", "one", 0.1, **web), _hit("b", "two", 0.2, **web)], {}
        )
        assert [r.text for r in retrieve("q", store)] == ["one", "two"]
        store.fetch_texts.assert_called_once_with([])

    def test_a_failed_fetch_keeps_the_results(self) -> None:
        store = self._store([_hit("n", "[Transcript] said", 0.2)], {})
        store.fetch_texts.side_effect = RuntimeError("down")
        [result] = retrieve("q", store)
        assert result.text == "[Transcript] said"

    def test_order_of_the_sources_is_kept(self) -> None:
        later = str(visual_chunk_id(URL, 60))
        store = self._store(
            [
                _hit("a", "first", 0.1, timestamp_seconds=60),
                _hit("w", "page", 0.2, source_type="web", timestamp_seconds=None),
                _hit("b", "third", 0.3),
            ],
            {later: "[Visual] x"},
        )
        texts = [r.text for r in retrieve("q", store)]
        assert texts == ["first\n[Visual] x", "page", "third"]


class TestFormatContext:
    def test_formats_numbered_context(self) -> None:
        from multimodal_rag.models.query import SearchResult

        results = [
            SearchResult(
                text="First chunk",
                source_type=SourceType.VIDEO,
                source_url="https://yt.com/watch?v=abc",
                source_name="Video A",
                timestamp_seconds=30,
                relevance_score=0.9,
            ),
            SearchResult(
                text="Second chunk",
                source_type=SourceType.WEB,
                source_url="https://docs.example.com",
                source_name="Docs",
                section_heading="Intro",
                relevance_score=0.8,
            ),
        ]
        ctx = format_context(results)
        assert "[1] Video A @ 00:30" in ctx
        assert "First chunk" in ctx
        assert "[2] Docs" in ctx
        assert "Second chunk" in ctx

    def test_empty_results(self) -> None:
        assert format_context([]) == ""
