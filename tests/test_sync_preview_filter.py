"""A page's chunks are matched by exact address, not by the words in it."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from multimodal_rag.sync.preview import page_chunk_ids

NEW = "https://x/article/447-drawing-header"
OLD = "https://x/article/447-changing-your-drawing-header"


def test_a_page_with_a_longer_address_is_not_this_page() -> None:
    collection = MagicMock()
    collection.query.fetch_objects.return_value = SimpleNamespace(
        objects=[
            SimpleNamespace(uuid="new", properties={"source_url": NEW}),
            SimpleNamespace(uuid="old", properties={"source_url": OLD}),
        ]
    )

    assert page_chunk_ids(collection, NEW) == ["new"]
