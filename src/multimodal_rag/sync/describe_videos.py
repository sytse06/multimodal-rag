"""Which stored video windows lack an on-screen description (SYNC-012 part 3).

Pure logic over the stored objects. A description is added to a window that has a
narration chunk and no description yet, so a rerun carries on where it stopped.
"""

from dataclasses import dataclass, field
from typing import Any

from multimodal_rag.models.chunks import visual_chunk_id

Row = tuple[str, dict[str, Any], list[float]]


@dataclass
class VideoWindows:
    url: str
    name: str
    todo: list[int] = field(default_factory=list)  # window starts, in seconds
    described: int = 0  # windows that already have a description
    silent_described: list[int] = field(default_factory=list)  # no narration


def plan_windows(rows: list[Row], video: str = "") -> list[VideoWindows]:
    """Per video with narration chunks, the windows that still need a description.

    ``video`` limits it to addresses containing that text (an id or a URL).
    """
    ids = {uuid for uuid, _, _ in rows}
    videos: dict[str, VideoWindows] = {}
    narrated: set[str] = set()
    for _, props, _ in rows:
        if props.get("source_type") != "video":
            continue
        url = str(props["source_url"])
        if video and video not in url:
            continue
        entry = videos.setdefault(url, VideoWindows(url, str(props["source_name"])))
        text = str(props.get("text", ""))
        if text.startswith("[Visual] "):
            # Either a description chunk, or an old window that had no narration and
            # holds its description under the narration's id.
            start = int(props["timestamp_seconds"])
            if str(visual_chunk_id(url, start)) not in ids:
                entry.silent_described.append(start)
            continue
        if not text.startswith("[Transcript] "):
            continue  # a silent recording's frames have no window partner
        narrated.add(url)
        start = int(props["timestamp_seconds"])
        if "\n[Visual] " in text or str(visual_chunk_id(url, start)) in ids:
            entry.described += 1
        else:
            entry.todo.append(start)
    for entry in videos.values():
        entry.todo.sort()
        entry.silent_described.sort()
    return sorted((videos[u] for u in narrated), key=lambda v: (v.name, v.url))


def rollback_uuids(rows: list[Row], record: dict[str, Any]) -> list[str]:
    """The stored descriptions that are still the ones this run wrote.

    A window's description always has the same id, so after a rollback and a new run
    the older record names the newer run's objects; their text tells them apart.
    """
    written = {
        str(visual_chunk_id(video["url"], int(start))): text
        for video in record["videos"]
        for start, text in video.get("descriptions", {}).items()
    }
    return sorted(
        uuid
        for uuid, props, _ in rows
        if uuid in written and props.get("text") == written[uuid]
    )
