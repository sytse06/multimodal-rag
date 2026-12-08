"""Tests for adding on-screen descriptions to stored video windows."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from multimodal_rag.ingest.video_frames import (
    DIALOG_PROMPT,
    DescriptionRejected,
    describe_frame,
)
from multimodal_rag.models.chunks import visual_chunk_id
from multimodal_rag.sync import describe_videos_cli as cli
from multimodal_rag.sync.describe_videos import (
    VideoWindows,
    plan_windows,
    rollback_uuids,
)

URL = "https://www.youtube.com/watch?v=abc"


def _row(uuid: str, text: str, start: int, url: str = URL) -> tuple:
    props = {
        "source_type": "video",
        "source_url": url,
        "source_name": "Tutorial",
        "timestamp_seconds": start,
        "text": text,
    }
    return uuid, props, [0.0]


def test_only_windows_without_a_description_are_planned() -> None:
    rows = [
        _row("a", "[Transcript] one", 0),
        _row("b", "[Transcript] two", 30),
        _row(str(visual_chunk_id(URL, 30)), "[Visual] shown", 30),
        _row("c", "[Transcript] three\n[Visual] old hybrid", 60),
        _row("d", "[Visual] no narration here", 90),
        ("w", {"source_type": "web", "text": "page"}, [0.0]),
    ]

    [video] = plan_windows(rows)

    assert video.todo == [0]
    assert video.described == 2
    assert video.silent_described == [90]


def test_a_video_selector_and_silent_recordings() -> None:
    other = "https://www.youtube.com/watch?v=xyz"
    rows = [
        _row("a", "[Transcript] one", 0),
        _row("b", "[Transcript] two", 0, other),
        _row("c", "text seen on screen", 0, "https://www.youtube.com/watch?v=mute"),
    ]

    assert [v.url for v in plan_windows(rows)] == [URL, other]
    assert [v.url for v in plan_windows(rows, "xyz")] == [other]


def _llm(text: str, finish: str = "STOP") -> MagicMock:
    llm = MagicMock()
    reply = llm.invoke.return_value
    reply.content = text
    reply.response_metadata = {"finish_reason": finish}
    return llm


def _frame(tmp_path: Path) -> Path:
    path = tmp_path / "frame.jpg"
    path.write_bytes(b"jpg")
    return path


def test_the_dialog_prompt_allows_two_hundred_words(tmp_path: Path) -> None:
    long = " ".join(f"word{i}" for i in range(200))
    llm = _llm(long)

    assert describe_frame(_frame(tmp_path), llm, prompt=DIALOG_PROMPT, cap=200) == long
    sent = llm.invoke.call_args.args[0][0].content[1]["text"]
    assert sent == DIALOG_PROMPT
    with pytest.raises(DescriptionRejected):
        describe_frame(_frame(tmp_path), llm)


def test_a_cut_off_description_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(DescriptionRejected, match="cut off"):
        describe_frame(_frame(tmp_path), _llm("half a", "MAX_TOKENS"))


def _fake_video(monkeypatch: pytest.MonkeyPatch, starts: list[int]) -> None:
    monkeypatch.setattr(cli, "download_video", lambda *a, **k: Path("video.mp4"))
    monkeypatch.setattr(
        cli,
        "extract_keyframes",
        lambda *a: [(Path(f"{s}.jpg"), s) for s in starts],
    )
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)


def test_chunks_take_the_partner_ids_and_missing_frames_are_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_video(monkeypatch, [0, 30])
    monkeypatch.setattr(cli, "describe_frame", lambda *a, **k: "a dialog")
    video = VideoWindows(URL, "Tutorial", todo=[30, 60])

    chunks, no_frame = cli.describe_video(video, MagicMock(), "")

    assert [c.chunk_id for c in chunks] == [visual_chunk_id(URL, 30)]
    assert chunks[0].text == "[Visual] a dialog"
    assert no_frame == [60]


def test_one_failed_frame_fails_the_whole_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_video(monkeypatch, [0, 30])
    replies = iter(["a dialog", DescriptionRejected("rejected twice")])

    def describe(*args: object, **kwargs: object) -> str:
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(cli, "describe_frame", describe)

    with pytest.raises(DescriptionRejected):
        cli.describe_video(VideoWindows(URL, "T", todo=[0, 30]), MagicMock(), "")


def test_a_rate_limit_is_waited_out(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[int] = []
    monkeypatch.setattr(cli.time, "sleep", waits.append)
    replies = iter([RuntimeError("429 quota"), "a dialog"])

    def describe(*args: object, **kwargs: object) -> str:
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(cli, "describe_frame", describe)

    assert cli._describe(Path("f.jpg"), MagicMock()) == "a dialog"
    assert waits == [30]


def test_an_old_run_cannot_roll_back_a_newer_runs_description() -> None:
    uuid = str(visual_chunk_id(URL, 30))
    stored = [_row(uuid, "[Visual] second run", 30), _row("n", "[Transcript] x", 30)]

    def record(text: str) -> dict:
        return {"videos": [{"url": URL, "descriptions": {"30": text}}]}

    assert rollback_uuids(stored, record("[Visual] first run")) == []
    assert rollback_uuids(stored, record("[Visual] second run")) == [uuid]
    assert rollback_uuids(stored, {"videos": [{"url": URL, "error": "x"}]}) == []
