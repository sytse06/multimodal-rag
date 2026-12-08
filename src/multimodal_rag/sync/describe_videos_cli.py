"""Give stored video windows an on-screen description (SYNC-012 part 3). Local only.

``DRY=1`` lists the windows and the calls without downloading or writing anything. A
real run downloads each video, describes one frame per window that lacks a description,
and stores a video's descriptions only if all of them passed. It snapshots local first,
proves that nothing else changed, records what it added and runs the retrieval gate.
``--rollback`` deletes exactly the objects a run added.
"""

import argparse
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.language_models.chat_models import BaseChatModel

from multimodal_rag.checks import Status
from multimodal_rag.ingest.cookies import youtube_cookies
from multimodal_rag.ingest.video_frames import (
    DIALOG_DESCRIPTION_WORDS,
    DIALOG_PROMPT,
    DIALOG_PROMPT_VERSION,
    describe_frame,
    download_video,
    extract_keyframes,
)
from multimodal_rag.ingest.videos import WINDOW_SECONDS, check_budget
from multimodal_rag.models import identity
from multimodal_rag.models.chunks import SupportChunk, TranscriptChunk
from multimodal_rag.models.config import AppSettings
from multimodal_rag.models.llm import create_embeddings, create_vision_llm
from multimodal_rag.retrieval_gate import gate_stores, load_canaries, run_gate
from multimodal_rag.store.snapshot import export_snapshot
from multimodal_rag.store.weaviate import COLLECTION_NAME, WeaviateStore
from multimodal_rag.sync.describe_videos import (
    VideoWindows,
    plan_windows,
    rollback_uuids,
)
from multimodal_rag.sync.embedding_check import apply_problems, inspect_embeddings
from multimodal_rag.sync.lock import LockHeld, RunLock
from multimodal_rag.sync.videos import verify_added

RUNS = Path("runs")
# The model and output limit the prompt was piloted with, whatever VISION_MODEL is.
VISION_MODEL = "gemini:gemini-3.7-flash"
MAX_OUTPUT_TOKENS = 2000
PAUSE_SECONDS = 2
RATE_LIMIT_WAITS = (30, 60, 120)


def summary(plan: list[VideoWindows]) -> list[str]:
    lines = []
    for v in plan:
        if v.todo or v.silent_described:
            lines.append(
                f"  {v.name}: {len(v.todo)} windows to describe,"
                f" {v.described} already described"
            )
        if v.silent_described:
            starts = ", ".join(f"{s} s" for s in v.silent_described)
            lines.append(f"      left alone, no narration there: {starts}")
    calls = sum(len(v.todo) for v in plan)
    videos = sum(1 for v in plan if v.todo)
    lines.append(f"total: {calls} vision calls over {videos} videos ({VISION_MODEL})")
    return lines


def _describe(frame: Path, llm: BaseChatModel) -> str:
    """One frame's description, waiting out a rate limit."""
    for wait in (*RATE_LIMIT_WAITS, None):
        try:
            return describe_frame(
                frame, llm, prompt=DIALOG_PROMPT, cap=DIALOG_DESCRIPTION_WORDS
            )
        except Exception as exc:
            if wait is None or "429" not in str(exc):
                raise
            print(f"      rate limited, waiting {wait} s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def describe_video(
    video: VideoWindows, llm: BaseChatModel, cookies_file: str
) -> tuple[list[SupportChunk], list[int]]:
    """(description chunks for the video's open windows, windows with no frame).

    Raises on the first frame that cannot be described, so a video is stored whole or
    not at all.
    """
    chunks: list[SupportChunk] = []
    with tempfile.TemporaryDirectory() as tmp:
        video_dir, frame_dir = Path(tmp, "video"), Path(tmp, "frames")
        video_dir.mkdir()
        frame_dir.mkdir()
        path = download_video(video.url, video_dir, cookies_file=cookies_file)
        frames = {
            start: frame
            for frame, start in extract_keyframes(path, frame_dir, WINDOW_SECONDS)
        }
        for start in video.todo:
            if start not in frames:
                continue
            if chunks:
                time.sleep(PAUSE_SECONDS)
            text = _describe(frames[start], llm)
            print(f"      {start:>5} s: {len(text.split())} words")
            chunks.append(
                SupportChunk.from_visual_chunk(
                    TranscriptChunk(
                        text=f"[Visual] {text}",
                        source_url=video.url,
                        source_name=video.name,
                        start_seconds=start,
                        end_seconds=start + WINDOW_SECONDS,
                        kind="visual",
                    )
                )
            )
    check_budget(chunks, video.name, strict=True)
    return chunks, [s for s in video.todo if s not in frames]


def rollback(run_dir: Path, settings: AppSettings, assume_yes: bool) -> None:
    record = json.loads((run_dir / "describe.json").read_text())
    with WeaviateStore(
        weaviate_url=str(settings.weaviate_url),
        embeddings=create_embeddings(settings),
    ) as store:
        uuids = rollback_uuids(store.read_objects(), record)
        print(f"{len(uuids)} descriptions added by {run_dir} are stored.")
        if not uuids:
            print("Nothing to delete.")
            return
        if not assume_yes and input("Delete exactly these? [y/N] ") != "y":
            print("Nothing deleted.")
            return
        store.delete_chunks([UUID(u) for u in uuids])
        left = {u for u, _, _ in store.read_objects()} & set(uuids)
    print("rolled back" if not left else f"still present: {len(left)} objects")
    sys.exit(1 if left else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry", action="store_true", help="list the windows only")
    parser.add_argument("--yes", action="store_true", help="do not ask first")
    parser.add_argument("--break-lock", action="store_true")
    parser.add_argument("--video", default="", help="only this video id or URL")
    parser.add_argument("--rollback", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()

    settings = AppSettings()
    if settings.weaviate_mode != "local":
        print("Error: descriptions are written to the local collection only.")
        sys.exit(1)
    if args.rollback:
        rollback(args.rollback, settings, args.yes)
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RUNS / f"describe-{stamp}"
    embeddings = create_embeddings(settings)
    with (
        WeaviateStore(weaviate_url=str(settings.weaviate_url), embeddings=embeddings)
        as store,
        youtube_cookies(settings) as cookies,
    ):
        before = store.read_objects()
        plan = plan_windows(before, args.video)
        if args.video and not plan:
            print(f"Error: no narrated video matches {args.video!r}.")
            sys.exit(1)
        print("\n".join(summary(plan)))
        todo = [v for v in plan if v.todo]
        if args.dry:
            print("\nDry run: nothing was downloaded, called or written.")
            return
        if not todo:
            print("Nothing to describe.")
            return
        if not settings.credentials.gemini_api_key.get_secret_value():
            print("Error: GEMINI_API_KEY is unset.")
            sys.exit(1)
        question = "\nDescribe these into the LOCAL collection? [y/N] "
        if not args.yes and input(question) != "y":
            print("Nothing described.")
            return

        collection = store.client.collections.get(COLLECTION_NAME)
        refusals = apply_problems(inspect_embeddings(settings, collection, embeddings))
        if refusals:
            print("Refused:\n" + "\n".join(f"  - {r}" for r in refusals))
            sys.exit(1)
        lock = RunLock(settings.state_bucket, settings.gcp_project, f"describe-{stamp}")
        try:
            lock.acquire(break_lock=args.break_lock)
        except LockHeld as exc:
            print(f"Failed: {exc}")
            sys.exit(1)
        results: list[dict[str, Any]] = []
        planned: list[str] = []
        try:
            snapshot = run_dir / "snapshot-local"
            export_snapshot(
                store.client,
                snapshot,
                embedding_provider=settings.embedding_provider,
                embedding_model=settings.embedding_model,
            )
            record: dict[str, Any] = {
                "model": VISION_MODEL,
                "frame_prompt_version": DIALOG_PROMPT_VERSION,
                "snapshot": str(snapshot),
                "videos": results,
            }
            record_path = run_dir / "describe.json"
            llm = create_vision_llm(
                settings, max_output_tokens=MAX_OUTPUT_TOKENS, model=VISION_MODEL
            )
            for video in todo:
                print(f"  {video.name}")
                entry: dict[str, Any] = {"name": video.name, "url": video.url}
                results.append(entry)
                try:
                    chunks, no_frame = describe_video(video, llm, cookies)
                    entry["descriptions"] = {
                        str(c.timestamp_seconds): c.text for c in chunks
                    }
                    entry["windows_without_frame"] = no_frame
                    # Listed before writing, so a run that dies can be rolled back.
                    planned.extend(str(c.chunk_id) for c in chunks)
                    record_path.write_text(json.dumps(record, indent=2))
                    store.add_chunks(chunks)
                except Exception as exc:  # one video failing must not hide the rest
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                record_path.write_text(json.dumps(record, indent=2))
            after = store.read_objects()
        finally:
            lock.release()

    documents = {identity.document_id(v.url) for v in todo}
    found, added = verify_added(before, after, documents)
    unexpected = sorted(set(added) - set(planned))
    found += [f"{u}: added but not one of the planned descriptions" for u in unexpected]
    for r in results:
        detail = r.get("error") or f"{len(r['descriptions'])} descriptions"
        print(f"  {r['name']}: {detail}")
        if r.get("windows_without_frame"):
            print(f"      no frame for windows at {r['windows_without_frame']}")
    if found:
        print("\nFailed verification:\n" + "\n".join(f"  - {p}" for p in found[:20]))
        print(f"Roll back: make sync-describe-videos ROLLBACK={run_dir}")
        sys.exit(1)

    with gate_stores(settings) as (hosted, local):
        checks = run_gate(load_canaries(), hosted, local, settings.top_k)
    for c in checks:
        print(f"  gate [{c.status.value}] {c.name}: {c.detail}")
    print(f"\n{len(added)} descriptions added; record in {record_path}")
    print(f"Roll back exactly these: make sync-describe-videos ROLLBACK={run_dir}")
    print("Do not promote them before the app with the partner fetch is deployed.")
    failed = any(r.get("error") for r in results)
    gate_failed = any(c.status is Status.FAIL for c in checks)
    sys.exit(1 if failed or gate_failed else 0)


if __name__ == "__main__":
    main()
