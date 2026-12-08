"""Cited answer generation via LangChain chat model."""

import logging
import re
from asyncio import Event as AsyncEvent
from collections.abc import AsyncIterator, Iterator, Mapping
from threading import Event
from time import monotonic
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from multimodal_rag.models.inference import ContextStats, InferenceEvent, TokenUsage
from multimodal_rag.models.query import Citation, CitedAnswer, SearchResult
from multimodal_rag.query.metrics import (
    estimate_context_stats,
    logged_astream,
    logged_stream,
)

logger = logging.getLogger(__name__)
DEFAULT_CONTEXT_TOKENS = 10000

SYSTEM_PROMPT = """\
You are a support assistant for Paro Software. Answer the user's question \
using ONLY the provided source chunks. Follow these rules strictly:

1. Base your answer entirely on the provided sources. Do NOT invent information.
2. Cite sources using bracket notation like [1], [2], etc. matching the chunk \
numbers. For a multi-step procedure, cite once per group of steps that come from \
the same source, not on every line.
3. If the sources don't contain enough information, say so honestly.
4. Match the answer to the question. For how-to or troubleshooting questions, \
give the complete numbered procedure from the sources, step by step, with the \
exact menu paths, field names and values. For factual questions, answer in a \
few sentences.
5. Use markdown formatting for readability."""

USER_TEMPLATE = """\
## Sources

{context}

## Question

{question}"""


def _content_to_text(content: object) -> str:
    """Convert plain or structured LangChain message content to text."""
    if isinstance(content, str):
        return content

    if isinstance(content, (list, tuple)):
        text_parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
            else:
                text = getattr(block, "text", None)
            if isinstance(text, str):
                text_parts.append(text)
        return "".join(text_parts)

    return str(content) if content else ""


def _format_context_budgeted(
    results: list[SearchResult], max_context_tokens: int | None
) -> str:
    """Format source context without exceeding an approximate token budget."""
    from multimodal_rag.query.retriever import format_context

    context = format_context(results)
    if max_context_tokens is None:
        return context
    if max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be greater than zero")

    return _truncate_context(context, max_context_tokens)


def _truncate_context(context: str, max_context_tokens: int | None) -> str:
    """Truncate prompt context to an approximate token budget."""
    if max_context_tokens is None:
        return context
    if max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be greater than zero")
    max_chars = max_context_tokens * 4
    if len(context) <= max_chars:
        return context
    truncated = context[:max_chars].rsplit("\n\n", 1)[0].rstrip()
    omission = "[Additional source context omitted to fit the context budget.]"
    result = f"{truncated}\n\n{omission}"
    logger.info(
        "Context truncated to fit budget: ~%d -> ~%d tokens (budget %d)",
        len(context) // 4,
        len(result) // 4,
        max_context_tokens,
    )
    return result


def _usage_from_chunk(chunk: object) -> TokenUsage | None:
    """Normalize LangChain/provider usage metadata when it is available."""
    usage = getattr(chunk, "usage_metadata", None)
    if not isinstance(usage, Mapping):
        metadata = getattr(chunk, "response_metadata", None)
        usage = metadata.get("token_usage") if isinstance(metadata, Mapping) else None
    if not isinstance(usage, Mapping):
        return None

    def value(*names: str) -> int | None:
        for name in names:
            candidate = usage.get(name)
            if isinstance(candidate, int):
                return candidate
        return None

    normalized = TokenUsage(
        input_tokens=value("input_tokens", "prompt_tokens"),
        output_tokens=value("output_tokens", "completion_tokens"),
        total_tokens=value("total_tokens"),
        reported=True,
    )
    # Gemini ends its stream with all-zero usage chunks that would otherwise
    # overwrite the real counts reported on an earlier chunk.
    counts = (
        normalized.input_tokens,
        normalized.output_tokens,
        normalized.total_tokens,
    )
    return normalized if any(counts) else None


def _merge_usage(total: TokenUsage | None, new: TokenUsage | None) -> TokenUsage | None:
    """Add a streamed chunk's usage to the running total.

    Gemini (via LangChain) reports input and reasoning tokens on the first chunk and
    only the output-token delta on each later chunk. Providers that report usage once,
    on the final chunk, are unaffected by summing.
    """
    if new is None:
        return total
    if total is None:
        return new

    def add(a: int | None, b: int | None) -> int | None:
        return None if a is None and b is None else (a or 0) + (b or 0)

    return TokenUsage(
        input_tokens=add(total.input_tokens, new.input_tokens),
        output_tokens=add(total.output_tokens, new.output_tokens),
        total_tokens=add(total.total_tokens, new.total_tokens),
        reported=True,
    )


def _finish_reason(chunk: object) -> str | None:
    metadata = getattr(chunk, "response_metadata", None)
    if not isinstance(metadata, Mapping):
        return None
    reason = metadata.get("finish_reason")
    return reason if isinstance(reason, str) else None


def _safe_error(exc: Exception) -> str:
    logger.exception("Streaming inference failed: %s", exc)
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    detail = str(exc).lower()
    if status_code in {429, 500, 502, 503, 504} or any(
        marker in detail
        for marker in ("503 unavailable", "service unavailable", "high demand")
    ):
        return (
            "The selected model is temporarily unavailable because the provider "
            "is busy. Please try again shortly or choose another model."
        )
    if "readtimeout" in detail or "timed out" in detail:
        return (
            "The selected model did not respond in time. Please try again or "
            "choose another model."
        )
    return "Model inference failed. Check the provider configuration and try again."


def _article_source_material(
    answer: CitedAnswer, results: list[SearchResult] | None
) -> str:
    source_blocks = [
        f"### Source [{i}]: {result.citation_label}\n\n{result.text}"
        for i, result in enumerate(results or [], 1)
    ]
    return "\n\n".join(source_blocks) if source_blocks else answer.answer


def _answer_stats(args: Mapping[str, Any]) -> ContextStats:
    from multimodal_rag.query.retriever import format_context

    results: list[SearchResult] = args["results"]
    return estimate_context_stats(
        format_context(results), len(results), args["max_context_tokens"]
    )


def _article_stats(args: Mapping[str, Any]) -> ContextStats:
    results: list[SearchResult] | None = args["results"]
    return estimate_context_stats(
        _article_source_material(args["answer"], results),
        len(results or []),
        args["max_context_tokens"],
    )


def _answer_messages(
    question: str, results: list[SearchResult], max_context_tokens: int | None
) -> list[SystemMessage | HumanMessage]:
    context = _format_context_budgeted(results, max_context_tokens)
    user_message = USER_TEMPLATE.format(context=context, question=question)
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]


def generate_cited_answer(
    question: str,
    results: list[SearchResult],
    llm: BaseChatModel,
) -> CitedAnswer:
    """Generate a cited answer from retrieved search results."""
    from multimodal_rag.query.retriever import format_context

    if not results:
        return CitedAnswer(
            answer="I couldn't find any relevant sources to answer your question.",
            citations=[],
        )

    context = format_context(results)
    user_message = USER_TEMPLATE.format(context=context, question=question)

    response = llm.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ])

    raw_answer = _content_to_text(response.content)

    citations = _build_citations(results)
    answer_with_links = _replace_refs_with_links(raw_answer, results)

    logger.info("Generated answer with %d citations", len(citations))
    return CitedAnswer(answer=answer_with_links, citations=citations)


@logged_stream("answer", _answer_stats)
def stream_cited_answer(
    question: str,
    results: list[SearchResult],
    llm: BaseChatModel,
    *,
    provider: str | None = None,
    model: str | None = None,
    max_context_tokens: int | None = DEFAULT_CONTEXT_TOKENS,
    cancel_event: Event | None = None,
) -> Iterator[InferenceEvent]:
    """Stream a cited answer while emitting a finalized answer event."""
    if not results:
        answer = CitedAnswer(
            answer="I couldn't find any relevant sources to answer your question.",
            citations=[],
        )
        yield InferenceEvent(
            event_type="complete",
            text=answer.answer,
            provider=provider,
            model=model,
            answer=answer,
        )
        return

    parts: list[str] = []
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    started_at = monotonic()
    first_token_ms: float | None = None
    try:
        for chunk in llm.stream(
            _answer_messages(question, results, max_context_tokens)
        ):
            if cancel_event is not None and cancel_event.is_set():
                yield InferenceEvent(
                    event_type="cancelled",
                    text="".join(parts),
                    provider=provider,
                    model=model,
                    usage=usage,
                    elapsed_ms=(monotonic() - started_at) * 1000,
                    time_to_first_token_ms=first_token_ms,
                )
                return
            delta = _content_to_text(chunk.content)
            if delta:
                parts.append(delta)
                if first_token_ms is None:
                    first_token_ms = (monotonic() - started_at) * 1000
            usage = _merge_usage(usage, _usage_from_chunk(chunk))
            finish_reason = _finish_reason(chunk) or finish_reason
            yield InferenceEvent(
                event_type="progress",
                delta=delta,
                text="".join(parts),
                provider=provider,
                model=model,
                usage=usage,
                elapsed_ms=(monotonic() - started_at) * 1000,
                time_to_first_token_ms=first_token_ms,
            )
    except Exception as exc:
        yield InferenceEvent(
            event_type="error",
            text="".join(parts),
            provider=provider,
            model=model,
            usage=usage,
            elapsed_ms=(monotonic() - started_at) * 1000,
            time_to_first_token_ms=first_token_ms,
            error=_safe_error(exc),
        )
        return

    raw_answer = "".join(parts)
    answer = CitedAnswer(
        answer=_replace_refs_with_links(raw_answer, results),
        citations=_build_citations(results),
    )
    yield InferenceEvent(
        event_type="complete",
        text=answer.answer,
        provider=provider,
        model=model,
        usage=usage,
        finish_reason=finish_reason,
        elapsed_ms=(monotonic() - started_at) * 1000,
        time_to_first_token_ms=first_token_ms,
        answer=answer,
    )


def _build_citations(results: list[SearchResult]) -> list[Citation]:
    """Build Citation objects from search results."""
    return [
        Citation(
            label=r.citation_label,
            url=r.citation_url,
            relevance_score=r.relevance_score,
            source_type=r.source_type,
        )
        for r in results
    ]


# One reference or several in one bracket: [2] and [2, 8].
_REFERENCE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _replace_refs_with_links(
    text: str, results: list[SearchResult]
) -> str:
    """Replace [1], [2, 3] etc. with clickable markdown citation links."""

    def link(number: int) -> str:
        if not 1 <= number <= len(results):
            return f"[{number}]"
        r = results[number - 1]
        score_pct = round(r.relevance_score * 100)
        return f"[{r.citation_label}]({r.citation_url}) ({score_pct}%)"

    return _REFERENCE.sub(
        lambda match: ", ".join(link(int(n)) for n in match.group(1).split(",")),
        text,
    )


KB_ARTICLE_PROMPT = """\
You are a technical writer for Paro Software.
Write a comprehensive, standalone knowledge base article based on the source \
material below.

Rules:
1. Write for support staff who may not have seen the original question.
2. Open with a short summary sentence stating what the article covers.
3. Use markdown: headers, bullet points, numbered steps where appropriate.
4. Draw on ALL details in the source material — include specific steps, settings, \
menu paths, keyboard shortcuts, and field names. Do not summarise away detail.
5. Do not invent information that is not present in the sources.
6. Output raw markdown directly. Do NOT wrap the response in a code block \
or any other container."""


def _strip_code_fence(text: str) -> str:
    """Remove wrapping markdown code fences that some LLMs add to their output."""
    text = text.strip()
    if text.startswith("```"):
        # Drop the opening fence line (e.g. ```markdown or just ```)
        text = text[text.index("\n") + 1:] if "\n" in text else ""
        # Drop the closing fence
        if text.endswith("```"):
            text = text[: text.rfind("```")].rstrip()
    return text


def generate_kb_article(
    answer: CitedAnswer,
    llm: BaseChatModel,
    results: list[SearchResult] | None = None,
    question: str = "",
) -> str:
    """Generate a comprehensive KB article from a cited answer and its source chunks."""
    source_blocks: list[str] = []
    if results:
        for i, r in enumerate(results, 1):
            source_blocks.append(
                f"### Source [{i}]: {r.citation_label}\n\n{r.text}"
            )

    parts: list[str] = []
    if question:
        parts.append(f"## Question\n\n{question}\n\n")

    parts.append("## Source Material\n")
    if source_blocks:
        parts.append("\n\n".join(source_blocks))
    else:
        parts.append(answer.answer)

    user_message = "\n".join(parts)
    response = llm.invoke([
        SystemMessage(content=KB_ARTICLE_PROMPT),
        HumanMessage(content=user_message),
    ])
    raw = _content_to_text(response.content)
    article = _strip_code_fence(raw)

    if answer.citations:
        source_lines = "\n".join(f"- [{c.label}]({c.url})" for c in answer.citations)
        article = article.rstrip() + f"\n\n## Sources\n\n{source_lines}"
    return article


def _article_user_message(
    answer: CitedAnswer,
    results: list[SearchResult] | None,
    question: str,
    max_context_tokens: int | None = DEFAULT_CONTEXT_TOKENS,
) -> str:
    parts: list[str] = []
    if question:
        parts.append(f"## Question\n\n{question}\n\n")
    parts.append("## Source Material\n")
    source_material = _article_source_material(answer, results)
    parts.append(_truncate_context(source_material, max_context_tokens))
    return "\n".join(parts)


@logged_stream("kb_article", _article_stats)
def stream_kb_article(
    answer: CitedAnswer,
    llm: BaseChatModel,
    results: list[SearchResult] | None = None,
    question: str = "",
    *,
    provider: str | None = None,
    model: str | None = None,
    max_context_tokens: int | None = DEFAULT_CONTEXT_TOKENS,
    cancel_event: Event | None = None,
) -> Iterator[InferenceEvent]:
    """Stream a knowledge-base article draft and append citations on completion."""
    parts: list[str] = []
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    started_at = monotonic()
    first_token_ms: float | None = None
    messages = [
        SystemMessage(content=KB_ARTICLE_PROMPT),
        HumanMessage(
            content=_article_user_message(
                answer, results, question, max_context_tokens
            )
        ),
    ]
    try:
        for chunk in llm.stream(messages):
            if cancel_event is not None and cancel_event.is_set():
                yield InferenceEvent(
                    event_type="cancelled",
                    text="".join(parts),
                    provider=provider,
                    model=model,
                    usage=usage,
                    elapsed_ms=(monotonic() - started_at) * 1000,
                    time_to_first_token_ms=first_token_ms,
                )
                return
            delta = _content_to_text(chunk.content)
            if delta:
                parts.append(delta)
                if first_token_ms is None:
                    first_token_ms = (monotonic() - started_at) * 1000
            usage = _merge_usage(usage, _usage_from_chunk(chunk))
            finish_reason = _finish_reason(chunk) or finish_reason
            yield InferenceEvent(
                event_type="progress",
                delta=delta,
                text="".join(parts),
                provider=provider,
                model=model,
                usage=usage,
                elapsed_ms=(monotonic() - started_at) * 1000,
                time_to_first_token_ms=first_token_ms,
            )
    except Exception as exc:
        yield InferenceEvent(
            event_type="error",
            text="".join(parts),
            provider=provider,
            model=model,
            usage=usage,
            elapsed_ms=(monotonic() - started_at) * 1000,
            time_to_first_token_ms=first_token_ms,
            error=_safe_error(exc),
        )
        return

    article = _strip_code_fence("".join(parts))
    if answer.citations:
        source_lines = "\n".join(f"- [{c.label}]({c.url})" for c in answer.citations)
        article = article.rstrip() + f"\n\n## Sources\n\n{source_lines}"
    yield InferenceEvent(
        event_type="complete",
        text=article,
        provider=provider,
        model=model,
        usage=usage,
        finish_reason=finish_reason,
        elapsed_ms=(monotonic() - started_at) * 1000,
        time_to_first_token_ms=first_token_ms,
        article=article,
    )


@logged_astream("answer", _answer_stats)
async def astream_cited_answer(
    question: str,
    results: list[SearchResult],
    llm: BaseChatModel,
    *,
    provider: str | None = None,
    model: str | None = None,
    max_context_tokens: int | None = DEFAULT_CONTEXT_TOKENS,
    cancel_event: AsyncEvent | None = None,
) -> AsyncIterator[InferenceEvent]:
    """Asynchronously stream a cited answer with the same event contract."""
    if not results:
        answer = CitedAnswer(
            answer="I couldn't find any relevant sources to answer your question.",
            citations=[],
        )
        yield InferenceEvent(
            event_type="complete",
            text=answer.answer,
            provider=provider,
            model=model,
            answer=answer,
        )
        return

    parts: list[str] = []
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    started_at = monotonic()
    first_token_ms: float | None = None
    try:
        async for chunk in llm.astream(
            _answer_messages(question, results, max_context_tokens)
        ):
            if cancel_event is not None and cancel_event.is_set():
                yield InferenceEvent(
                    event_type="cancelled",
                    text="".join(parts),
                    provider=provider,
                    model=model,
                    usage=usage,
                    elapsed_ms=(monotonic() - started_at) * 1000,
                    time_to_first_token_ms=first_token_ms,
                )
                return
            delta = _content_to_text(chunk.content)
            if delta:
                parts.append(delta)
                if first_token_ms is None:
                    first_token_ms = (monotonic() - started_at) * 1000
            usage = _merge_usage(usage, _usage_from_chunk(chunk))
            finish_reason = _finish_reason(chunk) or finish_reason
            yield InferenceEvent(
                event_type="progress",
                delta=delta,
                text="".join(parts),
                provider=provider,
                model=model,
                usage=usage,
                elapsed_ms=(monotonic() - started_at) * 1000,
                time_to_first_token_ms=first_token_ms,
            )
    except Exception as exc:
        yield InferenceEvent(
            event_type="error",
            text="".join(parts),
            provider=provider,
            model=model,
            usage=usage,
            elapsed_ms=(monotonic() - started_at) * 1000,
            time_to_first_token_ms=first_token_ms,
            error=_safe_error(exc),
        )
        return

    answer = CitedAnswer(
        answer=_replace_refs_with_links("".join(parts), results),
        citations=_build_citations(results),
    )
    yield InferenceEvent(
        event_type="complete",
        text=answer.answer,
        provider=provider,
        model=model,
        usage=usage,
        finish_reason=finish_reason,
        elapsed_ms=(monotonic() - started_at) * 1000,
        time_to_first_token_ms=first_token_ms,
        answer=answer,
    )


@logged_astream("kb_article", _article_stats)
async def astream_kb_article(
    answer: CitedAnswer,
    llm: BaseChatModel,
    results: list[SearchResult] | None = None,
    question: str = "",
    *,
    provider: str | None = None,
    model: str | None = None,
    max_context_tokens: int | None = DEFAULT_CONTEXT_TOKENS,
    cancel_event: AsyncEvent | None = None,
) -> AsyncIterator[InferenceEvent]:
    """Asynchronously stream a knowledge-base article draft."""
    parts: list[str] = []
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    started_at = monotonic()
    first_token_ms: float | None = None
    messages = [
        SystemMessage(content=KB_ARTICLE_PROMPT),
        HumanMessage(
            content=_article_user_message(
                answer, results, question, max_context_tokens
            )
        ),
    ]
    try:
        async for chunk in llm.astream(messages):
            if cancel_event is not None and cancel_event.is_set():
                yield InferenceEvent(
                    event_type="cancelled",
                    text="".join(parts),
                    provider=provider,
                    model=model,
                    usage=usage,
                    elapsed_ms=(monotonic() - started_at) * 1000,
                    time_to_first_token_ms=first_token_ms,
                )
                return
            delta = _content_to_text(chunk.content)
            if delta:
                parts.append(delta)
                if first_token_ms is None:
                    first_token_ms = (monotonic() - started_at) * 1000
            usage = _merge_usage(usage, _usage_from_chunk(chunk))
            finish_reason = _finish_reason(chunk) or finish_reason
            yield InferenceEvent(
                event_type="progress",
                delta=delta,
                text="".join(parts),
                provider=provider,
                model=model,
                usage=usage,
                elapsed_ms=(monotonic() - started_at) * 1000,
                time_to_first_token_ms=first_token_ms,
            )
    except Exception as exc:
        yield InferenceEvent(
            event_type="error",
            text="".join(parts),
            provider=provider,
            model=model,
            usage=usage,
            elapsed_ms=(monotonic() - started_at) * 1000,
            time_to_first_token_ms=first_token_ms,
            error=_safe_error(exc),
        )
        return

    article = _strip_code_fence("".join(parts))
    if answer.citations:
        source_lines = "\n".join(f"- [{c.label}]({c.url})" for c in answer.citations)
        article = article.rstrip() + f"\n\n## Sources\n\n{source_lines}"
    yield InferenceEvent(
        event_type="complete",
        text=article,
        provider=provider,
        model=model,
        usage=usage,
        finish_reason=finish_reason,
        elapsed_ms=(monotonic() - started_at) * 1000,
        time_to_first_token_ms=first_token_ms,
        article=article,
    )
