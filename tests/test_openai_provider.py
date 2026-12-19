"""Tests for OpenAILLM provider using mocked httpx responses."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from graphrag_knowledge_engine.models import TaggedContext
from graphrag_knowledge_engine.providers.llm import OpenAILLM, strip_json_fences


def _make_mock_llm(content: str) -> OpenAILLM:
    resp = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    resp.raise_for_status = MagicMock()

    llm = OpenAILLM(api_key="test-key")
    llm._client.close()
    llm._client = MagicMock()
    llm._client.post.return_value = resp
    return llm


def test_openai_requires_api_key() -> None:
    with pytest.raises(ValueError, match="API key"):
        OpenAILLM(api_key="")


def test_strip_json_fences_handles_single_line() -> None:
    assert strip_json_fences("```json") == ""


def test_openai_extract_entities_parses_fenced_json() -> None:
    llm = _make_mock_llm('```json\n{"entities": ["Beacon API", "Helios Labs", ""]}\n```')
    assert llm.extract_entities("Beacon API is built by Helios Labs.") == [
        "Beacon API",
        "Helios Labs",
    ]


def test_openai_extract_triples_parses_fenced_json_and_handles_bad_json() -> None:
    llm = _make_mock_llm(
        '```json\n{"triples": [["Beacon API", "built_by", "Helios Labs"], ["bad"]]}\n```'
    )
    assert llm.extract_triples("text") == [("Beacon API", "built_by", "Helios Labs")]

    bad_llm = _make_mock_llm("not valid json")
    assert bad_llm.extract_triples("text") == []
    assert bad_llm.extract_entities("text") == []


def test_openai_answer_and_judge_claim() -> None:
    llm = _make_mock_llm("Beacon API enforces 1200 rpm [1].")
    contexts = [
        TaggedContext(
            tag=1,
            chunk_id="c1",
            text="Beacon API enforces 1200 rpm.",
            source="beacon.md",
        )
    ]
    assert llm.answer("Rate limit?", contexts) == "Beacon API enforces 1200 rpm [1]."

    supported = _make_mock_llm("SUPPORTED")
    assert supported.judge_claim("1200 rpm", "Beacon API enforces 1200 rpm.") is True

    unsupported = _make_mock_llm("UNSUPPORTED")
    assert unsupported.judge_claim("500 rpm", "Beacon API enforces 1200 rpm.") is False
