"""semantic_scholar_search falls back to OpenAlex when S2 keeps failing."""

from typing import Any, cast

import httpx
import pytest
import respx

from mas_deepr.mcp_backend.providers import openalex, semantic_scholar

_OA = {
    "results": [
        {
            "title": "Attention Is All You Need",
            "doi": "https://doi.org/10.5555/x",
            "abstract_inverted_index": {"The": [0], "dominant": [1], "models": [2]},
        }
    ]
}
_S2 = {
    "data": [
        {"snippet": {"text": "T", "snippetKind": "title"}, "paper": {"title": "T"}},
        {
            "snippet": {"text": "a", "snippetKind": "body", "section": "Methods"},
            "paper": {"title": "T", "corpusId": "7"},
        },
    ]
}


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_sleep(seconds: float) -> None:
        return None

    for fn in (semantic_scholar._s2_get, openalex._get):
        monkeypatch.setattr(cast(Any, fn).retry, "sleep", fake_sleep)


def test_abstract_rebuilt_from_inverted_index() -> None:
    assert openalex.abstract_text({"b": [1], "a": [0, 2]}) == "a b a"
    assert openalex.abstract_text(None) == ""


@respx.mock
async def test_s2_429_falls_back_to_openalex_after_attempts() -> None:
    s2 = respx.get(semantic_scholar._API_URL).mock(return_value=httpx.Response(429))
    oa = respx.get(openalex._API_URL).mock(return_value=httpx.Response(200, json=_OA))
    hits = await semantic_scholar.search_with_fallback(
        "transformers", max_results=5, api_key="k", attempts=2
    )
    assert s2.call_count == 2 and oa.call_count == 1
    assert hits == [
        {
            "title": "Attention Is All You Need",
            "url": "https://doi.org/10.5555/x",
            "snippet": "The dominant models",
        }
    ]


@respx.mock
async def test_s2_success_does_not_touch_openalex() -> None:
    respx.get(semantic_scholar._API_URL).mock(
        return_value=httpx.Response(200, json=_S2)
    )
    oa = respx.get(openalex._API_URL).mock(return_value=httpx.Response(200, json=_OA))
    hits = await semantic_scholar.search_with_fallback("q", max_results=5, api_key=None)
    assert hits == [
        {
            "title": "T",
            "url": "https://api.semanticscholar.org/CorpusID:7",
            "snippet": "[Methods] a",
        }
    ]
    assert oa.call_count == 0


@respx.mock
async def test_fallback_none_keeps_s2_only() -> None:
    s2 = respx.get(semantic_scholar._API_URL).mock(return_value=httpx.Response(429))
    oa = respx.get(openalex._API_URL).mock(return_value=httpx.Response(200, json=_OA))
    with pytest.raises(httpx.HTTPStatusError):
        await semantic_scholar.search_with_fallback(
            "q", max_results=5, api_key=None, fallback="none"
        )
    assert s2.call_count == 6 and oa.call_count == 0


@respx.mock
async def test_titles_only_falls_back_to_openalex() -> None:
    titles = {"data": [{"snippet": {"text": "T", "snippetKind": "title"}}]}
    respx.get(semantic_scholar._API_URL).mock(
        return_value=httpx.Response(200, json=titles)
    )
    respx.get(openalex._API_URL).mock(return_value=httpx.Response(200, json=_OA))
    hits = await semantic_scholar.search_with_fallback("q", max_results=5, api_key=None)
    assert hits[0]["snippet"] == "The dominant models"


@pytest.mark.parametrize(
    ("link", "url"),
    [
        ("https://arxiv.org/abs/2505.21870", "https://arxiv.org/abs/2505.21870"),
        (
            "https://api.unpaywall.org/v2/10.3390/x1?email=<INSERT>",
            "https://doi.org/10.3390/x1",
        ),
    ],
)
def test_source_url_from_licence_notice(link: str, url: str) -> None:
    notice = f"Notice: abstract available at {link}, which is subject to"
    paper = {"corpusId": "7", "openAccessInfo": {"disclaimer": notice}}
    assert semantic_scholar._source_url(paper) == url
