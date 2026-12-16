"""PubMed provider: abstracts in the hits, 429 retried (no network)."""

from typing import Any, cast

import httpx
import pytest
import respx

from mas_deepr.mcp_backend.providers import pubmed

_XML = """<PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>2</PMID><Article>
<Journal><JournalIssue><PubDate><MedlineDate>2016 Jan-Feb</MedlineDate></PubDate>
</JournalIssue></Journal><ArticleTitle>Second</ArticleTitle>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>1</PMID><Article>
<Journal><JournalIssue><PubDate><Year>2017</Year></PubDate></JournalIssue></Journal>
<ArticleTitle>Role of <i>uc.189</i></ArticleTitle>
<Abstract><AbstractText Label="METHODS">We used <i>qPCR</i>.</AbstractText>
<AbstractText Label="RESULTS">It rose.</AbstractText></Abstract>
<AuthorList><Author><LastName>Guo</LastName><Initials>Y</Initials></Author>
</AuthorList></Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr(cast(Any, pubmed._get).retry, "sleep", fake_sleep)


@respx.mock
async def test_hits_carry_abstracts_in_search_order() -> None:
    search = respx.get(pubmed._ESEARCH_URL).mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(200, json={"esearchresult": {"idlist": ["1", "2"]}}),
        ]
    )
    respx.get(pubmed._EFETCH_URL).mock(return_value=httpx.Response(200, text=_XML))
    first, second = await pubmed.search("q", max_results=5)
    assert search.call_count == 2  # the 429 was retried
    assert first == {
        "title": "Role of uc.189",
        "url": "https://pubmed.ncbi.nlm.nih.gov/1/",
        "snippet": "Guo Y (2017). METHODS: We used qPCR. RESULTS: It rose.",
    }
    assert second["snippet"] == "2016. (no abstract)"


@respx.mock
async def test_no_hits() -> None:
    respx.get(pubmed._ESEARCH_URL).mock(
        return_value=httpx.Response(200, json={"esearchresult": {"idlist": []}})
    )
    assert await pubmed.search("q", max_results=5) == []
