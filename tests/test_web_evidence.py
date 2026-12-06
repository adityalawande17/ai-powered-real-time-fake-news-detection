import unittest
from unittest.mock import AsyncMock, patch

import httpx

import main


def grounded_response():
    return {
        "candidates": [{
            "content": {"parts": [{"text": "Supported. The event occurred in 2026."}]},
            "groundingMetadata": {
                "searchEntryPoint": {"renderedContent": '<div><a href="https://www.google.com/search?q=event">Search</a></div>'},
                "groundingChunks": [{"web": {"uri": "https://example.org/report", "title": "Report"}}],
                "groundingSupports": [{"segment": {"endIndex": 42}, "groundingChunkIndices": [0]}],
            },
        }]
    }


class GroundingTests(unittest.IsolatedAsyncioTestCase):
    async def test_grounded_response_preserves_answer_and_citations(self):
        async def handler(request):
            self.assertIn(b'"google_search"', request.content)
            return httpx.Response(200, json=grounded_response())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await main.search_web_evidence(client, "The event happened in 2026.")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], "Supported. The event occurred in 2026.")
        self.assertEqual(result["sources"][0]["url"], "https://example.org/report")

    async def test_missing_citations_or_suggestions_is_unavailable(self):
        for field in ("groundingSupports", "searchEntryPoint"):
            data = grounded_response()
            del data["candidates"][0]["groundingMetadata"][field]
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data))) as client:
                result = await main.search_web_evidence(client, "A claim to check.")
            self.assertEqual(result["status"], "unavailable")

    async def test_search_failure_is_unavailable(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(429))) as client:
            result = await main.search_web_evidence(client, "A claim to check.")
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("quota", result["reason"])

    async def test_only_inconclusive_claims_use_web_fallback(self):
        reviews = [
            {"claim": "Established claim", "reviews": [{"rating": "True"}], "error": None},
            {"claim": "Unresolved claim", "reviews": [], "error": None},
        ]
        with patch.object(main, "GEMINI_KEY", "key"), patch.object(main, "FC_KEY", "key"), \
             patch.object(main, "extract_claims", AsyncMock(return_value=[r["claim"] for r in reviews])), \
             patch.object(main, "llm_analyse", AsyncMock(return_value={})), \
             patch.object(main, "fact_check", AsyncMock(side_effect=reviews)), \
             patch.object(main, "assess_review", AsyncMock(return_value="SUPPORTED")), \
             patch.object(main, "search_web_evidence", AsyncMock(return_value={"status": "unavailable"})) as search:
            result = await main.verify(main.VerifyIn(text="Two factual claims to check."))
        self.assertEqual(result["claims"][0]["web"]["status"], "not_needed")
        self.assertEqual(result["claims"][1]["web"]["status"], "unavailable")
        self.assertEqual(result["verdict"], "Mixed findings")
        search.assert_awaited_once()
        self.assertEqual(search.await_args.args[1], "Unresolved claim")


if __name__ == "__main__":
    unittest.main()
