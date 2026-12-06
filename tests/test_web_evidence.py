import unittest
from unittest.mock import AsyncMock, patch

import httpx

import main


def grounded_response():
    return {
        "status": "completed",
        "output": [{"type": "web_search_call"}, {"type": "message", "content": [{
            "type": "output_text", "text": "VERDICT: SUPPORTED\nThe event occurred in 2026.",
            "annotations": [{"type": "url_citation", "url": "https://example.org/report",
                             "title": "Report", "start_index": 19, "end_index": 37}],
        }]}],
    }


class GroundingTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_json_uses_responses_api(self):
        async def handler(request):
            self.assertEqual(str(request.url), main.OPENAI_URL)
            self.assertIn(b'"json_object"', request.content)
            return httpx.Response(200, json={"status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": '{"claims":["A claim"]}'}]}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await main.openai_json(client, "Return claims in JSON")
        self.assertEqual(result, {"claims": ["A claim"]})

    async def test_grounded_response_preserves_answer_and_citations(self):
        async def handler(request):
            self.assertIn(b'"web_search"', request.content)
            return httpx.Response(200, json=grounded_response())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await main.search_web_evidence(client, "The event happened in 2026.")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], "VERDICT: SUPPORTED\nThe event occurred in 2026.")
        self.assertEqual(result["verdict"], "SUPPORTED")
        self.assertEqual(result["sources"][0]["url"], "https://example.org/report")

    async def test_missing_citations_is_unavailable(self):
        data = grounded_response()
        data["output"][1]["content"][0]["annotations"] = []
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data))) as client:
            result = await main.search_web_evidence(client, "A claim to check.")
        self.assertEqual(result["status"], "unavailable")

    async def test_citation_on_verdict_only_is_not_evidence(self):
        data = grounded_response()
        citation = data["output"][1]["content"][0]["annotations"][0]
        citation["start_index"], citation["end_index"] = 0, 7
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data))) as client:
            result = await main.search_web_evidence(client, "A claim to check.")
        self.assertEqual(result["status"], "unavailable")

    async def test_unrecognized_verdict_is_insufficient(self):
        data = grounded_response()
        data["output"][1]["content"][0]["text"] = "Unclear verdict\nThe evidence is uncertain."
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data))) as client:
            result = await main.search_web_evidence(client, "A claim to check.")
        self.assertEqual(result["verdict"], "INSUFFICIENT")

    async def test_incomplete_or_refused_response_is_unavailable(self):
        data = grounded_response()
        data["status"] = "incomplete"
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
        with patch.object(main, "OPENAI_KEY", "key"), patch.object(main, "FC_KEY", "key"), \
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

    async def test_cited_web_verdict_updates_summary(self):
        with patch.object(main, "OPENAI_KEY", "key"), patch.object(main, "FC_KEY", "key"), \
             patch.object(main, "extract_claims", AsyncMock(return_value=["A factual claim"])), \
             patch.object(main, "llm_analyse", AsyncMock(return_value={})), \
             patch.object(main, "fact_check", AsyncMock(return_value={"claim": "A factual claim", "reviews": [], "error": None})), \
             patch.object(main, "search_web_evidence", AsyncMock(return_value={"status": "ok", "verdict": "SUPPORTED"})):
            result = await main.verify(main.VerifyIn(text="A factual claim to check."))
        self.assertEqual(result["verdict"], "Supported")
        self.assertEqual(result["claims"][0]["fact_check_verdict"], "INSUFFICIENT")
        self.assertEqual(result["claims"][0]["verdict_source"], "web")

    async def test_web_does_not_override_conflicting_fact_checks(self):
        review = {"claim": "A factual claim", "reviews": [{}, {}], "error": None}
        with patch.object(main, "OPENAI_KEY", "key"), patch.object(main, "FC_KEY", "key"), \
             patch.object(main, "extract_claims", AsyncMock(return_value=["A factual claim"])), \
             patch.object(main, "llm_analyse", AsyncMock(return_value={})), \
             patch.object(main, "fact_check", AsyncMock(return_value=review)), \
             patch.object(main, "assess_review", AsyncMock(side_effect=["SUPPORTED", "REFUTED"])), \
             patch.object(main, "search_web_evidence", AsyncMock(return_value={"status": "ok", "verdict": "SUPPORTED"})):
            result = await main.verify(main.VerifyIn(text="A factual claim to check."))
        self.assertEqual(result["verdict"], "Insufficient evidence")


if __name__ == "__main__":
    unittest.main()
