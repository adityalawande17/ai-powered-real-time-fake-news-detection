import unittest
from unittest.mock import AsyncMock, patch

import httpx

import main
from source_reader import SourceResult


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

    async def test_search_includes_uncited_candidate_sources(self):
        data = grounded_response()
        data['output'][0]['action'] = {'sources': [{'url': 'https://another.example/news'},
                                                  {'url': 'https://example.org/report'}]}
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data))) as client:
            result = await main.search_web_evidence(client, 'A claim to check.')
        self.assertEqual([x['url'] for x in result['candidates']], ['https://another.example/news'])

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
             patch.object(main, "search_web_evidence", AsyncMock(return_value={"status": "ok", "verdict": "SUPPORTED", "sources": [{"url": "https://www.nasa.gov/story"}]})), \
             patch.object(main, "assess_source", AsyncMock(return_value={"assessment": "SUPPORTS", "passage": "A verified passage", "reason": ""})):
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
             patch.object(main, "search_web_evidence", AsyncMock(return_value={"status": "ok", "verdict": "SUPPORTED", "sources": []})):
            result = await main.verify(main.VerifyIn(text="A factual claim to check."))
        self.assertEqual(result["verdict"], "Insufficient evidence")

    async def test_web_claim_requires_matching_source_assessment(self):
        for classification in ("UNCLEAR", "CONTRADICTS"):
            with self.subTest(classification=classification), \
                 patch.object(main, "OPENAI_KEY", "key"), patch.object(main, "FC_KEY", "key"), \
                 patch.object(main, "extract_claims", AsyncMock(return_value=["A factual claim"])), \
                 patch.object(main, "llm_analyse", AsyncMock(return_value={})), \
                 patch.object(main, "fact_check", AsyncMock(return_value={"claim":"A factual claim", "reviews":[], "error":None})), \
                 patch.object(main, "search_web_evidence", AsyncMock(return_value={"status":"ok", "verdict":"SUPPORTED", "sources":[{"url":"https://www.nasa.gov/story"}]})), \
                 patch.object(main, "assess_source", AsyncMock(return_value={"assessment":classification, "passage":"", "reason":""})):
                result = await main.verify(main.VerifyIn(text="A factual claim to check."))
            self.assertEqual(result["verdict"], "Insufficient evidence")

    async def test_source_assessment_checks_exact_quotation(self):
        text = 'The Apollo mission landed on the Moon in July 1969.'
        with patch.object(main, "read_source", AsyncMock(return_value=SourceResult("ok", text=text))):
          async with httpx.AsyncClient() as client:
            with patch.object(main, "openai_json", AsyncMock(return_value={"assessment": "SUPPORTS", "passage": "The Apollo mission landed on the Moon in July 1969."})):
                result = await main.assess_source(client, "Apollo landed on the Moon.", {"url":"https://www.nasa.gov/story"})
            self.assertEqual(result["assessment"], "SUPPORTS")
            with patch.object(main, "openai_json", AsyncMock(return_value={"assessment": "SUPPORTS", "passage": "Invented evidence about this particular mission."})):
                result = await main.assess_source(client, "Apollo landed on the Moon.", {"url":"https://www.nasa.gov/story"})
            self.assertEqual(result["assessment"], "UNCLEAR")

    async def test_unrelated_verbatim_passage_does_not_contradict(self):
        passage = 'In 1987 a letter was sent to a different person in another country.'
        with patch.object(main, 'read_source', AsyncMock(return_value=SourceResult('ok', text=passage))), \
             patch.object(main, 'openai_json', AsyncMock(side_effect=[
                 {'assessment': 'CONTRADICTS', 'passage': passage}, {'assessment': 'UNCLEAR'}])):
            result = await main.assess_source(None, 'Someone placed an unsigned letter in a sealed envelope in an unknown town in 1987.', {'url': 'https://example.org'})
        self.assertEqual(result['assessment'], 'UNCLEAR')
        self.assertIn('did not clearly resolve', result['reason'])

    async def test_second_assessment_error_is_inconclusive(self):
        passage = 'The mission landed on the Moon on July 20, 1969.'
        with patch.object(main, 'read_source', AsyncMock(return_value=SourceResult('ok', text=passage))), \
             patch.object(main, 'openai_json', AsyncMock(side_effect=[
                 {'assessment': 'SUPPORTS', 'passage': passage}, ValueError('invalid response')])):
            result = await main.assess_source(None, 'The mission landed on the Moon on July 20, 1969.', {'url': 'https://example.org'})
        self.assertEqual(result['assessment'], 'UNCLEAR')

    def test_conflicting_sources_are_inconclusive(self):
        self.assertEqual(main.source_verdict([{"assessment":"SUPPORTS"}, {"assessment":"CONTRADICTS"}]), "INSUFFICIENT")
        self.assertEqual(main.source_verdict([{"assessment":"UNCLEAR"}]), "INSUFFICIENT")

    def test_source_deduplication_keeps_meaningful_query(self):
        self.assertEqual(main.source_key('https://example.org/p?a=1&utm_source=openai#section'),
                         main.source_key('https://example.org/p?a=1'))
        self.assertNotEqual(main.source_key('https://example.org/p?a=1'), main.source_key('https://example.org/p?a=2'))

    async def test_source_search_continues_past_unavailable_and_irrelevant(self):
        sources = [{'url': f'https://host{i}.example/story'} for i in range(8)]
        async def assess(claim, source):
            if source['url'] == sources[6]['url']:
                return {'assessment': 'CONTRADICTS', 'passage': 'Evidence', 'reason': '', 'retrieval_status': 'ok'}
            return {'assessment': 'UNCLEAR', 'passage': '', 'reason': 'Unavailable or unrelated', 'retrieval_status': 'unavailable'}
        verdict = await main.assess_candidates('A claim', sources, assess)
        self.assertEqual(verdict, 'REFUTED')
        self.assertEqual(sources[6]['assessment'], 'CONTRADICTS')

    async def test_conflicting_source_assessments_remain_inconclusive(self):
        sources = [{'url': 'https://first.example/a'}, {'url': 'https://second.example/b'}]
        async def assess(claim, source):
            return {'assessment': 'SUPPORTS' if 'first' in source['url'] else 'CONTRADICTS', 'passage': 'Evidence', 'reason': ''}
        self.assertEqual(await main.assess_candidates('A claim', sources, assess), 'INSUFFICIENT')

    async def test_candidate_assessments_are_bounded_and_deduplicated(self):
        sources = [{'url': f'https://host{i}.example/story'} for i in range(15)]
        sources.append({'url': sources[0]['url'] + '?utm_source=example'})
        check = AsyncMock(return_value={'assessment': 'UNCLEAR', 'passage': '', 'reason': 'Unavailable'})
        await main.assess_candidates('A claim', sources, check)
        self.assertEqual(check.await_count, main.MAX_CHECKED_SOURCES)
        self.assertEqual(sources[12]['retrieval_status'], 'not_checked')
        self.assertEqual(sources[-1]['reason'], 'Unavailable')

    def test_host_diversity_does_not_repeat_one_host_first(self):
        sources = [{'url':'https://one.example/a'}, {'url':'https://one.example/b'}, {'url':'https://two.example/a'}]
        self.assertEqual([s['url'] for s in main.diverse_sources(sources)],
                         ['https://one.example/a', 'https://two.example/a', 'https://one.example/b'])


if __name__ == "__main__":
    unittest.main()
