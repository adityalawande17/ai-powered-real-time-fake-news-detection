import asyncio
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

    async def test_search_timeout_is_reported_separately(self):
        async def handler(request):
            raise httpx.ReadTimeout('timed out', request=request)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await main.search_web_evidence(client, 'A claim to check.')
        self.assertEqual(result['status'], 'unavailable')
        self.assertIn('took too long', result['reason'])

    async def test_factcheck_reports_quota_and_timeout(self):
        for failure, expected in ((httpx.Response(429), 'quota'), (httpx.ReadTimeout('timeout'), 'timed out')):
            async def handler(request):
                if isinstance(failure, Exception):
                    raise failure
                return failure
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                result = await main.fact_check(client, 'A claim to check.')
            self.assertIn(expected, result['error'])
            self.assertEqual(result['reviews'], [])

    async def test_review_matching_error_is_visible(self):
        with patch.object(main, 'openai_json', AsyncMock(side_effect=httpx.ReadTimeout('timeout'))):
            result = await main.assess_review(None, 'A claim', {'rating':'True'})
        self.assertEqual(result['assessment'], 'INSUFFICIENT')
        self.assertIn('took too long', result['error'])

    async def test_source_model_timeout_is_not_reported_as_missing_passage(self):
        with patch.object(main, 'read_source', AsyncMock(return_value=SourceResult('ok', text='A useful source text.'))), \
             patch.object(main, 'openai_json', AsyncMock(side_effect=httpx.ReadTimeout('timeout'))):
            result = await main.assess_source(None, 'A claim', {'url':'https://example.org'})
        self.assertEqual(result['assessment'], 'UNCLEAR')
        self.assertIn('took too long', result['reason'])

    async def test_whitespace_input_does_not_call_the_model(self):
        with patch.object(main, 'OPENAI_KEY', 'key'), patch.object(main, 'FC_KEY', 'key'), \
             patch.object(main, 'extract_claims', AsyncMock()) as extract:
            with self.assertRaises(main.HTTPException) as ctx:
                await main.verify(main.VerifyIn(text='          '))
        self.assertEqual(ctx.exception.status_code, 422)
        extract.assert_not_awaited()

    async def test_claim_extraction_quota_error_is_actionable(self):
        request = httpx.Request('POST', 'https://api.openai.com/v1/responses')
        response = httpx.Response(429, request=request)
        with patch.object(main, 'OPENAI_KEY', 'key'), patch.object(main, 'FC_KEY', 'key'), \
             patch.object(main, 'extract_claims', AsyncMock(side_effect=httpx.HTTPStatusError('error', request=request, response=response))):
            with self.assertRaises(main.HTTPException) as ctx:
                await main.verify(main.VerifyIn(text='A claim to check.'))
        self.assertIn('quota', ctx.exception.detail)

    async def test_http_endpoint_reports_upstream_auth_error(self):
        request = httpx.Request('POST', 'https://api.openai.com/v1/responses')
        response = httpx.Response(401, request=request)
        failure = httpx.HTTPStatusError('secret details', request=request, response=response)
        with patch.object(main, 'OPENAI_KEY', 'key'), patch.object(main, 'FC_KEY', 'key'), \
             patch.object(main, 'extract_claims', AsyncMock(side_effect=failure)):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='http://test') as client:
                result = await client.post('/api/verify', json={'text': 'A claim to check.'})
        self.assertEqual(result.status_code, 502)
        self.assertIn('OPENAI_API_KEY', result.json()['detail'])
        self.assertNotIn('secret details', result.text)

    async def test_http_endpoint_returns_factcheck_failure_without_fabricating_a_verdict(self):
        failed = {'claim':'A claim to check.', 'reviews':[], 'error':'Fact-check lookup timed out.'}
        with patch.object(main, 'OPENAI_KEY', 'key'), patch.object(main, 'FC_KEY', 'key'), \
             patch.object(main, 'extract_claims', AsyncMock(return_value=[failed['claim']])), \
             patch.object(main, 'fact_check', AsyncMock(return_value=failed)), \
             patch.object(main, 'search_web_evidence', AsyncMock(return_value={'status':'unavailable', 'reason':'Web search timed out.'})):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='http://test') as client:
                result = await client.post('/api/verify', json={'text':'A claim to check.'})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()['verdict'], 'Insufficient evidence')
        self.assertEqual(result.json()['claims'][0]['error'], 'Fact-check lookup timed out.')
        self.assertEqual(result.json()['claims'][0]['web']['reason'], 'Web search timed out.')

    async def test_independent_claims_do_not_wait_for_all_lookups(self):
        first_lookup_started = asyncio.Event()
        second_search_started = asyncio.Event()
        async def factcheck(client, claim):
            if claim == 'Slow claim':
                first_lookup_started.set()
                await asyncio.wait_for(second_search_started.wait(), timeout=1)
            return {'claim': claim, 'reviews': [], 'error': None}
        async def search(client, claim):
            if claim == 'Fast claim':
                await asyncio.wait_for(first_lookup_started.wait(), timeout=1)
                second_search_started.set()
            return {'status': 'unavailable'}
        with patch.object(main, 'OPENAI_KEY', 'key'), patch.object(main, 'FC_KEY', 'key'), \
             patch.object(main, 'extract_claims', AsyncMock(return_value=['Slow claim', 'Fast claim'])), \
             patch.object(main, 'fact_check', side_effect=factcheck), \
             patch.object(main, 'search_web_evidence', side_effect=search):
            result = await main.verify(main.VerifyIn(text='Two claims to check.', low_cost_mode=False))
        self.assertEqual(len(result['claims']), 2)
        self.assertTrue(second_search_started.is_set())

    async def test_only_inconclusive_claims_use_web_fallback(self):
        reviews = [
            {"claim": "Established claim", "reviews": [{"rating": "True"}], "error": None},
            {"claim": "Unresolved claim", "reviews": [], "error": None},
        ]
        with patch.object(main, "MAX_CLAIMS", 5), patch.object(main, "OPENAI_KEY", "key"), patch.object(main, "FC_KEY", "key"), \
             patch.object(main, "extract_claims", AsyncMock(return_value=[r["claim"] for r in reviews])), \
             patch.object(main, "fact_check", AsyncMock(side_effect=reviews)), \
             patch.object(main, "assess_review", AsyncMock(return_value={"assessment":"SUPPORTED", "error":None})), \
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
             patch.object(main, "fact_check", AsyncMock(return_value=review)), \
             patch.object(main, "assess_review", AsyncMock(side_effect=[{"assessment":"SUPPORTED", "error":None}, {"assessment":"REFUTED", "error":None}])), \
             patch.object(main, "search_web_evidence", AsyncMock(return_value={"status": "ok", "verdict": "SUPPORTED", "sources": []})):
            result = await main.verify(main.VerifyIn(text="A factual claim to check."))
        self.assertEqual(result["verdict"], "Insufficient evidence")

    async def test_web_claim_requires_matching_source_assessment(self):
        for classification in ("UNCLEAR", "CONTRADICTS"):
            with self.subTest(classification=classification), \
                 patch.object(main, "OPENAI_KEY", "key"), patch.object(main, "FC_KEY", "key"), \
                 patch.object(main, "extract_claims", AsyncMock(return_value=["A factual claim"])), \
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
        with patch.object(main, 'MAX_CHECKED_SOURCES', 12):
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
        with patch.object(main, 'MAX_CHECKED_SOURCES', 12):
            await main.assess_candidates('A claim', sources, check)
        self.assertEqual(check.await_count, 12)
        self.assertEqual(sources[12]['retrieval_status'], 'not_checked')
        self.assertEqual(sources[-1]['reason'], 'Unavailable')

    def test_host_diversity_does_not_repeat_one_host_first(self):
        sources = [{'url':'https://one.example/a'}, {'url':'https://one.example/b'}, {'url':'https://two.example/a'}]
        self.assertEqual([s['url'] for s in main.diverse_sources(sources)],
                         ['https://one.example/a', 'https://two.example/a', 'https://one.example/b'])

    async def test_low_cost_limits_claims_and_skips_language_call(self):
        review = {"claim": "First claim", "reviews": [], "error": None}
        with patch.object(main, 'LOW_COST_MODE', True), patch.object(main, 'MAX_CLAIMS', 1), \
             patch.object(main, 'OPENAI_KEY', 'key'), patch.object(main, 'FC_KEY', 'key'), \
             patch.object(main, 'extract_claims', AsyncMock(return_value=['First claim', 'Second claim'])), \
             patch.object(main, 'fact_check', AsyncMock(return_value=review)) as fact_check, \
             patch.object(main, 'search_web_evidence', AsyncMock(return_value={'status': 'unavailable'})) as search:
            result = await main.verify(main.VerifyIn(text='Two distinct claims to verify.'))
        self.assertEqual(len(result['claims']), 1)
        self.assertEqual(result['limits']['max_claims'], 1)
        fact_check.assert_awaited_once()
        search.assert_awaited_once()

    async def test_usage_counters_report_only_observed_responses(self):
        async def handler(request):
            return httpx.Response(200, json={'status':'completed','usage':{'input_tokens':42,'output_tokens':12},
                'output':[{'type':'message','content':[{'type':'output_text','text':'{"claims":[]}'}]}]})
        counters = {'api_requests':0,'web_search_requests':0,'input_tokens':0,'output_tokens':0,'responses_with_usage':0}
        token = main.USAGE.set(counters)
        try:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                await main.openai_json(client, 'Return JSON')
        finally:
            main.USAGE.reset(token)
        self.assertEqual(counters, {'api_requests':1,'web_search_requests':0,'input_tokens':42,'output_tokens':12,'responses_with_usage':1})

    async def test_mode_switch_applies_to_each_verification(self):
        async def fake_request(body):
            await asyncio.sleep(0)
            return {'limits': dict(main.active_limits())}
        with patch.object(main, 'verify_request', fake_request):
            low, standard = await asyncio.gather(
                main.verify(main.VerifyIn(text='A claim for low mode.', low_cost_mode=True)),
                main.verify(main.VerifyIn(text='A claim for standard mode.', low_cost_mode=False)))
        self.assertEqual(low['limits'], {'low_cost_mode': True, 'max_claims': 1, 'max_sources_per_claim': 3})
        self.assertEqual(standard['limits'], {'low_cost_mode': False, 'max_claims': 5, 'max_sources_per_claim': 12})
        self.assertIsNone(main.REQUEST_LIMITS.get())

    async def test_standard_mode_checks_multiple_claims(self):
        def review_for(client, claim):
            return {'claim': claim, 'reviews': [], 'error': None}
        with patch.object(main, 'OPENAI_KEY', 'key'), patch.object(main, 'FC_KEY', 'key'), \
             patch.object(main, 'extract_claims', AsyncMock(return_value=['First claim', 'Second claim'])), \
             patch.object(main, 'fact_check', AsyncMock(side_effect=review_for)) as lookup, \
             patch.object(main, 'search_web_evidence', AsyncMock(return_value={'status':'unavailable'})):
            result = await main.verify(main.VerifyIn(text='Two distinct claims to verify.', low_cost_mode=False))
        self.assertEqual(len(result['claims']), 2)
        self.assertEqual(lookup.await_count, 2)
        self.assertEqual(result['limits']['max_sources_per_claim'], 12)

    async def test_mode_switch_limits_source_checks(self):
        for low, expected in ((True, 3), (False, 12)):
            sources = [{'url': f'https://source{i}.example/article'} for i in range(14)]
            check = AsyncMock(return_value={'assessment':'UNCLEAR', 'passage':'', 'reason':'Unavailable'})
            token = main.REQUEST_LIMITS.set(main.mode_limits(low))
            try:
                await main.assess_candidates('A claim', sources, check)
            finally:
                main.REQUEST_LIMITS.reset(token)
            self.assertEqual(check.await_count, expected)


if __name__ == "__main__":
    unittest.main()
