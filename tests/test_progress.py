import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import main
from source_reader import ArticleText, SourceResult


class ProgressTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_reports_claim_stages_and_one_final_result(self):
        claim = 'A claim to check.'
        review = {'claim': claim, 'reviews': [], 'error': None}
        web = {'status': 'ok', 'verdict': 'SUPPORTED', 'sources': [{'url': 'https://example.org/story'}]}
        source = {'assessment': 'SUPPORTS', 'passage': 'A verified passage about this claim.', 'reason': '', 'retrieval_status': 'ok'}
        with patch.object(main, 'OPENAI_KEY', 'key'), patch.object(main, 'FC_KEY', 'key'), \
             patch.object(main, 'extract_claims', AsyncMock(return_value=[claim])) as extract, \
             patch.object(main, 'fact_check', AsyncMock(return_value=review)), \
             patch.object(main, 'search_web_evidence', AsyncMock(return_value=web)) as search, \
             patch.object(main, 'assess_source', AsyncMock(return_value=source)):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='http://test') as client:
                response = await client.post('/api/verify/stream', json={'text': claim, 'low_cost_mode': True})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(events[0], {'type': 'stage', 'stage': 'extracting'})
        self.assertEqual([event['stage'] for event in events if event['type'] == 'claim'],
                         ['fact_check', 'web_search', 'sources', 'complete'])
        results = [event['data'] for event in events if event['type'] == 'result']
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['verdict'], 'Supported')
        self.assertIn('checked source passage', results[0]['claims'][0]['explanation'])
        extract.assert_awaited_once()
        search.assert_awaited_once()

    async def test_stream_returns_error_without_running_twice(self):
        with patch.object(main, 'OPENAI_KEY', ''), patch.object(main, 'FC_KEY', ''):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='http://test') as client:
                response = await client.post('/api/verify/stream', json={'text': 'A claim to check.'})
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['type'], 'error')
        self.assertIn('OPENAI_API_KEY', events[0]['detail'])

    async def test_concurrent_streams_keep_progress_separate(self):
        async def fake_verify(body):
            main.emit_progress({'type': 'claims', 'claims': [{'index': 0, 'text': body.text}]})
            await asyncio.sleep(0)
            return {'verdict': body.text}
        with patch.object(main, 'verify', side_effect=fake_verify):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='http://test') as client:
                first, second = await asyncio.gather(
                    client.post('/api/verify/stream', json={'text':'First claim text.'}),
                    client.post('/api/verify/stream', json={'text':'Second claim text.'}))
        for response, claim in ((first, 'First claim text.'), (second, 'Second claim text.')):
            events = [json.loads(line) for line in response.text.splitlines()]
            self.assertEqual(events[0]['claims'][0]['text'], claim)
            self.assertEqual(events[-1]['data']['verdict'], claim)

    async def test_assessed_source_reports_publisher_date(self):
        text = 'The example organization announced the event in 2026.'
        result = SourceResult('ok', text=text, published_date='2026-01-02')
        with patch.object(main, 'read_source', AsyncMock(return_value=result)), \
             patch.object(main, 'openai_json', AsyncMock(side_effect=[
                 {'assessment': 'SUPPORTS', 'passage': text}, {'assessment': 'SUPPORTS'}])):
            assessment = await main.assess_source(None, 'The example organization announced the event in 2026.', {'url': 'https://example.org'})
        self.assertEqual(assessment['published_date'], '2026-01-02')

    def test_claim_explanation_distinguishes_conflicts_and_errors(self):
        conflict = {'review_conflict': True, 'web': {}, 'verdict_source': 'none'}
        self.assertIn('disagree', main.claim_explanation(conflict))
        failure = {'review_conflict': False, 'verdict_source': 'none', 'error': 'Fact-check lookup timed out.',
                   'web': {'status': 'unavailable', 'reason': 'Web search timed out.'}}
        self.assertIn('Fact-check lookup timed out.', main.claim_explanation(failure))
        self.assertIn('Web search timed out.', main.claim_explanation(failure))
        source_conflict = {'verdict_source': 'none', 'web': {'status': 'ok', 'sources': [
            {'assessment': 'SUPPORTS'}, {'assessment': 'CONTRADICTS'}]}}
        self.assertIn('disagree', main.claim_explanation(source_conflict))

    def test_metadata_dates_are_validated(self):
        parser = ArticleText()
        parser.feed('<meta property="article:published_time" content="2026-02-04T10:11:00Z">')
        self.assertEqual(parser.publication_dates, {'2026-02-04'})
        parser.feed('<meta property="article:published_time" content="2026-99-99">')
        self.assertEqual(parser.publication_dates, {'2026-02-04'})
