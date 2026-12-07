import unittest

import httpx
import main


class FrontendTests(unittest.IsolatedAsyncioTestCase):
    async def test_homepage_and_stylesheet_are_served(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url='http://test') as client:
            page = await client.get('/')
            stylesheet = await client.get('/static/styles.css')
        self.assertEqual(page.status_code, 200)
        self.assertIn('/static/styles.css', page.text)
        self.assertEqual(stylesheet.status_code, 200)
        self.assertIn('text/css', stylesheet.headers['content-type'])
