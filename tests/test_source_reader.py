import socket
import unittest
from unittest.mock import MagicMock, patch

import source_reader as reader


def dns(*addresses):
    return [(socket.AF_INET6 if ':' in ip else socket.AF_INET, socket.SOCK_STREAM, 6, '', (ip, 443)) for ip in addresses]


class SourceReaderTests(unittest.TestCase):
    @patch('source_reader._fetch_pinned', return_value=reader.SourceResult('ok', text='Article'))
    @patch('source_reader.socket.getaddrinfo', return_value=dns('93.184.216.34'))
    def test_new_public_site_is_read_without_allowlist(self, resolve, fetch):
        result = reader._read_source('https://news.example.org/story?q=one')
        self.assertEqual(result.status, 'ok')
        fetch.assert_called_once_with('news.example.org', '93.184.216.34', '/story?q=one')

    @patch('source_reader._fetch_pinned')
    def test_private_addresses_and_unsafe_urls_are_rejected(self, fetch):
        for url in ('http://example.org/', 'https://127.0.0.1/', 'https://localhost/',
                    'https://user@example.org/', 'https://example.org:8443/', 'https://example.org/\r\nInjected'):
            self.assertEqual(reader._read_source(url).status, 'unavailable')
        for addresses in (dns('127.0.0.1'), dns('169.254.169.254'), dns('::1'),
                          dns('93.184.216.34', '10.0.0.1'), dns('::ffff:127.0.0.1'),
                          dns('224.0.0.1'), dns('ff02::1')):
            with patch('source_reader.socket.getaddrinfo', return_value=addresses):
                self.assertEqual(reader._read_source('https://example.org/').status, 'unavailable')
        fetch.assert_not_called()

    def test_pinned_connection_uses_validated_ip_and_tls_hostname(self):
        response = MagicMock(status=200)
        response.getheader.side_effect = lambda name, default='': {'Content-Type': 'text/html', 'Content-Encoding': 'identity'}.get(name, default)
        response.headers.get_content_charset.return_value = 'utf-8'
        response.read.return_value = b'<html><body>Source text.</body></html>'
        with patch('source_reader.socket.create_connection') as connect, \
             patch('source_reader.ssl.create_default_context') as context, \
             patch('source_reader.http.client.HTTPSConnection') as factory:
            factory.return_value.getresponse.return_value = response
            result = reader._fetch_pinned('news.example.org', '93.184.216.34', '/story')
        self.assertEqual(result.text, 'Source text.')
        connect.assert_called_once_with(('93.184.216.34', 443), timeout=reader.TIMEOUT)
        self.assertEqual(context.return_value.wrap_socket.call_args.kwargs['server_hostname'], 'news.example.org')

    @patch('source_reader.socket.getaddrinfo', return_value=dns('2001:4860:4860::8888', '93.184.216.34'))
    def test_connection_retries_only_other_validated_addresses(self, resolve):
        with patch('source_reader._fetch_pinned', side_effect=[OSError('unreachable'), reader.SourceResult('ok', text='Article')]) as fetch:
            result = reader._read_source('https://news.example.org/story')
        self.assertEqual(result.status, 'ok')
        self.assertEqual(fetch.call_args_list[1].args[1], '93.184.216.34')

    def test_redirects_pdfs_and_large_pages_are_not_read(self):
        for status, content_type, body, expected in [(302, 'text/html', b'', 'unavailable'),
                                                      (403, 'text/html', b'', 'blocked'),
                                                      (429, 'text/html', b'', 'blocked'),
                                                      (200, 'application/pdf', b'pdf', 'unsupported'),
                                                      (200, 'text/html', b'x' * (reader.MAX_BYTES + 1), 'unsupported')]:
            response = MagicMock(status=status)
            response.getheader.side_effect = lambda name, default='': {'Content-Type': content_type, 'Content-Encoding': 'identity'}.get(name, default)
            response.read.return_value = body
            with patch('source_reader.socket.create_connection'), patch('source_reader.ssl.create_default_context'), \
                 patch('source_reader.http.client.HTTPSConnection') as factory:
                factory.return_value.getresponse.return_value = response
                self.assertEqual(reader._fetch_pinned('example.org', '93.184.216.34', '/').status, expected)

    def test_metadata_and_hidden_content(self):
        parser = reader.ArticleText()
        parser.feed('<meta property="og:description" content="A description"><body>Article<script>secret</script></body>')
        self.assertEqual(parser.metadata, ['Page description: A description'])
        self.assertEqual(parser.parts, ['Article'])

    def test_conflicting_publication_metadata_does_not_choose_a_date(self):
        response = MagicMock(status=200)
        response.getheader.side_effect = lambda name, default='': {'Content-Type': 'text/html', 'Content-Encoding': 'identity'}.get(name, default)
        response.headers.get_content_charset.return_value = 'utf-8'
        response.read.return_value = (b'<meta property="article:published_time" content="2025-01-02">'
                                      b'<meta name="datePublished" content="2026-01-02"><p>Content</p>')
        with patch('source_reader.socket.create_connection'), patch('source_reader.ssl.create_default_context'), \
             patch('source_reader.http.client.HTTPSConnection') as factory:
            factory.return_value.getresponse.return_value = response
            result = reader._fetch_pinned('example.org', '93.184.216.34', '/')
        self.assertEqual(result.status, 'ok')
        self.assertEqual(result.published_date, '')
