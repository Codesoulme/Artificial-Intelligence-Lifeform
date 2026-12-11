import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from spora.research_external_sources import (
    chunk_text, fetch_web_text, html_to_text, ingest_document, ingest_text,
    read_document,
)


class FakeHeaders:
    def get_content_type(self):
        return 'text/html'

    def get_content_charset(self):
        return 'utf-8'


class FakeResponse:
    def __init__(self, body):
        self.body = body
        self.headers = FakeHeaders()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self, limit):
        return self.body[:limit]


class FakeLearned:
    def __init__(self):
        self.seen = []

    def observe_external_text(self, text, *, source_kind):
        self.seen.append((source_kind, text))
        return (object(),)


class ExternalSourceTests(unittest.TestCase):
    def test_html_visible_text_skips_scripts_and_keeps_blocks(self):
        html = '<main><h1>通知</h1><script>坏内容</script><p>赵晴负责签到。</p></main>'
        text = html_to_text(html)
        self.assertIn('通知', text)
        self.assertIn('赵晴负责签到。', text)
        self.assertNotIn('坏内容', text)

    def test_chunking_respects_limit_and_preserves_text(self):
        text = '第一段。第二句。' * 30
        chunks = chunk_text(text, max_chars=64)
        self.assertTrue(chunks)
        self.assertTrue(all(0 < len(chunk) <= 64 for chunk in chunks))
        self.assertEqual(''.join(chunks).replace('\n', ''), text)

    def test_document_and_adapter_queue_external_chunks(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'notice.txt'
            path.write_text('赵晴负责签到。\n\n韩州负责发资料。', encoding='utf-8')
            self.assertEqual(read_document(path), '赵晴负责签到。\n\n韩州负责发资料。')
            learned = FakeLearned()
            chunks = ingest_document(learned, path, max_chars=64)
            self.assertEqual(len(chunks), 1)
            self.assertEqual([kind for kind, _ in learned.seen], ['document'])

    def test_web_fetch_converts_html_to_text(self):
        response = FakeResponse('<html><body><p>苏瑶负责拍照。</p></body></html>'.encode())
        with patch('spora.research_external_sources.urlopen', return_value=response):
            content_type, text = fetch_web_text('https://example.com/notice')
        self.assertEqual(content_type, 'text/html')
        self.assertEqual(text, '苏瑶负责拍照。')

    def test_ingest_text_rejects_trusted_source(self):
        with self.assertRaises(ValueError):
            ingest_text(FakeLearned(), '内容', source_kind='user_statement')


if __name__ == '__main__':
    unittest.main()
