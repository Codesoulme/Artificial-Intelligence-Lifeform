import json
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from spora.research_external_sources import (
    chunk_text, fetch_rendered_web_text, fetch_web_text, find_headless_browser,
    html_to_text, ingest_document, ingest_text, read_document,
)
from spora.research_explicit_facts import parse_fact_payload


def minimal_pdf(text):
    escaped = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
    stream = f'BT /F1 12 Tf 20 100 Td ({escaped}) Tj ET'.encode('ascii')
    objects = [
        b'<< /Type /Catalog /Pages 2 0 R >>',
        b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
        b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] '
        b'/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
        b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
        f'<< /Length {len(stream)} >>\nstream\n'.encode() + stream + b'\nendstream',
    ]
    content = bytearray(b'%PDF-1.4\n')
    offsets = [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(content))
        content.extend(f'{index} 0 obj\n'.encode() + obj + b'\nendobj\n')
    xref = len(content)
    content.extend(f'xref\n0 {len(objects) + 1}\n'.encode())
    content.extend(b'0000000000 65535 f \n')
    for offset in offsets[1:]:
        content.extend(f'{offset:010d} 00000 n \n'.encode())
    content.extend(
        f'trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n'
        f'startxref\n{xref}\n%%EOF\n'.encode()
    )
    return bytes(content)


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
        self.fact_calls = []

    def observe_external_text(self, text, *, source_kind):
        self.seen.append((source_kind, text))
        return (object(),)

    def observe_facts(self, facts, *, source_kind, source_ref=None):
        self.fact_calls.append((tuple(facts), source_kind, source_ref))
        return {
            'observed': [fact.fact for fact in facts],
            'facts': {fact.fact: fact.value for fact in facts},
            'conflicts': [],
        }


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

    def test_document_embedded_facts_use_evidence_checked_ledger(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'notice.md'
            fact_payload = {
                'format': 'spora-explicit-facts-v1',
                'facts': [{
                    'fact': 'formal',
                    'value': True,
                    'evidence': '会议要求正式着装。',
                }],
            }
            path.write_text(
                '<!-- spora-facts: '
                + json.dumps(fact_payload, ensure_ascii=False)
                + ' -->\n会议要求正式着装。',
                encoding='utf-8',
            )
            learned = FakeLearned()
            result = ingest_document(learned, path, max_chars=128)
            self.assertEqual(result.facts['observed'], ['formal'])
            self.assertEqual(len(learned.fact_calls), 1)
            self.assertEqual(learned.fact_calls[0][1:], (
                'document',
                str(path.resolve()),
            ))
            self.assertNotIn('spora-facts', learned.seen[0][1])

    def test_explicit_fact_evidence_must_be_in_document(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'notice.txt'
            path.write_text('正文没有对应证据。', encoding='utf-8')
            payload = {
                'format': 'spora-explicit-facts-v1',
                'facts': [{
                    'fact': 'formal',
                    'value': True,
                    'evidence': '会议要求正式着装。',
                }],
            }

            with self.assertRaises(ValueError):
                ingest_document(
                    FakeLearned(),
                    path,
                    explicit_facts=parse_fact_payload(payload),
                )

    def test_docx_and_pdf_documents_are_extracted(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            from docx import Document

            docx_path = root / 'notice.docx'
            document = Document()
            document.add_paragraph('赵晴负责签到。')
            table = document.add_table(rows=1, cols=1)
            table.cell(0, 0).text = '韩州负责发资料。'
            document.save(docx_path)
            docx_text = read_document(docx_path)
            self.assertIn('赵晴负责签到。', docx_text)
            self.assertIn('韩州负责发资料。', docx_text)

            pdf_path = root / 'notice.pdf'
            pdf_path.write_bytes(minimal_pdf('Zhao Qing handles sign-in.'))
            pdf_text = read_document(pdf_path)
            self.assertIn('Zhao Qing', pdf_text)

    def test_scanned_pdf_uses_ocr_fallback(self):
        font_path = Path(r'C:\Windows\Fonts\msyh.ttc')
        if not font_path.is_file():
            self.skipTest('Chinese OCR test font is unavailable')
        with TemporaryDirectory() as directory:
            import pymupdf
            from PIL import Image, ImageDraw, ImageFont

            root = Path(directory)
            image = Image.new('RGB', (900, 240), 'white')
            draw = ImageDraw.Draw(image)
            font = ImageFont.truetype(str(font_path), 46)
            draw.text((40, 70), '顾宁负责核对名单。', font=font, fill='black')
            image_path = root / 'scan.png'
            image.save(image_path)
            pdf_path = root / 'scan.pdf'
            document = pymupdf.open()
            page = document.new_page(width=900, height=240)
            page.insert_image(page.rect, filename=str(image_path))
            document.save(pdf_path)
            document.close()

            text = read_document(pdf_path)
            self.assertIn('负责', text)
            self.assertIn('核对名单', text)
            with self.assertRaises(ValueError):
                read_document(pdf_path, ocr=False)

    def test_web_fetch_converts_html_to_text(self):
        response = FakeResponse('<html><body><p>苏瑶负责拍照。</p></body></html>'.encode())
        with patch('spora.research_external_sources.urlopen', return_value=response):
            content_type, text = fetch_web_text('https://example.com/notice')
        self.assertEqual(content_type, 'text/html')
        self.assertEqual(text, '苏瑶负责拍照。')

    def test_rendered_web_uses_headless_browser_dom(self):
        with TemporaryDirectory() as directory:
            browser = Path(directory) / 'browser.exe'
            browser.write_bytes(b'stub')
            completed = CompletedProcess(
                args=[], returncode=0,
                stdout='<html><body><div>顾宁负责核对名单。</div></body></html>'.encode(),
                stderr=b'',
            )
            with patch('spora.research_external_sources.subprocess.run', return_value=completed) as run:
                text = fetch_rendered_web_text(
                    'https://example.com/app', browser=browser,
                )
            self.assertEqual(text, '顾宁负责核对名单。')
            self.assertIn('--dump-dom', run.call_args.args[0])
            self.assertEqual(find_headless_browser(browser), str(browser))

    def test_ingest_text_rejects_trusted_source(self):
        with self.assertRaises(ValueError):
            ingest_text(FakeLearned(), '内容', source_kind='user_statement')


if __name__ == '__main__':
    unittest.main()
