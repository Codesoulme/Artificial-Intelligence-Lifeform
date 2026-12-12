"""Document and web adapters that route external text into memory candidates."""

from dataclasses import dataclass
from html.parser import HTMLParser
import io
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from spora.research_explicit_facts import (
    extract_embedded_fact_payload,
    parse_fact_payload,
    validate_fact_evidence,
)


DEFAULT_MAX_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_CHARS = 384
DEFAULT_MAX_EXTRACTED_CHARS = 5 * 1024 * 1024
_OCR_ENGINE = None


@dataclass(frozen=True)
class IngestedChunk:
    text: str
    span_count: int


@dataclass(frozen=True)
class IngestionResult:
    chunks: tuple[IngestedChunk, ...]
    facts: dict

    def __iter__(self):
        return iter(self.chunks)

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, index):
        return self.chunks[index]


class VisibleTextParser(HTMLParser):
    BLOCK_TAGS = {
        'article', 'br', 'div', 'footer', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
        'header', 'li', 'main', 'p', 'section', 'table', 'td', 'th', 'tr',
    }
    SKIP_TAGS = {'script', 'style', 'noscript', 'svg'}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        elif not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append('\n')

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
        elif not self.skip_depth and tag in self.BLOCK_TAGS:
            self.parts.append('\n')

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)


def normalize_text(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n').replace('\x00', '')
    text = re.sub(r'[ \t\f\v]+', ' ', text)
    text = re.sub(r' *\n *', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def html_to_text(html):
    parser = VisibleTextParser()
    parser.feed(html)
    parser.close()
    return normalize_text(''.join(parser.parts))


def chunk_text(text, *, max_chars=DEFAULT_MAX_CHARS):
    if not isinstance(max_chars, int) or not 64 <= max_chars <= 2048:
        raise ValueError('Invalid external text chunk size')
    normalized = normalize_text(text)
    if not normalized:
        return []
    paragraphs = [part.strip() for part in re.split(r'\n\s*\n', normalized) if part.strip()]
    chunks = []
    current = ''
    for paragraph in paragraphs:
        sentences = [
            part.strip()
            for part in re.split(r'(?<=[。！？.!?])\s*', paragraph)
            if part.strip()
        ]
        for sentence in sentences:
            while len(sentence) > max_chars:
                if current:
                    chunks.append(current)
                    current = ''
                chunks.append(sentence[:max_chars])
                sentence = sentence[max_chars:]
            candidate = f'{current}\n{sentence}'.strip() if current else sentence
            if len(candidate) <= max_chars:
                current = candidate
            else:
                chunks.append(current)
                current = sentence
    if current:
        chunks.append(current)
    return chunks


def _read_docx(path, max_chars):
    from docx import Document

    document = Document(path)
    parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)
    text = normalize_text('\n'.join(parts))
    if len(text) > max_chars:
        raise ValueError('DOCX extracted text exceeds limit')
    return text


def ocr_image_bytes(image_bytes, *, minimum_confidence=.3):
    global _OCR_ENGINE
    from PIL import Image
    import numpy as np
    from rapidocr_onnxruntime import RapidOCR

    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    result, _ = _OCR_ENGINE(np.array(image))
    lines = []
    for row in result or ():
        if len(row) < 3 or float(row[2]) < minimum_confidence:
            continue
        text = str(row[1]).strip()
        if text:
            lines.append(text)
    return lines


def _read_pdf(path, max_chars, *, ocr=True):
    import pymupdf
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    if reader.is_encrypted and reader.decrypt('') == 0:
        raise ValueError('Encrypted PDF documents are not supported')
    parts = [reader.pages[page_number].extract_text() or '' for page_number in range(len(reader.pages))]
    if ocr:
        low_text_pages = [
            page_number for page_number, text in enumerate(parts)
            if len(text.strip()) < 20
        ]
        if low_text_pages:
            document = pymupdf.open(path)
            try:
                for page_number in low_text_pages:
                    page = document[page_number]
                    pixmap = page.get_pixmap(
                        matrix=pymupdf.Matrix(2, 2),
                        colorspace=pymupdf.csRGB,
                        alpha=False,
                    )
                    ocr_text = '\n'.join(ocr_image_bytes(pixmap.tobytes('png')))
                    if ocr_text:
                        parts[page_number] = ocr_text
            finally:
                document.close()
    total = 0
    normalized_parts = []
    for text in parts:
        total += len(text)
        if total > max_chars:
            raise ValueError('PDF extracted text exceeds limit')
        if text.strip():
            normalized_parts.append(text)
    return normalize_text('\n\n'.join(normalized_parts))


def read_document(path, *, max_bytes=DEFAULT_MAX_BYTES, max_chars=DEFAULT_MAX_EXTRACTED_CHARS,
                  ocr=True):
    path = Path(path)
    if not path.is_file():
        raise ValueError('Document path is not a file')
    if not isinstance(max_chars, int) or not 1024 <= max_chars <= 20 * 1024 * 1024:
        raise ValueError('Invalid extracted document size limit')
    raw = path.read_bytes()
    if len(raw) > max_bytes:
        raise ValueError('Document exceeds external source size limit')
    suffix = path.suffix.lower()
    if suffix == '.docx':
        text = _read_docx(path, max_chars)
    elif suffix == '.pdf':
        text = _read_pdf(path, max_chars, ocr=ocr)
    elif suffix not in {'.txt', '.md', ''}:
        raise ValueError('Unsupported document format')
    else:
        if b'\x00' in raw:
            raise ValueError('Binary documents are not supported')
        try:
            text = raw.decode('utf-8-sig')
        except UnicodeDecodeError as error:
            raise ValueError('Document must be UTF-8') from error
        text = normalize_text(text)
    if len(text) > max_chars:
        raise ValueError('Extracted document text exceeds limit')
    if not text:
        raise ValueError('Document contains no extractable text')
    return text


def fetch_web_text(url, *, timeout=20, max_bytes=DEFAULT_MAX_BYTES):
    parsed = urlparse(url)
    if parsed.scheme not in {'http', 'https'} or not parsed.netloc or parsed.username:
        raise ValueError('Web source must be an http or https URL without user info')
    request = Request(url, headers={'User-Agent': 'SPORA-External-Memory/1.0'})
    with urlopen(request, timeout=timeout) as response:
        body = response.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise ValueError('Web source exceeds external source size limit')
        content_type = response.headers.get_content_type()
        charset = response.headers.get_content_charset() or 'utf-8'
    try:
        text = body.decode(charset)
    except (LookupError, UnicodeDecodeError) as error:
        raise ValueError('Web source encoding is unsupported') from error
    if content_type in {'text/html', 'application/xhtml+xml'}:
        text = html_to_text(text)
    else:
        text = normalize_text(text)
    return content_type, text


def find_headless_browser(explicit=None):
    if explicit is not None:
        path = Path(explicit)
        if not path.is_file():
            raise ValueError('Configured browser executable does not exist')
        return str(path)
    candidates = [
        Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'),
        Path(r'C:\Program Files\Microsoft\Edge\Application\msedge.exe'),
        Path(r'C:\Program Files\Google\Chrome\Application\chrome.exe'),
        Path(r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe'),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    command = shutil.which('msedge') or shutil.which('chrome') or shutil.which('chromium')
    if command:
        return command
    raise ValueError('No supported headless browser was found')


def fetch_rendered_web_text(url, *, browser=None, timeout=30, max_bytes=DEFAULT_MAX_BYTES):
    parsed = urlparse(url)
    if parsed.scheme not in {'http', 'https'} or not parsed.netloc or parsed.username:
        raise ValueError('Rendered web source must be an http or https URL without user info')
    if not 1 <= timeout <= 300:
        raise ValueError('Invalid rendered web timeout')
    executable = find_headless_browser(browser)
    with TemporaryDirectory(prefix='spora-browser-') as profile:
        try:
            completed = subprocess.run(
                [
                    executable,
                    '--headless=new',
                    '--disable-gpu',
                    '--disable-extensions',
                    '--no-sandbox',
                    f'--user-data-dir={profile}',
                    '--dump-dom',
                    url,
                ],
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError('Rendered web source timed out') from error
    if completed.returncode != 0:
        message = completed.stderr.decode('utf-8', errors='replace')[:500]
        raise ValueError(f'Headless browser failed: {message}')
    if len(completed.stdout) > max_bytes:
        raise ValueError('Rendered web source exceeds external source size limit')
    try:
        html = completed.stdout.decode('utf-8')
    except UnicodeDecodeError as error:
        raise ValueError('Rendered web source is not UTF-8') from error
    text = html_to_text(html)
    if not text:
        raise ValueError('Rendered web source contains no extractable text')
    return text


def ingest_text(learned, text, *, source_kind, max_chars=DEFAULT_MAX_CHARS,
                explicit_facts=None, source_ref=None):
    if source_kind not in {'document', 'web'}:
        raise ValueError('External text adapter supports document or web sources')
    embedded_payload, visible_text = extract_embedded_fact_payload(text)
    if explicit_facts is not None and embedded_payload is not None:
        raise ValueError('Explicit facts were supplied twice')
    if explicit_facts is None and embedded_payload is not None:
        explicit_facts = parse_fact_payload(embedded_payload)
    facts = validate_fact_evidence(tuple(explicit_facts or ()), visible_text)
    if facts and not hasattr(learned, 'observe_facts'):
        raise ValueError('Fact ingestion requires an explicit fact ledger')

    chunks = chunk_text(visible_text, max_chars=max_chars)
    if hasattr(learned, 'observe_external_bundle'):
        bundle = learned.observe_external_bundle(
            chunks,
            source_kind=source_kind,
            facts=facts,
            source_ref=source_ref,
        )
        return IngestionResult(
            tuple(
                IngestedChunk(chunk, len(spans))
                for chunk, spans in zip(chunks, bundle['spans'], strict=True)
            ),
            bundle['facts'],
        )

    ingested = []
    for chunk in chunks:
        spans = learned.observe_external_text(chunk, source_kind=source_kind)
        ingested.append(IngestedChunk(chunk, len(spans)))
    fact_summary = (
        learned.observe_facts(
            facts,
            source_kind=source_kind,
            source_ref=source_ref,
        )
        if facts
        else {'observed': [], 'facts': {}, 'conflicts': []}
    )
    return IngestionResult(tuple(ingested), fact_summary)


def ingest_document(learned, path, *, max_chars=DEFAULT_MAX_CHARS, ocr=True,
                    explicit_facts=None):
    path = Path(path)
    return ingest_text(
        learned,
        read_document(path, ocr=ocr),
        source_kind='document',
        max_chars=max_chars,
        explicit_facts=explicit_facts,
        source_ref=str(path.resolve()),
    )


def ingest_web(learned, url, *, max_chars=DEFAULT_MAX_CHARS, rendered=False, browser=None,
               explicit_facts=None):
    if rendered:
        text = fetch_rendered_web_text(url, browser=browser)
    else:
        _, text = fetch_web_text(url)
    return ingest_text(
        learned,
        text,
        source_kind='web',
        max_chars=max_chars,
        explicit_facts=explicit_facts,
        source_ref=url,
    )
