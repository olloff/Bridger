"""
Google Gemini backend — POST audio to the Gemini API's Interactions
endpoint using the dedicated speech-to-text model (``gemini-transcribe-1``).

Uses aiohttp (already a project dep); no Google SDK needed. The audio is
sent inline (base64) in a single request, which covers voice notes many
times over — anything larger than the inline cap is skipped.

Unlike the OpenAI backend, a language *priority list* is honored here: the
API takes several language hints at once and still auto-detects (and
follows code-switching) when the speech is in none of them.

Requests are sent with ``store: false`` so Google does not keep the
interaction (default retention is 55 days on the paid tier). On the free
tier Google may still use submitted audio to improve its products — use a
paid key for private chats.
"""

import asyncio
import base64
import os

import aiohttp

from bridge.transcription.base import Transcriber
from bridge.utils.logger import get_logger

logger = get_logger("transcription.gemini")

DEFAULT_MODEL = "gemini-transcribe-1"

_API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
# Pins the response shape this module parses (``steps[].content[].text``).
_API_REVISION = "2026-05-20"
# Inline requests are capped at 20 MB *after* base64 (+33%), prompts included.
_INLINE_MAX_BYTES = 14 * 1024 * 1024
_TIMEOUT = 180.0

# ISO 639 code (what `voice_transcription.language` uses) → the BCP-47
# locale Gemini Transcribe documents for that language.
_LOCALES = {
    "af": "af-ZA", "am": "am-ET", "ar": "ar-EG", "as": "as-IN", "az": "az-AZ",
    "be": "be-BY", "bg": "bg-BG", "bn": "bn-BD", "bs": "bs-BA", "ca": "ca-ES",
    "ceb": "ceb", "cs": "cs-CZ", "da": "da-DK", "de": "de-DE", "el": "el-GR",
    "en": "en-US", "es": "es-419", "et": "et-EE", "fa": "fa-IR", "fi": "fi-FI",
    "fil": "fil-PH", "fr": "fr-FR", "gl": "gl-ES", "gu": "gu-IN", "ha": "ha-NG",
    "he": "he-IL", "hi": "hi-IN", "hr": "hr-HR", "hu": "hu-HU", "hy": "hy-AM",
    "id": "id-ID", "is": "is-IS", "it": "it-IT", "iw": "he-IL", "ja": "ja-JP",
    "jv": "jv-ID", "ka": "ka-GE", "kk": "kk-KZ", "km": "km-KH", "kn": "kn-IN",
    "ko": "ko-KR", "ky": "ky-KG", "ln": "ln-CD", "lt": "lt-LT", "lv": "lv-LV",
    "mk": "mk-MK", "ml": "ml-IN", "mn": "mn-MN", "mr": "mr-IN", "ms": "ms-MY",
    "mt": "mt-MT", "my": "my-MM", "nb": "nb-NO", "ne": "ne-NP", "nl": "nl-NL",
    "no": "nb-NO", "or": "or-IN", "pa": "pa-IN", "pl": "pl-PL", "pt": "pt-BR",
    "ro": "ro-RO", "ru": "ru-RU", "sk": "sk-SK", "sl": "sl-SI", "sr": "sr-RS",
    "sv": "sv-SE", "sw": "sw-KE", "te": "te-IN", "tg": "tg-TJ", "th": "th-TH",
    "tl": "fil-PH", "tr": "tr-TR", "uk": "uk-UA", "uz": "uz-UZ", "vi": "vi-VN",
    "yue": "yue-Hant-HK", "zh": "cmn-Hans-CN",
}

_EXT_MIME = {
    ".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/opus",
    ".mp3": "audio/mp3", ".m4a": "audio/m4a", ".mp4": "audio/m4a",
    ".aac": "audio/aac", ".wav": "audio/wav", ".flac": "audio/flac",
    ".aiff": "audio/aiff", ".aif": "audio/aiff", ".webm": "audio/webm",
}


def _canonical_tag(tag: str) -> str:
    """Normalize the case of a BCP-47 tag: ``uk-ua`` → ``uk-UA``,
    ``cmn-hans-cn`` → ``cmn-Hans-CN``."""
    parts = [p for p in tag.replace("_", "-").split("-") if p]
    out = []
    for index, part in enumerate(parts):
        if index == 0: out.append(part.lower())
        elif len(part) == 4 and part.isalpha(): out.append(part.title())
        elif len(part) == 2 and part.isalpha(): out.append(part.upper())
        else: out.append(part)
    return "-".join(out)


def language_codes(language) -> list[str]:
    """Turn a ``voice_transcription.language`` value into Gemini language hints.

    Accepts ``None`` / ``"auto"`` (→ no hints, auto-detect), one ISO code,
    or a priority list. Bare codes are mapped to the documented locale; a
    value that already carries a region (``pt-PT``) is passed through.
    Codes the model has no locale for are dropped rather than sent — an
    unknown hint would fail the request, a missing one only means
    auto-detect."""
    if language is None: return []
    items = language if isinstance(language, (list, tuple)) else [language]
    codes: list[str] = []
    for item in items:
        code = str(item).strip()
        if not code or code.lower() == "auto": continue
        if "-" in code or "_" in code: tag = _canonical_tag(code)
        else: tag = _LOCALES.get(code.lower())
        if tag and tag not in codes: codes.append(tag)
    return codes


def sniff_mime(path: str, head: bytes) -> str:
    """MIME type for the audio at *path*, from its first bytes.

    The platforms save every voice attachment as ``.ogg`` even when a
    client sent an MP3 or M4A "voice memo", so the content is trusted over
    the extension."""
    if head.startswith(b"OggS"): return "audio/ogg"
    if head.startswith(b"fLaC"): return "audio/flac"
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE": return "audio/wav"
    if head.startswith(b"FORM") and head[8:12] in (b"AIFF", b"AIFC"): return "audio/aiff"
    if head[4:8] == b"ftyp": return "audio/m4a"
    if head.startswith(b"\x1a\x45\xdf\xa3"): return "audio/webm"
    if head.startswith(b"ID3"): return "audio/mp3"
    if len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:
        # MPEG sync word. Layer bits 00 = ADTS AAC, otherwise MP1/2/3.
        return "audio/aac" if (head[1] & 0x06) == 0 else "audio/mp3"
    return _EXT_MIME.get(os.path.splitext(path)[1].lower(), "audio/ogg")


def extract_text(payload) -> str | None:
    """Pull the transcript out of an Interactions API response body."""
    if not isinstance(payload, dict): return None
    direct = payload.get("output_text")
    if isinstance(direct, str) and direct.strip(): return direct.strip()

    def _texts(blocks) -> list[str]:
        found = []
        for block in blocks or []:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                if block["text"].strip(): found.append(block["text"].strip())
        return found

    chunks: list[str] = []
    for step in payload.get("steps") or []:
        if isinstance(step, dict) and step.get("type", "model_output") == "model_output":
            chunks.extend(_texts(step.get("content")))
    if not chunks:
        chunks = _texts(payload.get("outputs"))  # older response shape
    return " ".join(chunks) or None


def _read_base64(path: str) -> tuple[str, str]:
    with open(path, "rb") as fh:
        raw = fh.read()
    return base64.b64encode(raw).decode("ascii"), sniff_mime(path, raw[:16])


class GeminiTranscriber(Transcriber):
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL):
        self.api_key = api_key
        self.model = model
        self._session: aiohttp.ClientSession | None = None
        self._dropped_languages: set[str] = set()

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=_TIMEOUT)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    def _hints(self, language) -> list[str]:
        codes = language_codes(language)
        requested = language if isinstance(language, (list, tuple)) else [language]
        for item in requested:
            code = str(item or "").strip().lower()
            if not code or code == "auto" or "-" in code or "_" in code or code in _LOCALES: continue
            if code not in self._dropped_languages:
                self._dropped_languages.add(code)
                logger.info("Gemini backend: no locale known for language %r — left to auto-detect", code)
        return codes

    async def transcribe(self, path: str, language: "str | list[str] | None" = None) -> str | None:
        if not path or not os.path.isfile(path):
            return None
        try:
            size = os.path.getsize(path)
        except OSError:
            return None
        if size > _INLINE_MAX_BYTES:
            logger.warning(
                "voice file %s is %.1f MB > Gemini inline cap %.0f MB — skipping",
                os.path.basename(path), size / (1024 * 1024), _INLINE_MAX_BYTES / (1024 * 1024),
            )
            return None

        try:
            data, mime_type = await asyncio.to_thread(_read_base64, path)
        except OSError as exc:
            logger.warning("Gemini backend: cannot read %s: %s", os.path.basename(path), exc)
            return None

        body: dict = {
            "model": self.model,
            "store": False,
            "input": [{"type": "audio", "data": data, "mime_type": mime_type}],
        }
        codes = self._hints(language)
        if codes:
            body["generation_config"] = {"transcription_config": {"language_codes": codes}}
        return await self._post(body)

    async def _post(self, body: dict) -> str | None:
        """POST one interaction and return the plain transcript (or ``None``)."""
        headers = {
            # Header, not a ?key= query parameter: URLs end up in logs.
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
            "Api-Revision": _API_REVISION,
        }
        try:
            session = self._get_session()
            async with session.post(_API_URL, json=body, headers=headers) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    logger.warning("Gemini transcription failed (%d): %s", resp.status, text[:300])
                    return None
                payload = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as exc:
            logger.warning("Gemini transcription transport error: %s", exc)
            return None

        status = payload.get("status") if isinstance(payload, dict) else None
        if status not in (None, "completed"):
            logger.warning("Gemini transcription ended with status %r", status)
            return None
        return extract_text(payload)
