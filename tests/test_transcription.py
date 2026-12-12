"""
Tests for the voice-transcription subsystem.

Covers the pure parts: config parsing and the provider-registry factory.
The actual transcription network/local calls are not exercised here —
they're isolated behind ``Transcriber.transcribe`` and require live deps.
"""

import sys
import unittest
from unittest.mock import MagicMock

# Stub heavy / network deps so the transcription modules import cleanly.
sys.modules.setdefault("aiohttp", MagicMock())

from bridge.transcription import get_transcriber
from bridge.transcription.openai_whisper import OpenAITranscriber
from bridge.utils.config import platform_voice_transcription_config


class TestVoiceTranscriptionConfig(unittest.TestCase):
    def test_disabled_returns_none(self):
        self.assertIsNone(platform_voice_transcription_config({}))
        self.assertIsNone(platform_voice_transcription_config({"voice_transcription": {"enabled": False}}))

    def test_no_outputs_returns_none(self):
        # If neither output toggle is on, there's nothing to do.
        cfg = platform_voice_transcription_config({
            "voice_transcription": {
                "enabled": True,
                "reply_with_transcript": False,
                "bridge_with_transcript": False,
            }
        })
        self.assertIsNone(cfg)

    def test_defaults_with_bridge_only(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "openai_api_key": "sk-x"}
        })
        # bridge_with_transcript defaults True; reply_with_transcript defaults False.
        self.assertTrue(cfg["bridge_with_transcript"])
        self.assertFalse(cfg["reply_with_transcript"])
        self.assertEqual(cfg["provider"], "openai")
        self.assertEqual(cfg["openai_model"], "whisper-1")
        self.assertEqual(cfg["local_model"], "small")
        self.assertEqual(cfg["max_duration_seconds"], 600.0)
        self.assertIsNone(cfg["language"])

    def test_provider_normalized(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "provider": "  LOCAL "}
        })
        self.assertEqual(cfg["provider"], "local")

    def test_max_duration_invalid_falls_back(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "max_duration_seconds": "abc"}
        })
        self.assertEqual(cfg["max_duration_seconds"], 600.0)

    def test_max_duration_negative_clamped(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "max_duration_seconds": -10}
        })
        self.assertEqual(cfg["max_duration_seconds"], 0.0)

    def test_language_auto_kept_as_string(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "language": "auto"}
        })
        self.assertEqual(cfg["language"], "auto")

    def test_language_scalar_forced(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "language": "  UK "}
        })
        # A scalar stays a scalar (forced single language), unchanged behavior.
        self.assertEqual(cfg["language"], "UK")

    def test_language_priority_list(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "language": ["UK", "en", " ru "]}
        })
        # A list becomes a lowercased, trimmed priority list.
        self.assertEqual(cfg["language"], ["uk", "en", "ru"])

    def test_language_list_drops_auto_and_empty(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "language": ["uk", "auto", "", "en"]}
        })
        self.assertEqual(cfg["language"], ["uk", "en"])

    def test_language_list_all_auto_becomes_none(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "language": ["auto", ""]}
        })
        self.assertIsNone(cfg["language"])

    def test_reply_only_no_bridge(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {
                "enabled": True,
                "reply_with_transcript": True,
                "bridge_with_transcript": False,
            }
        })
        self.assertTrue(cfg["reply_with_transcript"])
        self.assertFalse(cfg["bridge_with_transcript"])

    def test_api_key_passthrough_and_strip(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "openai_api_key": "  sk-abc  "}
        })
        self.assertEqual(cfg["openai_api_key"], "sk-abc")


class TestTranscriberFactory(unittest.TestCase):
    def test_openai_requires_key(self):
        cfg = {"provider": "openai", "openai_model": "whisper-1"}
        self.assertIsNone(get_transcriber(cfg))

    def test_openai_with_key_returns_instance(self):
        cfg = {"provider": "openai", "openai_api_key": "sk-x", "openai_model": "whisper-1"}
        t = get_transcriber(cfg)
        self.assertIsInstance(t, OpenAITranscriber)
        self.assertEqual(t.api_key, "sk-x")
        self.assertEqual(t.model, "whisper-1")

    def test_unknown_provider(self):
        self.assertIsNone(get_transcriber({"provider": "elevenlabs"}))

    def test_local_provider_returns_instance_without_faster_whisper_check(self):
        # The factory itself doesn't import faster-whisper — that's lazy
        # inside the first transcribe() call. So the factory always returns
        # a LocalTranscriber object for provider=local; the import only
        # fails later if faster-whisper isn't installed.
        from bridge.transcription.local_whisper import LocalTranscriber
        t = get_transcriber({"provider": "local", "local_model": "tiny"})
        self.assertIsInstance(t, LocalTranscriber)
        self.assertEqual(t.model_name, "tiny")


class TestLocalPriority(unittest.TestCase):
    """Exercise the local backend's priority/auto-fallback selection with a
    lightweight fake model — no faster-whisper needed."""

    def _model(self, script):
        from types import SimpleNamespace

        class FakeModel:
            def __init__(self, script):
                self.script = script
                self.calls = []

            def transcribe(self, path, language=None, beam_size=1):
                self.calls.append(language)
                lang, prob, all_probs, text = self.script[len(self.calls) - 1]
                info = SimpleNamespace(
                    language=lang, language_probability=prob, all_language_probs=all_probs,
                )
                return ([SimpleNamespace(text=text)], info)

        return FakeModel(script)

    def test_distribution_honors_priority_order(self):
        from bridge.transcription.local_whisper import _transcribe_priority
        # Auto picks ru, but uk is a plausible candidate and higher priority.
        m = self._model([
            ("ru", 0.5, [("ru", 0.5), ("uk", 0.4), ("en", 0.05)], "privet"),
            ("uk", 0.99, None, "привіт"),
        ])
        self.assertEqual(_transcribe_priority(m, "x", ["uk", "ru"]), "привіт")
        self.assertEqual(m.calls, [None, "uk"])  # forced uk on second pass

    def test_distribution_keeps_auto_when_nothing_plausible(self):
        from bridge.transcription.local_whisper import _transcribe_priority
        # Confidently German — none of the listed langs is plausible → auto.
        m = self._model([
            ("de", 0.95, [("de", 0.95), ("uk", 0.01), ("en", 0.01)], "hallo welt"),
        ])
        self.assertEqual(_transcribe_priority(m, "x", ["uk", "en"]), "hallo welt")
        self.assertEqual(m.calls, [None])  # single decode, no forcing

    def test_distribution_preferred_top_no_second_pass(self):
        from bridge.transcription.local_whisper import _transcribe_priority
        m = self._model([
            ("uk", 0.9, [("uk", 0.9), ("ru", 0.05)], "привіт"),
        ])
        self.assertEqual(_transcribe_priority(m, "x", ["uk", "en"]), "привіт")
        self.assertEqual(m.calls, [None])

    def test_no_distribution_falls_back_to_confidence(self):
        from bridge.transcription.local_whisper import _transcribe_priority
        # Older faster-whisper: all_language_probs=None. Low confidence forces
        # the top-priority language.
        m = self._model([
            ("en", 0.30, None, "garbled"),
            ("uk", 0.99, None, "привіт"),
        ])
        self.assertEqual(_transcribe_priority(m, "x", ["uk", "en"]), "привіт")
        self.assertEqual(m.calls, [None, "uk"])

    def test_no_distribution_confident_keeps_auto(self):
        from bridge.transcription.local_whisper import _transcribe_priority
        m = self._model([
            ("ru", 0.97, None, "privet"),
        ])
        self.assertEqual(_transcribe_priority(m, "x", ["uk", "en"]), "privet")
        self.assertEqual(m.calls, [None])


class _FakeResponse:
    def __init__(self, status=200, payload=None, text=""):
        self.status = status
        self._payload = payload
        self._text = text

    async def __aenter__(self): return self
    async def __aexit__(self, *exc): return False
    async def json(self, content_type=None): return self._payload
    async def text(self): return self._text


class _FakeSession:
    closed = False

    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, url, json=None, headers=None):
        self.calls.append((url, json, headers))
        return self.response


class TestGeminiBackend(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import tempfile
        from bridge.transcription import gemini
        self.mod = gemini
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _file(self, name: str, content: bytes) -> str:
        import os
        path = os.path.join(self.tmp.name, name)
        with open(path, "wb") as fh: fh.write(content)
        return path

    def _transcriber(self, response):
        t = self.mod.GeminiTranscriber(api_key="g-key")
        t._session = _FakeSession(response)
        return t

    @staticmethod
    def _ok(text="привіт, як справи"):
        return _FakeResponse(payload={
            "id": "interactions/x", "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": text}]}],
        })

    # -- config / factory -------------------------------------------------
    def test_config_keys_and_defaults(self):
        cfg = platform_voice_transcription_config({
            "voice_transcription": {"enabled": True, "provider": "Gemini", "gemini_api_key": "  g-abc "}
        })
        self.assertEqual(cfg["provider"], "gemini")
        self.assertEqual(cfg["gemini_api_key"], "g-abc")
        self.assertEqual(cfg["gemini_model"], "gemini-transcribe-1")

    def test_factory_requires_key(self):
        self.assertIsNone(get_transcriber({"provider": "gemini"}))

    def test_factory_returns_instance_and_accepts_google_alias(self):
        t = get_transcriber({"provider": "gemini", "gemini_api_key": "g-1", "gemini_model": "gemini-3.5-transcribe"})
        self.assertIsInstance(t, self.mod.GeminiTranscriber)
        self.assertEqual((t.api_key, t.model), ("g-1", "gemini-3.5-transcribe"))
        default = get_transcriber({"provider": "google", "gemini_api_key": "g-2"})
        self.assertEqual(default.model, "gemini-transcribe-1")
        # Same key + model → the same reusable instance (one HTTP session).
        self.assertIs(get_transcriber({"provider": "google", "gemini_api_key": "g-2"}), default)

    # -- language hints ---------------------------------------------------
    def test_language_codes(self):
        codes = self.mod.language_codes
        self.assertEqual(codes(None), [])
        self.assertEqual(codes("auto"), [])
        self.assertEqual(codes("UK"), ["uk-UA"])
        self.assertEqual(codes(["uk", "en", "ru"]), ["uk-UA", "en-US", "ru-RU"])
        self.assertEqual(codes(["pt-pt", "cmn_hans_cn"]), ["pt-PT", "cmn-Hans-CN"])
        # Unknown bare codes are dropped (auto-detect), duplicates collapse.
        self.assertEqual(codes(["xx", "ru", "ru"]), ["ru-RU"])

    # -- content sniffing -------------------------------------------------
    def test_mime_is_taken_from_content_not_extension(self):
        sniff = self.mod.sniff_mime
        self.assertEqual(sniff("voice_t.ogg", b"OggS\x00\x02" + b"\0" * 10), "audio/ogg")
        self.assertEqual(sniff("voice_t.ogg", b"ID3\x04\x00" + b"\0" * 11), "audio/mp3")
        self.assertEqual(sniff("voice_t.ogg", b"\xff\xfb\x90\x00" + b"\0" * 12), "audio/mp3")
        self.assertEqual(sniff("voice_t.ogg", b"\xff\xf1\x50\x80" + b"\0" * 12), "audio/aac")
        self.assertEqual(sniff("voice_t.ogg", b"\x00\x00\x00\x1cftypM4A " + b"\0" * 4), "audio/m4a")
        self.assertEqual(sniff("voice_t.ogg", b"RIFF\x24\x00\x00\x00WAVEfmt "), "audio/wav")
        self.assertEqual(sniff("voice_t.ogg", b"fLaC" + b"\0" * 12), "audio/flac")
        self.assertEqual(sniff("voice_t.ogg", b"\x1a\x45\xdf\xa3" + b"\0" * 12), "audio/webm")
        # Unrecognized content falls back to the extension, then to ogg.
        self.assertEqual(sniff("clip.flac", b"????"), "audio/flac")
        self.assertEqual(sniff("clip.bin", b"????"), "audio/ogg")

    # -- response parsing -------------------------------------------------
    def test_extract_text_shapes(self):
        extract = self.mod.extract_text
        self.assertEqual(extract({"output_text": "  hi  "}), "hi")
        self.assertEqual(extract({"steps": [
            {"type": "thought", "content": [{"type": "text", "text": "ignore me"}]},
            {"type": "model_output", "content": [
                {"type": "text", "text": "one"}, {"type": "image", "data": "x"}, {"type": "text", "text": " two "},
            ]},
        ]}), "one two")
        self.assertEqual(extract({"outputs": [{"type": "text", "text": "legacy"}]}), "legacy")
        self.assertIsNone(extract({"steps": [{"type": "model_output", "content": [{"type": "text", "text": "  "}]}]}))
        self.assertIsNone(extract("not a dict"))

    # -- request ----------------------------------------------------------
    async def test_request_shape_and_result(self):
        import base64
        audio = b"OggS" + b"\x01\x02\x03" * 50
        path = self._file("voice_t.ogg", audio)
        t = self._transcriber(self._ok())
        self.assertEqual(await t.transcribe(path, language=["uk", "en", "ru"]), "привіт, як справи")

        ((url, body, headers),) = t._session.calls
        self.assertEqual(url, "https://generativelanguage.googleapis.com/v1beta/interactions")
        self.assertNotIn("g-key", url)                      # key travels in a header only
        self.assertEqual(headers["x-goog-api-key"], "g-key")
        self.assertEqual(body["model"], "gemini-transcribe-1")
        self.assertIs(body["store"], False)                 # no server-side retention
        (part,) = body["input"]
        self.assertEqual((part["type"], part["mime_type"]), ("audio", "audio/ogg"))
        self.assertEqual(base64.b64decode(part["data"]), audio)
        self.assertEqual(
            body["generation_config"],
            {"transcription_config": {"language_codes": ["uk-UA", "en-US", "ru-RU"]}},
        )

    async def test_auto_detect_sends_no_language_config(self):
        path = self._file("voice_t.ogg", b"OggS....")
        for language in (None, "auto", ["xx"]):
            t = self._transcriber(self._ok("ok"))
            self.assertEqual(await t.transcribe(path, language=language), "ok")
            self.assertNotIn("generation_config", t._session.calls[0][1])

    async def test_failures_return_none(self):
        path = self._file("voice_t.ogg", b"OggS....")
        t = self._transcriber(_FakeResponse(status=429, text='{"error": "quota"}'))
        self.assertIsNone(await t.transcribe(path))
        t = self._transcriber(_FakeResponse(payload={"status": "failed", "steps": []}))
        self.assertIsNone(await t.transcribe(path))
        t = self._transcriber(_FakeResponse(payload={"status": "completed", "steps": []}))
        self.assertIsNone(await t.transcribe(path))  # e.g. a silent clip

    async def test_oversized_or_missing_file_makes_no_request(self):
        from unittest.mock import patch
        path = self._file("voice_t.ogg", b"OggS....")
        t = self._transcriber(self._ok())
        with patch.object(self.mod, "_INLINE_MAX_BYTES", 4):
            self.assertIsNone(await t.transcribe(path))
        self.assertIsNone(await t.transcribe(path + ".missing"))
        self.assertEqual(t._session.calls, [])


if __name__ == "__main__":
    unittest.main()
