"""
Configuration loader and path constants.
"""

import os
import yaml

# Base directory for all platform message storage
MESSAGES_DIR = "messages"

# Central database for message mapping
BRIDGE_DB = os.path.join(MESSAGES_DIR, "bridge.db")

def platform_dir(name: str) -> str:
    """Return the message-storage directory for a given platform."""
    return os.path.join(MESSAGES_DIR, name)

def platform_media_dir(name: str) -> str:
    """Return the media directory for a given platform (for downloaded files)."""
    return platform_dir(name)

def enrich_media_dir() -> str:
    """Return the directory where link-enrichment downloads are staged."""
    return os.path.join(MESSAGES_DIR, "enrich")

# Settings helpers
def load_settings(path: str = "settings.yaml") -> dict:
    """Load and return the YAML settings file."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)

def _as_chat_id_list(value) -> list:
    """Normalize a YAML value to a list of chat IDs.

    Accepts a scalar (single chat ID) or a list of scalars; returns a list."""
    if value is None: return []
    if isinstance(value, list): return [v for v in value if v is not None]
    return [value]

def normalize_mention_filters(value) -> list[str]:
    """Normalize a YAML ``mention_filter`` value to a lowercased list of strings.

    Accepts None (returns ``[]``), a single string, or a list of strings.
    Empty / whitespace-only entries are dropped."""
    if value is None: return []
    items = value if isinstance(value, list) else [value]
    out: list[str] = []
    for v in items:
        if v is None: continue
        s = str(v).strip().lower()
        if s: out.append(s)
    return out

_MENTION_RESIDUE_RE = None
def parse_upload_limit_mb(value, default_mb: float) -> int:
    """Parse a YAML ``destination_size_limit_mb`` value to a byte count.

    Falls back to *default_mb* on missing / invalid input. Floor of 1 MB.
    The function name is historical — it predates the `destination_size_limit_mb`
    rename — but the parsing is generic so any size-in-MB key reuses it."""
    if value is None: mb = default_mb
    else:
        try: mb = float(value)
        except (TypeError, ValueError): mb = default_mb
    # Keep a configuration typo from effectively disabling every inbound
    # memory/disk guard. Four GiB still covers Telegram user-account limits.
    return min(max(int(mb * 1024 * 1024), 1024 * 1024), 4 * 1024 * 1024 * 1024)

def _normalize_language(value):
    """Normalize a ``voice_transcription.language`` value.

    Returns one of:

    * ``None``          — auto-detect (missing, empty, or ``"auto"``).
    * ``str``           — a single forced language (unchanged legacy behavior).
    * ``list[str]``     — a *priority list*: lowercased ISO codes, in order,
                          with any ``"auto"`` / empty entries dropped. Backends
                          try to transcribe in one of these, in order, and fall
                          back to auto-detect when none is a good fit.

    A scalar is kept verbatim (so ``"auto"`` stays the sentinel the backends
    already understand); only a YAML list activates priority/fallback."""
    if isinstance(value, (list, tuple)):
        langs = []
        for item in value:
            s = str(item).strip().lower()
            if s and s != "auto":
                langs.append(s)
        return langs or None
    if value is None:
        return None
    return str(value).strip() or None


def normalize_user_ids(value) -> set[int]:
    """Normalize a YAML user-id value to a set of ints.

    Accepts None (returns empty set), a single scalar, or a list. Values are
    coerced to int; non-integer entries are skipped."""
    if value is None: return set()
    items = value if isinstance(value, list) else [value]
    out: set[int] = set()
    for v in items:
        if v is None: continue
        try: out.add(int(v))
        except (TypeError, ValueError): continue
    return out

def platform_voice_transcription_config(platform_cfg: dict) -> dict | None:
    """Return the voice_transcription config for a platform, or None if disabled.

    Schema::

        voice_transcription:
          enabled: true
          provider: openai          # or "gemini" / "local"
          openai_api_key: sk-...
          openai_model: whisper-1   # optional, default "whisper-1"
          gemini_api_key: ...       # required if provider=gemini
          gemini_model: gemini-transcribe-1  # optional
          local_model: small        # optional, default "small" (tiny|base|small|medium|large)
          language: auto            # ISO code, "auto", or a priority LIST:
                                    #   language: [uk, en, ru]
                                    # A list means: prefer these in order,
                                    # falling back to auto-detect.
          max_duration_seconds: 600 # skip audio longer than this
          max_file_mb: 25           # skip before download/API work
          transcribe_filtered_messages: false # opt in to pre-filter work
          reply_with_transcript: false   # local reply with transcript in source chat
          bridge_with_transcript: true   # include transcript when bridging the voice

    Returns ``None`` if the key is missing, ``enabled`` is falsy, the
    provider is unknown, or both output toggles are off (nothing to do)."""
    raw = platform_cfg.get("voice_transcription")
    if not raw or not raw.get("enabled"): return None
    provider = (str(raw.get("provider") or "openai")).strip().lower() or "openai"

    try: max_dur = float(raw.get("max_duration_seconds", 600))
    except (TypeError, ValueError): max_dur = 600.0
    if max_dur < 0: max_dur = 0.0

    try: max_file_mb = float(raw.get("max_file_mb", 25))
    except (TypeError, ValueError): max_file_mb = 25.0
    max_file_mb = min(max(max_file_mb, 1.0), 512.0)

    language = _normalize_language(raw.get("language"))

    reply_with = bool(raw.get("reply_with_transcript", False))
    bridge_with = bool(raw.get("bridge_with_transcript", True))
    if not reply_with and not bridge_with: return None

    return {
        "enabled": True,
        "provider": provider,
        "openai_api_key": (str(raw.get("openai_api_key") or "").strip() or None),
        "openai_model": (str(raw.get("openai_model") or "whisper-1").strip() or "whisper-1"),
        "gemini_api_key": (str(raw.get("gemini_api_key") or "").strip() or None),
        "gemini_model": (str(raw.get("gemini_model") or "gemini-transcribe-1").strip() or "gemini-transcribe-1"),
        "local_model": (str(raw.get("local_model") or "small").strip() or "small"),
        "language": language,
        "max_duration_seconds": max_dur,
        "max_file_bytes": int(max_file_mb * 1024 * 1024),
        "transcribe_filtered_messages": bool(raw.get("transcribe_filtered_messages", False)),
        "reply_with_transcript": reply_with,
        "bridge_with_transcript": bridge_with,
    }


CATCH_UP_DEFAULT_MAX_AGE_HOURS = 24.0
CATCH_UP_DEFAULT_MAX_MESSAGES = 100

def platform_catch_up_config(platform_cfg: dict) -> dict | None:
    """Return the catch-up config for a platform, or None if disabled.

    After an outage (host freeze, restart, a gateway session too old to
    resume) the platform re-reads the messages its source chats received in
    the meantime and handles them as if they had just arrived. Schema::

        catch_up:
          enabled: true        # default true; `catch_up: false` also disables
          max_age_hours: 24    # ignore messages older than this
          max_messages: 100    # per chat; the newest ones win

    The limits keep a long outage from flooding the destination chats."""
    raw = (platform_cfg or {}).get("catch_up")
    if raw is None: raw = {}
    if isinstance(raw, bool): raw = {"enabled": raw}
    if not isinstance(raw, dict) or not raw.get("enabled", True): return None

    try: max_age_hours = float(raw.get("max_age_hours", CATCH_UP_DEFAULT_MAX_AGE_HOURS))
    except (TypeError, ValueError): max_age_hours = CATCH_UP_DEFAULT_MAX_AGE_HOURS
    try: max_messages = int(raw.get("max_messages", CATCH_UP_DEFAULT_MAX_MESSAGES))
    except (TypeError, ValueError): max_messages = CATCH_UP_DEFAULT_MAX_MESSAGES
    if max_age_hours <= 0 or max_messages <= 0: return None

    return {
        "max_age_seconds": min(max_age_hours, 7 * 24.0) * 3600.0,
        "max_messages": min(max_messages, 500),
    }


def bridge_digest_config(bridge: dict) -> dict | None:
    """Return the digest config for *bridge*, or None if disabled.

    Schema::

        digest:
          enabled: true
          wait_seconds: 300        # debounce window — flush after this
                                   # much SILENCE since the last message
                                   # (default 300)
          max_wait_seconds: null   # optional safety cap from the first
                                   # message in a cycle. If set (>0), the
                                   # digest will flush even if the channel
                                   # never goes quiet, capped at this many
                                   # seconds since the first message.
                                   # Null/0 = unbounded (pure debounce).
          buffer_media: false      # default false — if true, media files
                                   # are held alongside text and
                                   # dispatched at flush time
          max_entries: 500         # early flush bounds memory
          max_text_bytes: 1048576  # aggregate UTF-8 bytes
          max_files: 25            # buffered files per digest
          max_file_bytes: 268435456 # aggregate buffered-file bytes

    Returns ``None`` if the key is missing or ``enabled`` is falsy."""
    raw = bridge.get("digest")
    if not raw or not raw.get("enabled"): return None
    try: wait = float(raw.get("wait_seconds", 300))
    except (TypeError, ValueError): wait = 300.0
    if wait < 0.1: wait = 0.1
    # Default 180s (3 min). Forces a flush at least every 3 minutes
    # when the chat keeps debouncing — otherwise an always-active channel
    # could push the digest off indefinitely. Explicitly set 0 to disable.
    try:
        max_wait_raw = raw.get("max_wait_seconds")
        max_wait = float(max_wait_raw) if max_wait_raw is not None else 180.0
    except (TypeError, ValueError):
        max_wait = 180.0
    if max_wait < 0: max_wait = 0.0

    def _bounded_int(key: str, default: int, minimum: int, maximum: int) -> int:
        try: value = int(raw.get(key, default))
        except (TypeError, ValueError): value = default
        return min(max(value, minimum), maximum)

    return {
        "wait_seconds": wait,
        "max_wait_seconds": max_wait,
        "buffer_media": bool(raw.get("buffer_media", False)),
        "max_entries": _bounded_int("max_entries", 500, 1, 10000),
        "max_text_bytes": _bounded_int("max_text_bytes", 1024 * 1024, 1024, 16 * 1024 * 1024),
        "max_files": _bounded_int("max_files", 25, 1, 1000),
        "max_file_bytes": _bounded_int("max_file_bytes", 256 * 1024 * 1024, 1024 * 1024, 4 * 1024 * 1024 * 1024),
    }

def effective_mention_filters(bridge: dict, platform_default: list[str]) -> list[str]:
    """Resolve mention filters for a *bridge*.

    Precedence: bridge-level ``mention_filter`` (if the key is present —
    even an empty list explicitly clears the platform default) → otherwise
    *platform_default*.
    """
    if "mention_filter" in bridge:
        return normalize_mention_filters(bridge["mention_filter"])
    return list(platform_default)


def effective_destination_size_limit_bytes(bridge: dict, platform_default_bytes: int) -> int:
    """Resolve the destination-size limit (in bytes) for a *bridge*.

    Precedence: bridge-level ``destination_size_limit_mb`` (if present)
    → otherwise *platform_default_bytes*. The bridge-level value goes
    through the same parsing/clamping as the platform default."""
    if "destination_size_limit_mb" in bridge:
        return parse_upload_limit_mb(
            bridge["destination_size_limit_mb"],
            default_mb=platform_default_bytes / (1024 * 1024),
        )
    return platform_default_bytes


DEFAULT_MAX_SPLIT_PARTS = 10
MAX_SPLIT_PARTS_CEILING = 30


def parse_max_split_parts(value, default: int = DEFAULT_MAX_SPLIT_PARTS) -> int:
    """Parse a YAML ``max_split_parts`` value.

    The number of files an oversized video/audio may be split into when a
    single re-encoded file would be unwatchably low quality. ``1`` (or
    ``0`` / ``false``) disables splitting — the bridge then only ever
    produces one compressed file. Clamped to 1..30; falls back to
    *default* on missing / invalid input."""
    if value is None: return default
    if value is False: return 1
    try: parts = int(value)
    except (TypeError, ValueError): return default
    return min(max(parts, 1), MAX_SPLIT_PARTS_CEILING)


def effective_max_split_parts(bridge: dict, platform_default: int) -> int:
    """Resolve ``max_split_parts`` for a *bridge* (bridge-level key wins)."""
    if "max_split_parts" in bridge:
        return parse_max_split_parts(bridge["max_split_parts"], default=platform_default)
    return platform_default


def effective_always_forward_user_ids(bridge: dict, platform_default) -> set[int]:
    """Resolve always-forward user IDs for a *bridge*.

    Precedence: bridge-level ``always_forward_user_ids`` (if the key is
    present, even empty list explicitly clears the platform default) →
    otherwise *platform_default*.
    """
    if "always_forward_user_ids" in bridge:
        return normalize_user_ids(bridge["always_forward_user_ids"])
    return set(platform_default)


def bridge_enrich_config(bridge: dict) -> dict | None:
    """Return the link-enrichment config for *bridge*, or None if disabled.

    Schema::

        enrich:
          enabled: true
          providers: [twitter, facebook, instagram, tiktok]  # enrichers to run
          download_media: true            # download + re-upload media
          max_media_mb: 50                # per-file cap before refusing
          max_links: 3                    # max enriched links per message
          quote_original: true            # reply-to the bridged message
          cookies_file: /app/.../cookies.txt  # yt-dlp auth (FB/IG login wall)
          keep_original_link: true        # informational (always true in MVP)
          unroll: false                   # Twitter/X: walk UP the reply chain
          max_thread_tweets: 25           # cap on tweets fetched per thread

    Returns ``None`` if the key is missing or ``enabled`` is falsy."""
    raw = bridge.get("enrich")
    if not raw or not raw.get("enabled"): return None

    providers = raw.get("providers")
    if providers is None:
        providers = ["twitter", "facebook", "instagram", "tiktok"]
    elif isinstance(providers, str):
        providers = [providers]
    providers = [str(p).strip().lower() for p in providers if p]

    try: max_media_mb = float(raw.get("max_media_mb", 50))
    except (TypeError, ValueError): max_media_mb = 50.0
    max_media_mb = min(max(max_media_mb, 1.0), 512.0)

    try: max_links = int(raw.get("max_links", 3))
    except (TypeError, ValueError): max_links = 3
    max_links = min(max(max_links, 1), 20)

    cookies_file = (str(raw.get("cookies_file")).strip() if raw.get("cookies_file") else "") or None

    try: max_thread_tweets = int(raw.get("max_thread_tweets", 25))
    except (TypeError, ValueError): max_thread_tweets = 25
    max_thread_tweets = min(max(max_thread_tweets, 1), 100)

    return {
        "providers": providers,
        "download_media": bool(raw.get("download_media", True)),
        "max_media_mb": max_media_mb,
        "max_links": max_links,
        "quote_original": bool(raw.get("quote_original", True)),
        "cookies_file": cookies_file,
        "keep_original_link": bool(raw.get("keep_original_link", True)),
        "unroll": bool(raw.get("unroll", False)),
        "max_thread_tweets": max_thread_tweets,
    }


def is_mention_only(text: str, filters: list[str]) -> bool:
    """Return True if *text* contains nothing but mention/punctuation residue
    after stripping every filter substring.

    Caller is expected to pass *text* and *filters* already lowercased.
    After removing each filter, we also discard the punctuation typically
    used to wrap mentions (``<`` ``>`` ``&`` ``!`` ``@``) and whitespace
    before checking. So a Discord role mention ``<@&123>`` configured with
    filter ``@&123`` (no brackets) still counts as mention-only.

    Returns False if the filter list is empty or *text* is empty/None."""
    global _MENTION_RESIDUE_RE
    if not filters or not text: return False
    residual = text
    for f in filters: residual = residual.replace(f, "")
    if _MENTION_RESIDUE_RE is None:
        import re
        _MENTION_RESIDUE_RE = re.compile(r"[<>&!@\s]+")
    return not _MENTION_RESIDUE_RE.sub("", residual)

def is_directional_bridge(bridge: dict) -> bool:
    """True if *bridge* uses the directional ``from:``/``to:`` declaration."""
    return "from" in bridge or "to" in bridge

def bridge_sources(bridge: dict) -> dict[str, list]:
    """Return source platforms keyed by name, with values normalized to lists.

    A directional bridge (``from:``/``to:``) reads sources from ``from:``;
    a bidirectional bridge (legacy ``platforms:``) treats every platform as
    both source and target.
    """
    raw = bridge.get("from") if is_directional_bridge(bridge) else bridge.get("platforms")
    return {p: _as_chat_id_list(v) for p, v in (raw or {}).items()}

def bridge_targets(bridge: dict) -> dict[str, list]:
    """Return target platforms keyed by name, with values normalized to lists."""
    raw = bridge.get("to") if is_directional_bridge(bridge) else bridge.get("platforms")
    return {p: _as_chat_id_list(v) for p, v in (raw or {}).items()}

def bridge_all_platforms(bridge: dict) -> dict[str, list]:
    """Return the union of source and target chat IDs per platform."""
    out: dict[str, list] = {}
    for p, ids in bridge_sources(bridge).items():
        out.setdefault(p, []).extend(ids)
    for p, ids in bridge_targets(bridge).items():
        existing = out.setdefault(p, [])
        for cid in ids:
            if cid not in existing: existing.append(cid)
    return out

def get_enabled_platforms(settings: dict) -> list[str]:
    """Return a sorted list of platform keys discovered from bridge definitions."""
    names: set[str] = set()
    for bridge in settings.get("bridges", []):
        names.update(bridge_all_platforms(bridge).keys())
    return sorted(names)

def get_platform_config(settings: dict, platform_name: str) -> dict:
    """Return the config dict for a single platform, or {} if not defined."""
    return settings.get("platforms", {}).get(platform_name, {})

def get_bridges(settings: dict) -> list[dict]:
    """Return the list of bridge definitions from *settings*.
    Each bridge has::
        {"name": "...", "platforms": {"telegram": chat_id, "discord": channel_id, ...}}
    """
    return settings.get("bridges", [])

# Bootstrap
def ensure_directories(settings: dict) -> None:
    """Create required message directories for every enabled platform."""
    os.makedirs(MESSAGES_DIR, exist_ok=True)
    for name in get_enabled_platforms(settings):
        os.makedirs(platform_dir(name), exist_ok=True)
