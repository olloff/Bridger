"""
Discord platform — receives messages from Discord and sends to Discord.
"""

import asyncio
import contextlib
import os
import random
import re
import time
from collections import OrderedDict
import discord
from discord.ext import commands
from bridge import database
from bridge.platforms.base import BasePlatform
from bridge.utils.config import (
    platform_media_dir, normalize_mention_filters, is_mention_only,
    normalize_user_ids, parse_upload_limit_mb,
    effective_mention_filters, effective_always_forward_user_ids,
    effective_destination_size_limit_bytes,
    effective_max_split_parts, parse_max_split_parts,
    bridge_digest_config, platform_voice_transcription_config,
    platform_catch_up_config,
)
from bridge.transcription import get_transcriber, transcription_slot
from bridge.utils.media import get_unique_filepath
from bridge.utils.transcode import fit_to_limit
from bridge.utils.logger import get_logger, safe_for_log

DEFAULT_DESTINATION_SIZE_LIMIT_MB = 10  # Discord upload limit when this platform is the bridge destination

# Discord's baseline per-file limit (unboosted server). If an upload is
# rejected with 413 while a larger limit is configured — the server lost a
# boost tier, or the setting was simply optimistic — the file is re-fitted
# to this size and retried once.
OVERSIZE_FALLBACK_LIMIT_BYTES = 10 * 1024 * 1024

# Pre-download cap for incoming attachments (when this platform is the source).
# Source-side attachment downloads are skipped for files larger than this
# multiple of the platform's destination_size_limit_bytes. Generous enough
# for the transcoder to shrink reasonable files; refuses obvious DoS.
INCOMING_DOWNLOAD_FACTOR = 4

logger = get_logger("discord")

MESSAGE_CHUNK_LIMIT = 1800

# Message ids remembered so a message that reaches us twice — once live and
# once through catch-up — is handled only once.
RECENT_IDS_KEPT = 5000

_DISCORD_EPOCH_MS = 1420070400000


def _snowflake_at(epoch_seconds: float) -> int:
    """Smallest Discord id a message created at *epoch_seconds* could have."""
    return max(0, int(epoch_seconds * 1000) - _DISCORD_EPOCH_MS) << 22


def _escape_sender(s: str) -> str:
    """Escape Discord markdown metacharacters in an attribution label."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|>~])", r"\\\1", str(s))


@contextlib.asynccontextmanager
async def _typing(channel):
    """Show "Bot is typing…" in *channel* for the duration of the block.

    Purely cosmetic feedback while a long transcode runs, so any failure
    (missing permission, stubbed channel) is swallowed."""
    cm = None
    if channel is not None:
        try:
            cm = channel.typing()
            await cm.__aenter__()
        except Exception:
            cm = None
    try:
        yield
    finally:
        if cm is not None:
            try: await cm.__aexit__(None, None, None)
            except Exception: pass


def _minimum_intents():
    """Return the non-privileged defaults plus required message content."""
    intents = discord.Intents.default()
    intents.message_content = True
    intents.reactions = True
    return intents

class DiscordPlatform(BasePlatform):
    """discord.py-based Discord bridge platform."""

    def __init__(self, platform_config: dict, bridges: list[dict], router=None):
        super().__init__("discord", platform_config, bridges, router)
        self._token = platform_config["token"]
        app_id = platform_config["app_id"]
        self._mention_filters = normalize_mention_filters(platform_config.get("mention_filter"))
        logger.info("Discord mention_filters loaded: %r", self._mention_filters)
        self._always_forward_user_ids = normalize_user_ids(platform_config.get("always_forward_user_ids"))
        logger.info("Discord always_forward_user_ids loaded: %r", sorted(self._always_forward_user_ids))
        self._destination_size_limit_bytes = parse_upload_limit_mb(platform_config.get("destination_size_limit_mb"), DEFAULT_DESTINATION_SIZE_LIMIT_MB)
        logger.info("Discord destination size limit: %d bytes (%.1f MB)",
                    self._destination_size_limit_bytes, self._destination_size_limit_bytes / (1024 * 1024))
        self._max_split_parts = parse_max_split_parts(platform_config.get("max_split_parts"))
        logger.info("Discord max split parts for oversized media: %d", self._max_split_parts)
        self._allowed_mentions = discord.AllowedMentions.none()
        self._bot = commands.Bot(
            command_prefix=".",
            intents=_minimum_intents(),
            application_id=app_id,
            allowed_mentions=self._allowed_mentions,
        )
        self._ready_event = asyncio.Event()
        # Catch-up state: newest message id seen per source channel, the ids
        # handled recently, and the running catch-up pass (if any).
        self._last_seen: dict[int, int] = {}
        self._recent_ids: "OrderedDict[int, None]" = OrderedDict()
        self._catch_up_task: asyncio.Task | None = None
        self._register_handlers()

    def format_digest_body(self, entries: list[tuple[float, str, str]]) -> str:
        """Render the digest body as Discord-flavored Markdown.

        Consecutive messages from the same sender share one header.
        Discord doesn't auto-link ``[text](url)`` in regular message
        content, so injection from there is benign — but we still escape
        the most disruptive Markdown chars in user-supplied sender names
        to stop visual confusion (someone setting their nick to ``**evil``)."""
        import time
        # group: list of [sender, first_ts, [content_lines]]
        groups: list[list] = []
        for ts, sender, content in entries:
            if not content or not content.strip(): continue
            lines = content.splitlines() or [content]
            if groups and groups[-1][0] == sender:
                groups[-1][2].extend(lines)
            else:
                groups.append([sender, ts, list(lines)])
        blocks: list[str] = []
        for sender, ts, lines in groups:
            ts_str = time.strftime("%H:%M", time.localtime(ts))
            safe_sender = sender.replace("*", "\\*").replace("_", "\\_").replace("`", "\\`")
            header = f"**{safe_sender}** · {ts_str}"
            quoted = "\n".join(f"> {line}" for line in lines)
            blocks.append(f"{header}\n{quoted}")
        return "\n\n".join(blocks)

    def apply_config(self, platform_config: dict) -> None:
        super().apply_config(platform_config)
        new_filters = normalize_mention_filters(platform_config.get("mention_filter"))
        if new_filters != self._mention_filters:
            logger.info("Discord mention_filters updated: %r → %r", self._mention_filters, new_filters)
            self._mention_filters = new_filters
        new_users = normalize_user_ids(platform_config.get("always_forward_user_ids"))
        if new_users != self._always_forward_user_ids:
            logger.info(
                "Discord always_forward_user_ids updated: %r → %r",
                sorted(self._always_forward_user_ids), sorted(new_users),
            )
            self._always_forward_user_ids = new_users
        new_limit = parse_upload_limit_mb(platform_config.get("destination_size_limit_mb"), DEFAULT_DESTINATION_SIZE_LIMIT_MB)
        if new_limit != self._destination_size_limit_bytes:
            logger.info("Discord destination size limit updated: %d → %d bytes", self._destination_size_limit_bytes, new_limit)
            self._destination_size_limit_bytes = new_limit
        new_parts = parse_max_split_parts(platform_config.get("max_split_parts"))
        if new_parts != self._max_split_parts:
            logger.info("Discord max split parts updated: %d → %d", self._max_split_parts, new_parts)
            self._max_split_parts = new_parts

    def _register_handlers(self) -> None:
        """Wire up discord.py event handlers."""

        @self._bot.event
        async def on_ready():
            logger.info("Discord bot is ready")
            self._ready_event.set()
            # READY means a brand-new gateway session (first connect, or the
            # old one could not be resumed), and Discord does not replay what
            # was sent in between — unlike a RESUME. Go and fetch it.
            self._start_catch_up()

        async def _on_message_safe(message: discord.Message) -> None:
            if message.author == self._bot.user: return

            bridge_name = self._resolve_bridge_for_message(message)
            bridge = self.find_bridge_by_name(bridge_name) if bridge_name else None
            bridge = bridge or {}

            # Voice transcription runs BEFORE the mention/whitelist gate so
            # reply_with_transcript also fires for voice messages that the
            # filter would otherwise drop.
            vt_cfg = platform_voice_transcription_config(self.platform_config)
            transcribe_before_filter = bool(vt_cfg and vt_cfg.get("transcribe_filtered_messages"))
            transcript = await self._maybe_transcribe(message) if transcribe_before_filter else None

            # Digest mode: bypass per-user / mention filters so the buffered
            # thread captures every message in the chat.
            if bridge_name and bridge_digest_config(bridge):
                if not transcribe_before_filter:
                    transcript = await self._maybe_transcribe(message)
                await self._handle_incoming_message(message, transcript=transcript)
                return

            # always_forward_user_ids is a BYPASS list — users on it skip
            # the mention_filter check. An empty list does NOT disable the
            # filter; mention_filter still applies to all senders.
            eff_always_forward = effective_always_forward_user_ids(bridge, self._always_forward_user_ids)
            if message.author.id in eff_always_forward:
                logger.info("Always-forward user %s — bypassing mention filter", message.author.id)
                if not transcribe_before_filter:
                    transcript = await self._maybe_transcribe(message)
                await self._handle_incoming_message(message, transcript=transcript)
                return

            # Apply mention_filter if configured.
            eff_filters = effective_mention_filters(bridge, self._mention_filters)
            if eff_filters and not isinstance(message.channel, discord.DMChannel):
                text = (message.content or "").lower()
                parent = await self._resolve_parent(message)
                parent_text = (parent.content or "").lower() if parent else ""
                text_has_mention = any(f in text for f in eff_filters)
                parent_has_mention = any(f in parent_text for f in eff_filters)
                if not text_has_mention and not parent_has_mention:
                    logger.info("Filtered out (no mention in text or reply): %r", text[:120])
                    return
                logger.info("Mention filter matched (text or reply context): %r", text[:120])
                if text_has_mention and parent:
                    await self._maybe_forward_parent(parent)
                if text_has_mention and not message.attachments and is_mention_only(text, eff_filters):
                    logger.info("Skipping mention-only message %s (no content beyond mention)", message.id)
                    return
            if not transcribe_before_filter:
                transcript = await self._maybe_transcribe(message)
            await self._handle_incoming_message(message, transcript=transcript)

        # Catch-up feeds missed messages through the very same path.
        self._dispatch_message = _on_message_safe

        @self._bot.event
        async def on_message(message: discord.Message):
            try:
                if not self._first_sight(message.id): return
                await self._advance_cursor(message)
                await _on_message_safe(message)
            except Exception as exc:
                # Last-resort guard: any unhandled exception during message
                # handling is logged but doesn't propagate. discord.py would
                # log it itself, but we want a single, consistent log line
                # under our logger so monitoring tools see one stream.
                logger.error(
                    "Discord on_message crashed for %s: %s",
                    safe_for_log(getattr(message.author, "display_name", "?")),
                    exc, exc_info=True,
                )

        @self._bot.event
        async def on_raw_reaction_add(payload: discord.RawReactionActionEvent):
            try:
                await self._handle_reaction(payload)
            except Exception as exc:
                logger.error("Discord on_reaction crashed: %s", exc, exc_info=True)

    # Catch-up after an outage
    def _first_sight(self, message_id: int) -> bool:
        """Remember *message_id*; False if it has already been handled."""
        if message_id in self._recent_ids: return False
        self._recent_ids[message_id] = None
        while len(self._recent_ids) > RECENT_IDS_KEPT:
            self._recent_ids.popitem(last=False)
        return True

    async def _advance_cursor(self, message: discord.Message) -> None:
        """Note *message* as the newest one seen in its source channel."""
        if self.router is None or self._resolve_bridge_for_message(message) is None: return
        channel_id = message.channel.id
        if message.id <= self._last_seen.get(channel_id, 0): return
        self._last_seen[channel_id] = message.id
        await database.advance_source_cursor(self.router.db_path, self.name, channel_id, message.id)

    def _start_catch_up(self) -> None:
        if self._catch_up_task is not None and not self._catch_up_task.done(): return
        self._catch_up_task = asyncio.create_task(self._run_catch_up(), name="discord-catch-up")

    async def _run_catch_up(self) -> None:
        try:
            total = await self._catch_up()
            if total: logger.info("Discord catch-up finished: %d missed message(s) handled", total)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error("Discord catch-up crashed: %s", exc, exc_info=True)

    async def _catch_up(self) -> int:
        """Handle messages the source channels received while the bot was
        not listening. Returns how many were handled."""
        cfg = platform_catch_up_config(self.platform_config)
        if cfg is None or self.router is None: return 0
        stored = await database.get_source_cursors(self.router.db_path, self.name)
        oldest_allowed = _snowflake_at(time.time() - cfg["max_age_seconds"])
        total = 0
        for chat_id in self.my_chat_ids():
            try:
                total += await self._catch_up_channel(chat_id, stored, oldest_allowed, cfg["max_messages"])
            except Exception as exc:
                logger.warning("Discord catch-up failed for chat %s: %s", chat_id, exc)
        return total

    async def _catch_up_channel(self, chat_id, stored: dict[str, int], oldest_allowed: int, max_messages: int) -> int:
        channel = await self._resolve_source_channel(chat_id)
        if channel is None:
            logger.debug("Discord catch-up: chat %s not reachable — skipped", chat_id)
            return 0
        newest = getattr(channel, "last_message_id", None)
        newest = newest if isinstance(newest, int) else None
        last_seen = max(int(stored.get(str(channel.id), 0)), self._last_seen.get(channel.id, 0))

        if not last_seen:
            # Never listened here before: there is no "missed" to speak of.
            # Start counting from the channel's current newest message.
            if newest:
                self._last_seen[channel.id] = newest
                await database.advance_source_cursor(self.router.db_path, self.name, channel.id, newest)
            return 0
        self._last_seen[channel.id] = last_seen
        if newest is not None and newest <= last_seen: return 0

        # Newest `max_messages` messages after the cursor (and the age cut-off).
        after = discord.Object(id=max(last_seen, oldest_allowed))
        fetched = [m async for m in channel.history(limit=max_messages, after=after, oldest_first=False)]
        missed = sorted((m for m in fetched if m.id not in self._recent_ids), key=lambda m: m.id)
        theirs = sum(1 for m in missed if m.author != self._bot.user)
        if theirs:
            logger.info(
                "Discord catch-up: %d missed message(s) in %s%s",
                theirs, safe_for_log(str(getattr(channel, "name", None) or chat_id)),
                " (limit reached — older ones skipped)" if len(fetched) >= max_messages else "",
            )
        handled = 0
        for message in missed:
            if not self._first_sight(message.id): continue
            await self._advance_cursor(message)
            if message.author == self._bot.user: continue  # our own bridged copies
            try:
                await self._dispatch_message(message)
                handled += 1
            except Exception as exc:
                logger.error("Discord catch-up: message %s failed: %s", message.id, exc, exc_info=True)
        return handled

    async def _resolve_source_channel(self, chat_id):
        """Return the channel behind a configured source id: a channel id,
        or — for DM bridges — a user id (see _resolve_bridge_for_message)."""
        channel = self._bot.get_channel(chat_id)
        if channel is not None: return channel
        try:
            return await self._bot.fetch_channel(chat_id)
        except Exception:
            pass
        try:
            user = self._bot.get_user(chat_id) or await self._bot.fetch_user(chat_id)
            return user.dm_channel or await user.create_dm()
        except Exception:
            return None

    # Incoming events
    async def _resolve_parent(self, message: discord.Message) -> discord.Message | None:
        """Return the message *message* is replying to, or ``None``."""
        ref = message.reference
        if not ref or not isinstance(ref.message_id, int): return None
        if isinstance(ref.resolved, discord.Message): return ref.resolved
        try:
            return await message.channel.fetch_message(ref.message_id)
        except (discord.NotFound, discord.Forbidden, discord.HTTPException):
            return None

    # Discord stores mentions as raw markup tokens. Forwarded as plain text
    # to Telegram, "<@123456789>" is unreadable; resolve to "@displayname"
    # (or fall back to the ID if not cached).
    _USER_MENTION_RE = re.compile(r"<@!?(\d+)>")
    _CHANNEL_MENTION_RE = re.compile(r"<#(\d+)>")
    _ROLE_MENTION_RE = re.compile(r"<@&(\d+)>")
    _EMOJI_RE = re.compile(r"<a?:([^:]+):\d+>")

    def _humanize_mentions(self, text: str) -> str:
        """Replace Discord raw mention markup with readable text."""
        if not text: return text

        def user_repl(m: re.Match) -> str:
            uid = int(m.group(1))
            user = self._bot.get_user(uid)
            if user is not None:
                return "@" + (getattr(user, "display_name", None) or getattr(user, "name", str(uid)))
            return f"@{uid}"

        def channel_repl(m: re.Match) -> str:
            cid = int(m.group(1))
            ch = self._bot.get_channel(cid)
            name = getattr(ch, "name", None) if ch is not None else None
            return f"#{name}" if name else f"#{cid}"

        def role_repl(m: re.Match) -> str:
            # We don't have a global role index; show the raw id so it's at
            # least obvious this is a role mention, not a user.
            return f"@role:{m.group(1)}"

        def emoji_repl(m: re.Match) -> str:
            return f":{m.group(1)}:"

        text = self._USER_MENTION_RE.sub(user_repl, text)
        text = self._CHANNEL_MENTION_RE.sub(channel_repl, text)
        text = self._ROLE_MENTION_RE.sub(role_repl, text)
        text = self._EMOJI_RE.sub(emoji_repl, text)
        return text

    @staticmethod
    def _resolve_sender_name(message: "discord.Message") -> str:
        """Return the display name to attribute *message* to.

        For "Forward Message" forwards we prefer the ORIGINAL author from
        the snapshot when discord.py exposes one (Discord's API omits the
        snapshot's author in some cases — when unavailable, we fall back
        to the forwarder so the bridge always has *some* attribution).
        For regular messages, just the author's display name."""
        snapshots = getattr(message, "message_snapshots", None) or []
        if snapshots:
            snap = snapshots[0]
            snap_author = getattr(snap, "author", None)
            if snap_author is not None:
                # discord.py exposes display_name on User/Member; some snapshot
                # author objects only carry .name (global username). Try both.
                original = (
                    getattr(snap_author, "display_name", None)
                    or getattr(snap_author, "global_name", None)
                    or getattr(snap_author, "name", None)
                )
                if original: return original
        return message.author.display_name

    def _resolve_bridge_for_message(self, message: discord.Message) -> str | None:
        """Return the bridge name that *message* belongs to.

        For guild channel messages this is keyed by ``channel.id``. For DMs
        we fall back to ``author.id`` so users can configure a DM bridge by
        putting their own Discord user ID in ``settings.yaml`` — the DM
        channel ID is not exposed in the Discord UI."""
        bridge_name = self.bridge_name_for_source_chat(message.channel.id)
        if bridge_name is None and isinstance(message.channel, discord.DMChannel):
            bridge_name = self.bridge_name_for_source_chat(message.author.id)
        return bridge_name

    async def _maybe_forward_parent(self, parent: discord.Message) -> None:
        """Forward *parent* (the message that was replied to) so the other
        side has context, unless it's already been bridged in either direction."""
        bridge_name = self._resolve_bridge_for_message(parent)
        if bridge_name is None: return
        if self.router is None: return
        if await database.is_message_bridged(self.router.db_path, bridge_name, self.name, parent.id):
            logger.info("Parent msg %s already bridged, skipping retro-forward", parent.id)
            return
        logger.info("Retro-forwarding parent msg %s for reply context", parent.id)
        await self._handle_incoming_message(parent)

    @staticmethod
    def _voice_attachment(message: discord.Message) -> "discord.Attachment | None":
        """Return the Discord voice-message attachment, or None.

        Discord marks voice messages by populating ``duration_secs`` on the
        attachment (regular audio uploads have it unset). Defensive: also
        accept ``audio/ogg`` content_type when duration_secs isn't present,
        for older clients.

        A "Forward Message" leaves message.attachments empty and stores the
        payload in message.message_snapshots[0].attachments — same place
        the bridge unpacks below. We check both so forwarded voice notes
        still get transcribed."""
        candidates = list(message.attachments or [])
        snapshots = getattr(message, "message_snapshots", None) or []
        if snapshots:
            candidates += list(getattr(snapshots[0], "attachments", []) or [])
        for att in candidates:
            if getattr(att, "duration", None) is not None or getattr(att, "duration_secs", None) is not None:
                return att
            ctype = (getattr(att, "content_type", "") or "").lower()
            if ctype.startswith("audio/ogg") and (att.filename or "").startswith("voice-message"):
                return att
        return None

    async def _maybe_transcribe(self, message: discord.Message) -> str | None:
        """Transcribe a Discord voice message if voice_transcription is on.

        Same shape as the Telegram helper: fires reply_with_transcript
        locally; returns the transcript only when ``bridge_with_transcript``
        is set so the caller can attach it to the bridged copy."""
        att = self._voice_attachment(message)
        if att is None: return None
        vt_cfg = platform_voice_transcription_config(self.platform_config)
        if vt_cfg is None: return None

        dur = getattr(att, "duration", None) or getattr(att, "duration_secs", None) or 0
        max_dur = vt_cfg["max_duration_seconds"]
        if max_dur and dur > max_dur:
            logger.info("Voice from %s exceeds %.0fs max — skipping transcription",
                        safe_for_log(getattr(message.author, "display_name", "?")), max_dur)
            return None

        reported_size = int(getattr(att, "size", 0) or 0)
        max_file_bytes = vt_cfg["max_file_bytes"]
        if reported_size > max_file_bytes:
            logger.info(
                "Voice from %s is %.1f MB > transcription cap %.1f MB — skipping",
                safe_for_log(getattr(message.author, "display_name", "?")),
                reported_size / (1024 * 1024), max_file_bytes / (1024 * 1024),
            )
            return None

        transcriber = get_transcriber(vt_cfg)
        if transcriber is None: return None

        media_dir = platform_media_dir(self.name)
        os.makedirs(media_dir, exist_ok=True)
        tmp_path = get_unique_filepath(media_dir, "voice_t", ".ogg")
        async with transcription_slot():
            try:
                await att.save(fp=tmp_path)
                actual_size = os.path.getsize(tmp_path) if os.path.isfile(tmp_path) else 0
                if actual_size > max_file_bytes:
                    logger.warning(
                        "Downloaded voice is %.1f MB > transcription cap %.1f MB — discarding",
                        actual_size / (1024 * 1024), max_file_bytes / (1024 * 1024),
                    )
                    return None
                transcript = await transcriber.transcribe(tmp_path, language=vt_cfg.get("language"))
            except (OSError, discord.HTTPException, discord.NotFound) as exc:
                logger.warning("Failed to download/transcribe Discord voice: %s", exc)
                return None
            finally:
                try: os.remove(tmp_path)
                except OSError: pass

        if not transcript: return None

        if vt_cfg.get("reply_with_transcript"):
            # Local reply on the same Discord channel. discord.py escapes
            # nothing on send, but message.content is rendered as plain
            # markdown — we leave the user-supplied transcript as-is here
            # (it came from Whisper, not from a third party).
            try:
                await message.reply(
                    f"🎙️ {transcript[:1900]}", mention_author=False,
                    allowed_mentions=self._allowed_mentions,
                )
            except (discord.HTTPException, discord.NotFound) as exc:
                logger.warning("voice transcript local reply failed: %s", exc)

        return transcript if vt_cfg.get("bridge_with_transcript") else None

    async def _handle_incoming_message(
        self,
        message: discord.Message,
        transcript: str | None = None,
    ) -> None:
        bridge_name = self._resolve_bridge_for_message(message)
        if bridge_name is None: return

        sender = self._resolve_sender_name(message)
        logger.info("Message from %s in %s", safe_for_log(sender), bridge_name)
        media_dir = platform_media_dir(self.name)
        # Looked up once and reused below for size limits + filter resolution.
        bridge = self.find_bridge_by_name(bridge_name) or {}

        replied_to_id = None
        if message.reference and isinstance(message.reference.message_id, int):
            replied_to_id = message.reference.message_id

        # Discord's "Forward Message" puts an empty .content on the visible
        # message and the original payload in .message_snapshots. Pull from
        # the snapshot if the top-level fields are empty. Some forward
        # variants place the text in embeds[].description or in stickers /
        # components rather than .content directly, so we also walk those.
        content = message.content
        attachments = list(message.attachments)
        snapshots = getattr(message, "message_snapshots", None) or []
        if snapshots and (not content or not attachments):
            snap = snapshots[0]
            snap_content = getattr(snap, "content", "") or ""
            snap_attachments = list(getattr(snap, "attachments", []) or [])
            snap_embeds = list(getattr(snap, "embeds", []) or [])
            snap_stickers = list(getattr(snap, "sticker_items", []) or [])

            if not content: content = snap_content
            if not attachments: attachments = snap_attachments

            # Fallback 1: text was in an embed (common for "rich" forwards).
            if not content and snap_embeds:
                pieces: list[str] = []
                for e in snap_embeds:
                    for attr in ("title", "description"):
                        v = getattr(e, attr, None)
                        if v: pieces.append(str(v))
                if pieces: content = "\n".join(pieces)

            # Fallback 2: pure-sticker forwards have neither content nor
            # files — at least surface the sticker name so the destination
            # has *something* to read.
            if not content and not attachments and snap_stickers:
                names = [getattr(s, "name", "<sticker>") for s in snap_stickers]
                content = f"[sticker: {', '.join(names)}]"

            logger.info(
                "Discord forward unpacked: content=%r attachments=%d "
                "(snap raw: content=%r attachments=%d embeds=%d stickers=%d)",
                content[:120], len(attachments),
                snap_content[:120], len(snap_attachments),
                len(snap_embeds), len(snap_stickers),
            )

        # Normalize Discord mention markup to readable text. Applies to both
        # the regular and the unwrapped-from-snapshot content paths.
        content = self._humanize_mentions(content)

        # Source-platform timestamp for digest ordering. message.created_at
        # is a datetime; we pass epoch seconds. For forwards, prefer the
        # snapshot's timestamp (the original message's send time) so the
        # digest reflects when the content was actually authored.
        source_ts = None
        if snapshots:
            snap_ts = getattr(snapshots[0], "timestamp", None) or getattr(snapshots[0], "created_at", None)
            if snap_ts is not None: source_ts = snap_ts.timestamp()
        if source_ts is None and message.created_at is not None:
            source_ts = message.created_at.timestamp()

        # Download attachments — refuse anything over the incoming size cap
        # (= effective destination_size_limit × INCOMING_DOWNLOAD_FACTOR)
        # without spending bandwidth or disk on it. The effective limit
        # honors any per-bridge override of destination_size_limit_mb.
        eff_dest_size = effective_destination_size_limit_bytes(bridge, self._destination_size_limit_bytes)
        cap = eff_dest_size * INCOMING_DOWNLOAD_FACTOR
        for attachment in attachments:
            size = getattr(attachment, "size", 0) or 0
            if size > cap:
                logger.warning(
                    "Skipping oversized Discord attachment %s from %s: %.1f MB > %.1f MB cap (no download)",
                    safe_for_log(getattr(attachment, "filename", "<unnamed>")),
                    safe_for_log(sender),
                    size / (1024 * 1024), cap / (1024 * 1024),
                )
                continue
            original_name = attachment.filename
            file_name, file_type = os.path.splitext(original_name)
            if file_type.lower() == ".webp":
                file_type = ".png"
            file_path = get_unique_filepath(media_dir, file_name, file_type)
            # Download can fail for any number of reasons — disk full,
            # transient I/O error, Discord CDN hiccup. Catch and continue
            # so the bot doesn't crash on an event handler exception.
            try:
                await attachment.save(fp=file_path)
            except (OSError, discord.HTTPException, discord.NotFound) as exc:
                logger.error(
                    "Failed to save Discord attachment %s from %s: %s — skipping",
                    safe_for_log(original_name), safe_for_log(sender), exc,
                )
                try: os.remove(file_path)
                except OSError: pass
                continue
            # The pre-download check relied on Discord's reported size. Verify
            # the actual disk size now and discard if a hostile/buggy client
            # understated it to bypass the cap.
            try:
                actual_size = os.path.getsize(file_path)
            except OSError:
                actual_size = 0
            if actual_size > cap:
                logger.warning(
                    "Discord attachment %s claimed %.1f MB but downloaded %.1f MB > cap %.1f MB; discarding",
                    safe_for_log(original_name),
                    size / (1024 * 1024),
                    actual_size / (1024 * 1024),
                    cap / (1024 * 1024),
                )
                try: os.remove(file_path)
                except OSError: pass
                continue
            await self.router.on_file(
                self.name, bridge_name, message.id,
                file_path, file_type, sender,
                replied_to_msg_id=replied_to_id,
                source_ts=source_ts,
            )

        # Text content — skip if it's nothing but a mention tag (use the
        # bridge-effective filter set so per-bridge overrides apply here too)
        eff_filters = effective_mention_filters(bridge, self._mention_filters)
        if content and not is_mention_only(content.lower(), eff_filters):
            await self.router.on_message(
                self.name, bridge_name, message.id,
                content, sender,
                replied_to_msg_id=replied_to_id,
                source_ts=source_ts,
            )
        # Voice transcript companion (sent only when bridge_with_transcript
        # is on and we actually got a transcript). Drops into the digest
        # buffer in digest mode like any other on_message call.
        if transcript:
            await self.router.on_message(
                self.name, bridge_name, message.id,
                f"🎙️ {transcript}", sender,
                replied_to_msg_id=replied_to_id,
                source_ts=source_ts,
            )
        if not content and not attachments and not transcript:
            logger.info("Discord message %s has no content and no attachments — nothing to bridge", message.id)

    async def _handle_reaction(self, payload: discord.RawReactionActionEvent) -> None:
        if payload.member and payload.member.bot: return
        if payload.user_id == self._bot.user.id: return

        channel = self._bot.get_channel(payload.channel_id)
        if channel is None: return

        bridge_name = self.bridge_name_for_source_chat(channel.id)
        if bridge_name is None and isinstance(channel, discord.DMChannel):
            bridge_name = self.bridge_name_for_source_chat(payload.user_id)
        if bridge_name is None: return

        user = self._bot.get_user(payload.user_id)
        sender = user.display_name if user else "Someone"
        emoji = payload.emoji.name

        await self.router.on_reaction(self.name, bridge_name, payload.message_id, emoji, sender)

    # Outbound messaging
    async def send_text(
        self, chat_id, content: str, sender: str, reply_to_native_id=None,
        *, trusted_internal: bool = False,
    ) -> int | None:
        channel = self._bot.get_channel(chat_id)
        if channel is None:
            logger.warning("Discord channel %s not found", chat_id)
            return None

        bridge = self.bridge_name_for_chat(chat_id)

        async def _reply_or_send(text: str) -> discord.Message:
            if reply_to_native_id:
                try:
                    target_msg = channel.get_partial_message(reply_to_native_id)
                    return await target_msg.reply(text, allowed_mentions=self._allowed_mentions)
                except discord.HTTPException: pass
            return await channel.send(text, allowed_mentions=self._allowed_mentions)

        safe_sender = _escape_sender(sender)
        formatted = content if trusted_internal else f"*{safe_sender}:*\n{content}"

        sent_msg = None
        if len(content) > MESSAGE_CHUNK_LIMIT:
            for chunk in (content[i:i + MESSAGE_CHUNK_LIMIT] for i in range(0, len(content), MESSAGE_CHUNK_LIMIT)):
                text = chunk if trusted_internal else f"*{safe_sender}:*\n{chunk}"
                sent_msg = await _reply_or_send(text)
                reply_to_native_id = None
        else:
            sent_msg = await _reply_or_send(formatted)

        return sent_msg.id if sent_msg else None

    # Outbound files ------------------------------------------------------
    def _file_limits_for_chat(self, chat_id) -> tuple[int, int]:
        """Bridge-effective ``(upload limit in bytes, max split parts)`` so
        per-bridge overrides apply (e.g. boosted server vs. unboosted)."""
        bridge_name = self.bridge_name_for_chat(chat_id)
        bridge = (self.find_bridge_by_name(bridge_name) or {}) if bridge_name else {}
        return (
            effective_destination_size_limit_bytes(bridge, self._destination_size_limit_bytes),
            effective_max_split_parts(bridge, self._max_split_parts),
        )

    async def _fit_paths(self, file_path: str, limit: int, max_parts: int, channel=None) -> list[str]:
        """Return the file(s) to upload for *file_path* under *limit*.

        ``[file_path]`` when it already fits; otherwise freshly transcoded
        file(s) — one compressed copy, or several parts when a single copy
        would be unwatchable; ``[]`` when it can't be made to fit."""
        original_size = os.path.getsize(file_path)
        if original_size <= limit: return [file_path]
        async with _typing(channel):
            parts = await fit_to_limit(file_path, limit, max_parts=max_parts)
        if not parts: return []
        logger.info(
            "Transcoded %s (%.2f MB) into %d file(s) totalling %.2f MB to fit the %.1f MB Discord limit",
            os.path.basename(file_path), original_size / (1024 * 1024), len(parts),
            sum(os.path.getsize(p) for p in parts) / (1024 * 1024), limit / (1024 * 1024),
        )
        return parts

    async def prepare_file(self, chat_id, file_path: str, file_ext: str) -> list[str] | None:
        """Compress / split *file_path* to fit this chat's upload limit.

        Called by the router outside the per-destination lock — see
        :meth:`BasePlatform.prepare_file`."""
        limit, max_parts = self._file_limits_for_chat(chat_id)
        return await self._fit_paths(file_path, limit, max_parts, self._bot.get_channel(chat_id))

    async def _send_file_message(self, channel, path: str, upload_name: str,
                                 content: str | None, reply_to_native_id=None) -> "discord.Message | None":
        """Upload one file as one message, replying to *reply_to_native_id*
        when given."""
        def _kwargs() -> dict:
            # A discord.File is single-use — the HTTP layer closes it when
            # the request finishes, success or not — so every attempt gets
            # a fresh one.
            kwargs = {
                "file": discord.File(path, filename=upload_name),
                "allowed_mentions": self._allowed_mentions,
            }
            if content: kwargs["content"] = content
            return kwargs

        if reply_to_native_id:
            try:
                # fail_if_not_exists=False: if the reply target was deleted,
                # Discord posts a plain message instead of rejecting the upload.
                reference = channel.get_partial_message(reply_to_native_id).to_reference(fail_if_not_exists=False)
                return await channel.send(reference=reference, **_kwargs())
            except discord.HTTPException as exc:
                if getattr(exc, "status", None) == 413: raise
                logger.info("Discord reply to %s failed (%s) — sending without reply", reply_to_native_id, exc)
        return await channel.send(**_kwargs())

    async def _upload_paths(self, channel, paths: list[str], file_path: str, sender: str,
                            reply_to_native_id, trusted_internal: bool, sent_ids: list) -> None:
        """Upload *paths* in order, one message each, appending every sent
        message ID to *sent_ids* (so the caller knows how far it got)."""
        display_name = os.path.basename(file_path)
        stem = os.path.splitext(display_name)[0]
        total = len(paths)
        for index, path in enumerate(paths, start=1):
            ext = os.path.splitext(path)[1]
            if path == file_path: upload_name, note = display_name, ""
            elif total == 1: upload_name, note = f"{stem}{ext}", " (compressed)"
            else: upload_name, note = f"{stem}_part{index}of{total}{ext}", f" (part {index}/{total})"
            if trusted_internal: content = note.strip() if total > 1 else None
            else: content = f"*{_escape_sender(sender)}:* [{display_name}]{note}"
            # Only the first part replies; the rest simply follow it.
            sent = await self._send_file_message(
                channel, path, upload_name, content,
                reply_to_native_id if index == 1 else None,
            )
            if sent is not None: sent_ids.append(sent.id)

    async def _send_too_large_notice(self, channel, file_path: str, limit: int, sender: str,
                                     reply_to_native_id, trusted_internal: bool) -> None:
        try: size_mb = os.path.getsize(file_path) / (1024 * 1024)
        except OSError: size_mb = 0.0
        msg = (
            f"[{os.path.basename(file_path)}] is {size_mb:.1f} MB — over the "
            f"{limit / (1024 * 1024):g} MB upload limit, and it couldn't be compressed or split to fit. Sorry :("
        )
        text = msg if trusted_internal else f"*{_escape_sender(sender)}:* {msg}"
        if reply_to_native_id:
            try:
                target_msg = channel.get_partial_message(reply_to_native_id)
                await target_msg.reply(text, allowed_mentions=self._allowed_mentions)
                return
            except discord.HTTPException: pass
        await channel.send(text, allowed_mentions=self._allowed_mentions)

    async def send_file(
        self, chat_id, file_path: str, file_ext: str, sender: str,
        reply_to_native_id=None, *, trusted_internal: bool = False,
        prepared_paths: list[str] | None = None,
    ) -> int | None:
        """Upload *file_path*, shrinking it first if it exceeds the limit.

        Oversized media is re-encoded with lowered settings; if one file
        still can't carry it at a watchable quality it is split and posted
        as consecutive "part i/N" messages. Returns the ID of the first
        message (the one replies should map to).

        *prepared_paths* is the result of an earlier :meth:`prepare_file`
        call (owned and cleaned up by that caller). Without it the fitting
        happens here."""
        channel = self._bot.get_channel(chat_id)
        if channel is None:
            logger.warning("Discord channel %s not found", chat_id)
            return None

        limit, max_parts = self._file_limits_for_chat(chat_id)
        own: list[str] = []  # temp files created by THIS call
        paths = prepared_paths
        try:
            if paths is None:
                paths = await self._fit_paths(file_path, limit, max_parts, channel)
                own = [p for p in paths if p != file_path]
            while True:
                if not paths:
                    await self._send_too_large_notice(channel, file_path, limit, sender, reply_to_native_id, trusted_internal)
                    return None
                sent_ids: list = []
                try:
                    await self._upload_paths(channel, paths, file_path, sender, reply_to_native_id, trusted_internal, sent_ids)
                    return sent_ids[0] if sent_ids else None
                except discord.HTTPException as exc:
                    # 413 = Discord's real limit is lower than the configured
                    # one. Anything else — or a failure part-way through a
                    # multi-part post — is the router's to log.
                    if getattr(exc, "status", None) != 413 or sent_ids: raise
                    if limit <= OVERSIZE_FALLBACK_LIMIT_BYTES:
                        logger.warning(
                            "Discord rejected %s as too large at the %.1f MB limit",
                            os.path.basename(file_path), limit / (1024 * 1024),
                        )
                        paths = []
                        continue
                    logger.warning(
                        "Discord rejected %s as too large (configured limit %.1f MB) — refitting to %.1f MB. "
                        "Lower destination_size_limit_mb to avoid the wasted encode.",
                        os.path.basename(file_path), limit / (1024 * 1024),
                        OVERSIZE_FALLBACK_LIMIT_BYTES / (1024 * 1024),
                    )
                    limit = OVERSIZE_FALLBACK_LIMIT_BYTES
                    for path in own:
                        try: os.remove(path)
                        except OSError: pass
                    own = []
                    paths = await self._fit_paths(file_path, limit, max_parts, channel)
                    own = [p for p in paths if p != file_path]
        finally:
            for path in own:
                try: os.remove(path)
                except OSError: pass

    # Lifecycle — backoff is linear (additive), the gentlest pattern that
    # still progresses. Each failed attempt extends the wait by INCREMENT,
    # capped at MAX. The Retry-After header from Discord is always honored
    # if it asks for longer than our schedule. Jitter prevents synchronized
    # retries.
    INITIAL_WAIT = 120        # seconds — first wait after a failure
    WAIT_INCREMENT = 60       # seconds added per subsequent failure
    MAX_WAIT = 300            # 5 minutes — plateau ceiling
    JITTER_RATIO = 0.2        # ±20% randomization

    async def start(self) -> None:
        logger.info("Discord platform starting…")
        attempt = 0
        while True:
            attempt += 1
            try:
                await self._bot.start(self._token)
                return  # bot.start runs the event loop until close
            except discord.LoginFailure as e:
                logger.error("Discord login failed (token invalid?): %s — giving up", e)
                raise
            except discord.HTTPException as e:
                base = self._linear_wait(attempt)
                retry_after = self._extract_retry_after(e)
                wait = max(base, retry_after or 0)
                wait = self._with_jitter(wait)
                logger.warning(
                    "Discord HTTP error on start (attempt %d, status=%s, code=%s, retry-after=%s) — sleeping %ds: %s",
                    attempt, getattr(e, "status", "?"), getattr(e, "code", "?"),
                    retry_after if retry_after is not None else "n/a",
                    wait, e,
                )
            except Exception as e:
                wait = self._with_jitter(self._linear_wait(attempt))
                logger.error(
                    "Discord unexpected error on start (attempt %d) — sleeping %ds: %s",
                    attempt, wait, e, exc_info=True,
                )
            await self._safe_close_bot()
            await asyncio.sleep(wait)
            self._recreate_bot()

    @classmethod
    def _linear_wait(cls, attempt: int) -> int:
        """Linear (additive) backoff schedule, capped at MAX_WAIT."""
        seconds = cls.INITIAL_WAIT + max(0, attempt - 1) * cls.WAIT_INCREMENT
        return min(seconds, cls.MAX_WAIT)

    @classmethod
    def _with_jitter(cls, seconds: int) -> int:
        """Apply ±JITTER_RATIO randomization so retries don't synchronize."""
        factor = 1.0 + random.uniform(-cls.JITTER_RATIO, cls.JITTER_RATIO)
        return max(1, int(seconds * factor))

    @staticmethod
    def _extract_retry_after(exc: discord.HTTPException) -> int | None:
        """Pull a Retry-After hint from the response, in seconds."""
        response = getattr(exc, "response", None)
        if response is None: return None
        headers = getattr(response, "headers", None) or {}
        ra = headers.get("Retry-After") or headers.get("X-RateLimit-Reset-After")
        if ra:
            try: return int(float(ra))
            except (TypeError, ValueError): return None
        return None

    async def _safe_close_bot(self) -> None:
        try: await self._bot.close()
        except Exception: pass

    def _recreate_bot(self) -> None:
        """Rebuild the client — the previous session is unusable after a
        failed login — and re-attach handlers."""
        self._bot = commands.Bot(
            command_prefix=".",
            intents=_minimum_intents(),
            application_id=self.platform_config["app_id"],
            allowed_mentions=self._allowed_mentions,
        )
        self._ready_event = asyncio.Event()
        self._register_handlers()

    async def stop(self) -> None:
        if self._catch_up_task is not None: self._catch_up_task.cancel()
        await self._bot.close()
