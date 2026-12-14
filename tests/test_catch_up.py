"""
Tests for Discord catch-up: handling the messages source channels received
while the bot was not listening (restart, host freeze, expired session).
"""

import sqlite3
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

sys.modules.setdefault("aiosqlite", MagicMock())
for _name in ("discord", "discord.ext", "discord.ext.commands"):
    sys.modules.setdefault(_name, MagicMock())

from bridge import database  # noqa: E402
from bridge.platforms import discord as discord_mod  # noqa: E402
from bridge.utils.config import platform_catch_up_config  # noqa: E402

BOT = SimpleNamespace(id=1, name="bot")
ALICE = SimpleNamespace(id=2, display_name="Alice")

# Message ids are snowflakes that encode their send time (the age limit reads
# it), so the tests number their messages from "five minutes ago".
RECENT = ((int(time.time() * 1000) - 300_000 - 1420070400000) << 22)

def at(*numbers):
    """Recent message ids for the given small numbers."""
    ids = [RECENT + n for n in numbers]
    return ids[0] if len(ids) == 1 else ids


def _msg(msg_id: int, channel, author=ALICE):
    return SimpleNamespace(id=msg_id, channel=channel, author=author)


class _Channel:
    """A channel whose history() behaves like discord.py's with
    ``after=…, oldest_first=False``: the newest `limit` messages, newest
    first, minus those not newer than `after`."""

    def __init__(self, channel_id: int, name: str = "general", message_ids=(), last_message_id="auto", author=ALICE):
        self.id, self.name = channel_id, name
        self.messages = [_msg(i, self, author) for i in message_ids]
        self.last_message_id = (max(message_ids) if message_ids else None) if last_message_id == "auto" else last_message_id
        self.history_calls = []

    def history(self, limit=None, after=None, oldest_first=None):
        self.history_calls.append({"limit": limit, "after": after.id, "oldest_first": oldest_first})
        newest_first = sorted(self.messages, key=lambda m: m.id, reverse=True)[:limit]
        picked = [m for m in newest_first if m.id > after.id]

        async def gen():
            for m in picked: yield m
        return gen()


class TestCatchUpConfig(unittest.TestCase):
    def test_on_by_default_with_limits(self):
        for cfg in ({}, {"catch_up": None}, {"catch_up": True}, {"catch_up": {}}, {"catch_up": {"enabled": True}}):
            self.assertEqual(
                platform_catch_up_config(cfg), {"max_age_seconds": 24 * 3600.0, "max_messages": 100}, cfg,
            )

    def test_can_be_disabled(self):
        for value in (False, {"enabled": False}, {"max_messages": 0}, {"max_age_hours": 0}, "nonsense"):
            self.assertIsNone(platform_catch_up_config({"catch_up": value}), value)

    def test_custom_values_are_clamped(self):
        self.assertEqual(
            platform_catch_up_config({"catch_up": {"max_age_hours": 2, "max_messages": 10}}),
            {"max_age_seconds": 7200.0, "max_messages": 10},
        )
        self.assertEqual(
            platform_catch_up_config({"catch_up": {"max_age_hours": 9999, "max_messages": 10 ** 6}}),
            {"max_age_seconds": 7 * 24 * 3600.0, "max_messages": 500},
        )
        self.assertEqual(
            platform_catch_up_config({"catch_up": {"max_age_hours": "x", "max_messages": "y"}}),
            {"max_age_seconds": 24 * 3600.0, "max_messages": 100},
        )


class TestSourceCursorSql(unittest.TestCase):
    """The statements themselves, against a real SQLite."""

    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute(database._CREATE_SOURCE_CURSOR_SQL)

    def _advance(self, platform, chat_id, msg_id):
        self.db.execute(database._ADVANCE_SOURCE_CURSOR_SQL, (platform, str(chat_id), msg_id, 0))

    def _cursors(self, platform):
        return dict(self.db.execute(database._SELECT_SOURCE_CURSORS_SQL, (platform,)).fetchall())

    def test_cursor_only_moves_forward(self):
        for msg_id in (50, 70, 60, 70):
            self._advance("discord", 10, msg_id)
        self.assertEqual(self._cursors("discord"), {"10": 70})

    def test_cursors_are_kept_per_platform_and_chat(self):
        self._advance("discord", 10, 5)
        self._advance("discord", 11, 6)
        self._advance("telegram", 10, 7)
        self.assertEqual(self._cursors("discord"), {"10": 5, "11": 6})
        self.assertEqual(self._cursors("telegram"), {"10": 7})

    def test_create_is_repeatable(self):
        self._advance("discord", 10, 5)
        self.db.execute(database._CREATE_SOURCE_CURSOR_SQL)
        self.assertEqual(self._cursors("discord"), {"10": 5})


class TestSnowflake(unittest.TestCase):
    def test_matches_discord_epoch(self):
        self.assertEqual(discord_mod._snowflake_at(1420070400.0), 0)
        self.assertEqual(discord_mod._snowflake_at(1420070401.0), 1000 << 22)
        self.assertEqual(discord_mod._snowflake_at(0), 0)  # before the epoch: never negative


class TestDiscordCatchUp(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        object_patch = patch.object(discord_mod.discord, "Object", side_effect=lambda id: SimpleNamespace(id=id))
        dm_patch = patch.object(discord_mod.discord, "DMChannel", type("DMChannel", (), {}))
        object_patch.start(); dm_patch.start()
        self.addCleanup(object_patch.stop); self.addCleanup(dm_patch.stop)

        self.stored: dict[str, int] = {}
        async def advance(db_path, platform, chat_id, msg_id):
            self.stored[str(chat_id)] = max(self.stored.get(str(chat_id), 0), msg_id)
        advance_patch = patch.object(database, "advance_source_cursor", side_effect=advance)
        get_patch = patch.object(database, "get_source_cursors", new=AsyncMock(side_effect=lambda *a: dict(self.stored)))
        advance_patch.start(); get_patch.start()
        self.addCleanup(advance_patch.stop); self.addCleanup(get_patch.stop)

        self.channels: dict[int, _Channel] = {}
        platform = discord_mod.DiscordPlatform.__new__(discord_mod.DiscordPlatform)
        platform.name = "discord"
        platform.platform_config = {}
        platform.router = SimpleNamespace(db_path="unused.db")
        platform._bridge_for_source_chat = {}
        platform._last_seen = {}
        platform._recent_ids = discord_mod.OrderedDict()
        platform._catch_up_task = None
        platform._bot = MagicMock()
        platform._bot.user = BOT
        platform._bot.get_channel.side_effect = lambda cid: self.channels.get(cid)
        platform._bot.fetch_channel = AsyncMock(side_effect=LookupError("unknown channel"))
        platform._bot.get_user.return_value = None
        platform._bot.fetch_user = AsyncMock(side_effect=LookupError("unknown user"))
        self.handled: list[int] = []
        async def dispatch(message): self.handled.append(message.id)
        platform._dispatch_message = dispatch
        self.platform = platform

    def _source(self, channel: _Channel, bridge: str = "b") -> _Channel:
        self.channels[channel.id] = channel
        self.platform._bridge_for_source_chat[channel.id] = bridge
        return channel

    async def test_missed_messages_are_handled_oldest_first(self):
        ch = self._source(_Channel(10, message_ids=at(101, 102, 103, 104, 105)))
        self.stored["10"] = at(102)
        self.assertEqual(await self.platform._catch_up(), 3)
        self.assertEqual(self.handled, at(103, 104, 105))
        self.assertEqual(self.stored["10"], at(105))
        self.assertEqual(ch.history_calls, [{"limit": 100, "after": at(102), "oldest_first": False}])
        # A second pass (another READY) finds nothing new and asks nothing.
        self.assertEqual(await self.platform._catch_up(), 0)
        self.assertEqual(len(ch.history_calls), 1)

    async def test_first_run_only_sets_a_baseline(self):
        ch = self._source(_Channel(10, message_ids=at(101, 102, 103)))
        self.assertEqual(await self.platform._catch_up(), 0)
        self.assertEqual(self.handled, [])
        self.assertEqual(ch.history_calls, [])
        self.assertEqual(self.stored, {"10": at(103)})

    async def test_disabled_does_nothing(self):
        ch = self._source(_Channel(10, message_ids=at(101, 102)))
        self.stored["10"] = at(101)
        self.platform.platform_config = {"catch_up": False}
        self.assertEqual(await self.platform._catch_up(), 0)
        self.assertEqual((self.handled, ch.history_calls), ([], []))

    async def test_message_limit_keeps_the_newest(self):
        self._source(_Channel(10, message_ids=at(*range(101, 121))))
        self.stored["10"] = at(100)
        self.platform.platform_config = {"catch_up": {"max_messages": 5}}
        self.assertEqual(await self.platform._catch_up(), 5)
        self.assertEqual(self.handled, at(116, 117, 118, 119, 120))

    async def test_age_limit_moves_the_start_forward(self):
        now = time.time()
        old, recent = discord_mod._snowflake_at(now - 5 * 3600), discord_mod._snowflake_at(now - 600)
        ch = self._source(_Channel(10, message_ids=[old, recent]))
        self.stored["10"] = discord_mod._snowflake_at(now - 6 * 3600)
        self.platform.platform_config = {"catch_up": {"max_age_hours": 1}}
        self.assertEqual(await self.platform._catch_up(), 1)
        self.assertEqual(self.handled, [recent])
        self.assertGreater(ch.history_calls[0]["after"], old)

    async def test_messages_already_seen_live_are_not_repeated(self):
        self._source(_Channel(10, message_ids=at(101, 102, 103)))
        self.stored["10"] = at(100)
        self.assertTrue(self.platform._first_sight(at(102)))   # arrived over the gateway meanwhile
        self.assertEqual(await self.platform._catch_up(), 2)
        self.assertEqual(self.handled, at(101, 103))
        self.assertFalse(self.platform._first_sight(at(103)))  # …and a late live copy is refused

    async def test_own_messages_move_the_cursor_but_are_not_handled(self):
        ch = self._source(_Channel(10, message_ids=at(101, 102)))
        ch.messages.append(_msg(at(103), ch, author=BOT))
        ch.last_message_id = at(103)
        self.stored["10"] = at(100)
        self.assertEqual(await self.platform._catch_up(), 2)
        self.assertEqual(self.handled, at(101, 102))
        self.assertEqual(self.stored["10"], at(103))

    async def test_one_broken_channel_does_not_stop_the_others(self):
        broken = self._source(_Channel(10, message_ids=[at(101)]))
        broken.history = MagicMock(side_effect=RuntimeError("403 Forbidden"))
        self._source(_Channel(11, name="other", message_ids=at(201, 202)))
        self.stored.update({"10": at(100), "11": at(200)})
        self.assertEqual(await self.platform._catch_up(), 2)
        self.assertEqual(self.handled, at(201, 202))

    async def test_a_failing_message_does_not_stop_the_rest(self):
        self._source(_Channel(10, message_ids=at(101, 102, 103)))
        self.stored["10"] = at(100)
        async def dispatch(message):
            if message.id == at(102): raise RuntimeError("boom")
            self.handled.append(message.id)
        self.platform._dispatch_message = dispatch
        self.assertEqual(await self.platform._catch_up(), 2)
        self.assertEqual(self.handled, at(101, 103))

    async def test_dm_bridge_is_resolved_through_the_user(self):
        # DM bridges are configured by USER id; the DM channel has its own id
        # and no last_message_id.
        dm = _Channel(900, name=None, message_ids=at(101, 102), last_message_id=None)
        user = SimpleNamespace(id=2, dm_channel=None, create_dm=AsyncMock(return_value=dm))
        self.platform._bot.fetch_user = AsyncMock(return_value=user)
        self.platform._bridge_for_source_chat[2] = "dm"
        self.stored["900"] = at(101)
        with patch.object(self.platform, "_resolve_bridge_for_message", return_value="dm"):
            self.assertEqual(await self.platform._catch_up(), 1)
        self.assertEqual(self.handled, [at(102)])
        self.assertEqual(self.stored["900"], at(102))

    async def test_unreachable_chat_is_skipped(self):
        self.platform._bridge_for_source_chat[404] = "gone"
        self.assertEqual(await self.platform._catch_up(), 0)

    async def test_cursor_follows_live_messages_in_source_channels_only(self):
        source = self._source(_Channel(10))
        elsewhere = _Channel(77)
        await self.platform._advance_cursor(_msg(500, source))
        await self.platform._advance_cursor(_msg(400, source))     # older: ignored
        await self.platform._advance_cursor(_msg(600, elsewhere))  # not a source: ignored
        self.assertEqual(self.stored, {"10": 500})

    async def test_recent_ids_are_bounded(self):
        with patch.object(discord_mod, "RECENT_IDS_KEPT", 3):
            for i in range(1, 6): self.platform._first_sight(i)
        self.assertEqual(list(self.platform._recent_ids), [3, 4, 5])


if __name__ == "__main__":
    unittest.main()
