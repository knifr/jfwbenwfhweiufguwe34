"""Сеть ботов: клоны основного бота, статистика пользователей и рекламные кампании.

Клоны работают в том же процессе, что и основной бот: у каждого свой токен и свой long polling,
а обработчики (Dispatcher) общие. Модуль ничего не знает про bot.py, поэтому его можно тестировать отдельно.
"""
import asyncio
import io
import json
import logging
import re
import time
import uuid
from pathlib import Path

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.enums import ParseMode
from aiogram.exceptions import (TelegramAPIError, TelegramConflictError, TelegramForbiddenError,
                                TelegramRetryAfter, TelegramUnauthorizedError)
from aiogram.types import BotCommand, BufferedInputFile, InlineKeyboardMarkup

log = logging.getLogger("network")

TOKEN_RE = re.compile(r"^\d{6,12}:[A-Za-z0-9_-]{30,}$")
DAY = 24 * 3600


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except Exception:
        log.exception("read %s failed", path)
        return default


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


# =====================  ПОЛЬЗОВАТЕЛИ ПО БОТАМ  =====================

class UserStore:
    """Пользователи одного бота: id -> время последней активности. Читает и старый формат (список id)."""

    def __init__(self, path: Path):
        self.path = path
        raw = _read_json(path, {})
        if isinstance(raw, list):
            self.users: dict[int, float] = {int(x): 0.0 for x in raw if str(x).lstrip("-").isdigit()}
        else:
            self.users = {int(k): float(v) for k, v in raw.items() if str(k).lstrip("-").isdigit()}
        self.dirty = False

    def touch(self, uid: int) -> None:
        new = uid not in self.users
        self.users[uid] = time.time()
        if new:
            self.save()          # новых сохраняем сразу
        else:
            self.dirty = True    # активность — пачкой, раз в минуту

    def remove(self, uid: int) -> None:
        if self.users.pop(uid, None) is not None:
            self.dirty = True

    def save(self) -> None:
        _write_json(self.path, {str(k): v for k, v in self.users.items()})
        self.dirty = False

    def ids(self) -> set[int]:
        return set(self.users)

    def stats(self) -> dict:
        now = time.time()
        return {
            "total": len(self.users),
            "day": sum(1 for t in self.users.values() if now - t <= DAY),
            "week": sum(1 for t in self.users.values() if now - t <= 7 * DAY),
        }


# =====================  РЕКЛАМА  =====================

AD_MODES = {"send": "📣 Рассылка", "banner": "📌 Баннер в /start"}


class AdStore:
    """Рекламные кампании. Содержимое хранится в самом объявлении (не ссылкой на сообщение админа):
    так его можно отправить из любого бота сети."""

    def __init__(self, path: Path):
        self.path = path
        self.ads: dict[str, dict] = _read_json(path, {})

    def save(self) -> None:
        _write_json(self.path, self.ads)

    def create(self, ad: dict) -> dict:
        ad = {"id": uuid.uuid4().hex[:8], "created": time.time(), "active": True,
              "file_ids": {}, "stats": {}, **ad}
        self.ads[ad["id"]] = ad
        self.save()
        return ad

    def get(self, ad_id: str) -> dict | None:
        return self.ads.get(ad_id)

    def delete(self, ad_id: str) -> None:
        if self.ads.pop(ad_id, None) is not None:
            self.save()

    def bump(self, ad_id: str, bot_key: str, field: str, n: int = 1) -> None:
        ad = self.ads.get(ad_id)
        if not ad:
            return
        row = ad["stats"].setdefault(bot_key, {"ok": 0, "fail": 0, "views": 0})
        row[field] = row.get(field, 0) + n

    def totals(self, ad: dict) -> dict:
        t = {"ok": 0, "fail": 0, "views": 0}
        for row in ad["stats"].values():
            for k in t:
                t[k] += row.get(k, 0)
        return t

    def banners_for(self, bot_key: str) -> list[dict]:
        return [a for a in self.ads.values()
                if a["mode"] == "banner" and a["active"] and ("all" in a["targets"] or bot_key in a["targets"])]


def ad_markup(ad: dict) -> InlineKeyboardMarkup | None:
    from aiogram.types import InlineKeyboardButton
    rows = ad.get("buttons")
    if not rows:
        return None
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t, url=u) for t, u in row] for row in rows])


async def send_ad(bot: Bot, main_bot: Bot, store: AdStore, ad: dict, chat_id: int) -> None:
    """Отправляет объявление пользователю из указанного бота.
    file_id привязан к боту, поэтому для чужого бота файл один раз скачивается через основной и загружается заново."""
    kb = ad_markup(ad)
    kind, text = ad["type"], ad.get("html") or None
    if kind == "text":
        await bot.send_message(chat_id, text or "", reply_markup=kb, disable_web_page_preview=True)
        return
    key = str(bot.id)
    fid = ad["file_ids"].get(key)
    if fid is None and bot.id == main_bot.id:
        fid = ad["file"]
    media = fid
    if media is None:
        buf = io.BytesIO()
        await main_bot.download(ad["file"], destination=buf)
        media = BufferedInputFile(buf.getvalue(), filename=ad.get("filename") or kind)
    send = {"photo": bot.send_photo, "video": bot.send_video, "animation": bot.send_animation}[kind]
    sent = await send(chat_id, media, caption=text, reply_markup=kb)
    if fid is None:
        obj = sent.photo[-1] if kind == "photo" else getattr(sent, kind)
        ad["file_ids"][key] = obj.file_id
        store.save()


# =====================  СЕТЬ БОТОВ  =====================

class Network:
    def __init__(self, dp: Dispatcher, main_bot: Bot, data_dir: Path, commands: list[BotCommand]):
        self.dp, self.main_bot, self.data_dir, self.commands = dp, main_bot, data_dir, commands
        self.registry_path = data_dir / "bots.json"
        self.registry: dict[str, dict] = _read_json(self.registry_path, {})
        self.bots: dict[int, Bot] = {main_bot.id: main_bot}
        self.tasks: dict[int, asyncio.Task] = {}
        self.stores: dict[int, UserStore] = {}
        self.ads = AdStore(data_dir / "ads.json")
        self._flusher: asyncio.Task | None = None
        self._bg: set[asyncio.Task] = set()

    # ---- пользователи ----
    def store(self, bot_id: int) -> UserStore:
        st = self.stores.get(bot_id)
        if st is None:
            # основной бот хранит пользователей в старом users.json — данные не теряются
            name = "users.json" if bot_id == self.main_bot.id else f"users_{bot_id}.json"
            st = self.stores[bot_id] = UserStore(self.data_dir / name)
        return st

    def is_main(self, bot_id: int | None) -> bool:
        return bot_id == self.main_bot.id

    def touch(self, bot_id: int, uid: int) -> None:
        self.store(bot_id).touch(uid)

    def all_user_ids(self) -> set[int]:
        out: set[int] = set()
        for bid in self.all_ids():
            out |= self.store(bid).ids()
        return out

    # ---- реестр ботов ----
    def all_ids(self) -> list[int]:
        return [self.main_bot.id] + [int(k) for k in self.registry]

    def clone_info(self, bot_id: int) -> dict | None:
        return self.registry.get(str(bot_id))

    def label(self, bot_id: int) -> str:
        if bot_id == self.main_bot.id:
            return "🏠 основной бот"
        info = self.registry.get(str(bot_id)) or {}
        return "@" + (info.get("username") or str(bot_id))

    def running(self, bot_id: int) -> bool:
        t = self.tasks.get(bot_id)
        return bool(t and not t.done())

    def owned_by(self, user_id: int) -> list[int]:
        return [int(k) for k, v in self.registry.items() if v.get("owner_id") == user_id]

    def _save_registry(self) -> None:
        _write_json(self.registry_path, self.registry)

    def _new_bot(self, token: str) -> Bot:
        return Bot(token, session=AiohttpSession(timeout=300),
                   default=DefaultBotProperties(parse_mode=ParseMode.HTML))

    # ---- запуск ----
    async def start_all(self) -> None:
        for key, info in list(self.registry.items()):
            if info.get("enabled", True):
                try:
                    await self._launch(int(key), info["token"])
                except Exception:
                    log.exception("clone %s failed to start", key)
        self._flusher = asyncio.create_task(self._flush_loop())

    async def _launch(self, bot_id: int, token: str) -> None:
        bot = self.bots.get(bot_id) or self._new_bot(token)
        self.bots[bot_id] = bot
        try:
            await bot.set_my_commands(self.commands)
        except TelegramAPIError:
            log.warning("set_my_commands failed for %s", bot_id)
        self.tasks[bot_id] = asyncio.create_task(self._poll(bot_id, bot))

    async def add(self, token: str, owner_id: int) -> dict:
        """Проверяет токен и запускает клон. Бросает ValueError с понятным текстом."""
        token = token.strip()
        if not TOKEN_RE.match(token):
            raise ValueError("Это не похоже на токен. Он выглядит как 123456789:AAH... — скопируй его у @BotFather.")
        bot_id = int(token.split(":")[0])
        if bot_id == self.main_bot.id or str(bot_id) in self.registry:
            raise ValueError("Этот бот уже подключён.")
        probe = self._new_bot(token)
        try:
            me = await probe.get_me()
        except TelegramUnauthorizedError:
            await probe.session.close()
            raise ValueError("Telegram не принял этот токен. Проверь, что он скопирован целиком и не отозван.")
        except TelegramAPIError as e:
            await probe.session.close()
            raise ValueError(f"Не получилось проверить токен: {e}")
        info = {"token": token, "username": me.username or "", "name": me.full_name,
                "owner_id": owner_id, "created": time.time(), "enabled": True}
        self.registry[str(bot_id)] = info
        self._save_registry()
        self.bots[bot_id] = probe
        await self._launch(bot_id, token)
        return {"id": bot_id, **info}

    async def stop(self, bot_id: int, disable: bool = True) -> None:
        t = self.tasks.pop(bot_id, None)
        if t:
            t.cancel()
            await asyncio.gather(t, return_exceptions=True)
        if disable and str(bot_id) in self.registry:
            self.registry[str(bot_id)]["enabled"] = False
            self._save_registry()

    async def resume(self, bot_id: int) -> None:
        info = self.registry.get(str(bot_id))
        if not info:
            return
        info["enabled"] = True
        self._save_registry()
        if not self.running(bot_id):
            await self._launch(bot_id, info["token"])

    async def remove(self, bot_id: int) -> None:
        await self.stop(bot_id, disable=False)
        bot = self.bots.pop(bot_id, None)
        if bot and bot.id != self.main_bot.id:
            try:
                await bot.session.close()
            except Exception:
                pass
        self.registry.pop(str(bot_id), None)
        self._save_registry()

    async def shutdown(self) -> None:
        if self._flusher:
            self._flusher.cancel()
        for bid in list(self.tasks):
            await self.stop(bid, disable=False)
        for bid, bot in list(self.bots.items()):
            if bid != self.main_bot.id:
                try:
                    await bot.session.close()
                except Exception:
                    pass
        self.flush()

    def flush(self) -> None:
        for st in self.stores.values():
            if st.dirty:
                st.save()

    async def _flush_loop(self) -> None:
        while True:
            await asyncio.sleep(60)
            try:
                self.flush()
            except Exception:
                log.exception("flush failed")

    # ---- long polling клона ----
    async def _poll(self, bot_id: int, bot: Bot) -> None:
        offset, delay = None, 1.0
        allowed = self.dp.resolve_used_update_types()
        try:
            await bot.delete_webhook(drop_pending_updates=False)
        except TelegramAPIError:
            pass
        while True:
            try:
                updates = await bot.get_updates(offset=offset, timeout=25, allowed_updates=allowed,
                                                request_timeout=60)
                delay = 1.0
                for u in updates:
                    offset = u.update_id + 1
                    self._spawn(self._feed(bot, u))
            except asyncio.CancelledError:
                raise
            except TelegramUnauthorizedError:
                log.warning("token of %s revoked, stopping", bot_id)
                if str(bot_id) in self.registry:
                    self.registry[str(bot_id)]["enabled"] = False
                    self.registry[str(bot_id)]["revoked"] = True
                    self._save_registry()
                return
            except TelegramRetryAfter as e:
                await asyncio.sleep(e.retry_after)
            except TelegramConflictError:
                # тот же токен кто-то ещё опрашивает (например, второй экземпляр)
                await asyncio.sleep(15)
            except Exception:
                log.warning("poll error for %s", bot_id, exc_info=True)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    async def _feed(self, bot: Bot, update) -> None:
        try:
            await self.dp.feed_update(bot, update)
        except Exception:
            log.exception("update handling failed")

    # ---- рассылка рекламы ----
    def resolve_targets(self, targets: list[str]) -> list[int]:
        """'all' или список id ботов -> список реально работающих ботов."""
        ids = self.all_ids() if "all" in targets else [int(x) for x in targets if x.isdigit()]
        return [i for i in dict.fromkeys(ids) if i in self.bots and (self.is_main(i) or self.running(i))]

    def plan(self, targets: list[str], muted: set[int]) -> list[tuple[int, list[int]]]:
        """Кому что слать. Человек, сидящий в нескольких выбранных ботах, получает рекламу один раз."""
        seen: set[int] = set()
        out: list[tuple[int, list[int]]] = []
        for bid in self.resolve_targets(targets):
            uids = [u for u in self.store(bid).ids() if u not in muted and u not in seen]
            seen.update(uids)
            out.append((bid, uids))
        return out

    def recipients(self, targets: list[str], muted: set[int]) -> int:
        return sum(len(u) for _, u in self.plan(targets, muted))

    async def run_ad(self, ad_id: str, muted: set[int], progress=None) -> dict:
        """Рассылает объявление пользователям выбранных ботов. Тех, кто отключил рекламу (muted), пропускает.
        Один человек, сидящий в нескольких ботах, получает рекламу один раз — в первом из выбранных."""
        ad = self.ads.get(ad_id)
        if not ad:
            return {}
        plan = self.plan(ad["targets"], muted)
        total = sum(len(u) for _, u in plan)
        done = 0
        key_of = lambda b: str(b)

        async def one_bot(bid: int, uids: list[int]) -> None:
            nonlocal done
            bot = self.bots[bid]
            for uid in uids:
                try:
                    await send_ad(bot, self.main_bot, self.ads, ad, uid)
                    self.ads.bump(ad_id, key_of(bid), "ok")
                except TelegramRetryAfter as e:
                    await asyncio.sleep(e.retry_after + 1)
                    self.ads.bump(ad_id, key_of(bid), "fail")
                except TelegramForbiddenError:
                    self.store(bid).remove(uid)      # заблокировал бота — убираем из базы
                    self.ads.bump(ad_id, key_of(bid), "fail")
                except Exception:
                    self.ads.bump(ad_id, key_of(bid), "fail")
                done += 1
                if progress and done % 25 == 0:
                    await progress(done, total)
                await asyncio.sleep(0.05)

        await asyncio.gather(*(one_bot(b, u) for b, u in plan))
        ad["sent_at"] = time.time()
        self.ads.save()
        self.flush()
        return self.ads.totals(ad)
