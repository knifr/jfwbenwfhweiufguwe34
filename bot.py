"""Telegram-бот: поиск песен, эффекты, теги и обложка, посты в канал.

Автоопределение:
  • аудиофайл                    -> эффекты (speed up / slowed, reverb, 8D), теги, обложка
  • голосовое / видео / кружок   -> поиск песни и отправка аудиофайла
  • ссылка                       -> поиск песни и отправка аудиофайла
  • текст                        -> сразу присылает найденный трек + другие варианты кнопками
  • /start                       -> меню функций, /post -> пост в канал
"""
import asyncio
import contextvars
import hashlib
import hmac
import html
import json
import logging
import os
import random
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl, quote, quote_plus

import aiohttp
from aiohttp import web
from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram import BaseMiddleware
from aiogram.types import (BotCommand, CallbackQuery, FSInputFile, InlineKeyboardButton,
                           InlineKeyboardMarkup, LabeledPrice, Message, PreCheckoutQuery,
                           TelegramObject, WebAppInfo)
from aiogram.utils.keyboard import InlineKeyboardBuilder
from dotenv import load_dotenv
from shazamio import Shazam
from yt_dlp import YoutubeDL
from yt_dlp.utils import download_range_func, match_filter_func

from network import AD_MODES, Network, send_ad

load_dotenv()

# =====================  НАСТРОЙКИ  =====================

TOKEN = os.getenv("BOT_TOKEN")
if not TOKEN:
    raise SystemExit("Не задан BOT_TOKEN. Скопируй .env.example в .env и впиши токен.")

# Админы бота (id через запятую)
ADMIN_IDS = {int(x) for x in os.getenv("ADMIN_IDS", "").replace(" ", "").split(",") if x.isdigit()}

# Канал, на который нужно быть подписанным
REQUIRED_CHANNEL = (os.getenv("REQUIRED_CHANNEL") or "@speedupaudioe").strip()
REQUIRED_URL = f"https://t.me/{REQUIRED_CHANNEL.lstrip('@')}"

# Подпись под каждым отправленным треком
SPEEDUP_URL = "https://t.me/speedupaudioe"
TIPOKE_URL = "https://t.me/tipokeee"
CAPTION = (f'<a href="{SPEEDUP_URL}">Speed Up Audio</a> | '
           f'<a href="{TIPOKE_URL}">Tipoke Music</a>')

# Донаты
DONATE_ALERTS_URL = "https://www.donationalerts.com/r/tipokeee"
YOOMONEY_URL = "https://tips.yandex.ru/guest/payment/3668371"
CRYPTO_ADDRESS = "UQCc9T6h4ot89XQnfkT-a1F0bhZgIBLVGSdlZf3_uNcnXJ_N"   # TON
TONKEEPER_URL = f"https://app.tonkeeper.com/transfer/{CRYPTO_ADDRESS}"
STAR_AMOUNTS = (15, 25, 50, 100, 250)  # Telegram Stars
NO_BROADCAST_STARS = 50  # навсегда отключить рассылку

# Канал для постов (как раньше — из env)
_ch = os.getenv("CHANNEL_ID", "").strip()
try:
    CHANNEL_ID: int | str = int(_ch) if _ch else ""
except ValueError:
    CHANNEL_ID = _ch

# Данные на диске: каналы, пользователи, отказ от рассылки
DATA_DIR = Path(os.getenv("DATA_DIR") or (Path(__file__).parent / "data"))   # на Render укажи путь постоянного диска
CHANNELS_FILE = DATA_DIR / "channels.json"
USERS_FILE = DATA_DIR / "users.json"
NO_BROADCAST_FILE = DATA_DIR / "no_broadcast.json"

# Сеть ботов: сколько клонов может создать один человек и нужна ли в клонах подписка на канал
MAX_CLONES_PER_USER = int(os.getenv("MAX_CLONES_PER_USER", "3"))
CLONE_REQUIRE_SUB = os.getenv("CLONE_REQUIRE_SUB", "1") != "0"

# Mini App: страницу отдаёт сам бот по адресу /app. На Render адрес берётся автоматически
# из RENDER_EXTERNAL_URL (нужен Web Service), либо задай WEBAPP_URL вручную.
_render_url = os.getenv("RENDER_EXTERNAL_URL", "").rstrip("/")
WEBAPP_URL = os.getenv("WEBAPP_URL") or (f"{_render_url}/app" if _render_url else "")
WEBAPP_FILE = Path(__file__).parent / "webapp" / "index.html"

# Где искать аудио, по порядку. Если источник не работает, бот пробует следующий.
PREFIX = {"youtube": "ytsearch", "soundcloud": "scsearch"}
SOURCES = [s.strip() for s in os.getenv("SEARCH_SOURCES", "youtube,soundcloud").split(",")
           if s.strip() in PREFIX] or ["youtube", "soundcloud"]
ICON = {"youtube": "▶️", "soundcloud": "☁️"}

# Куки для yt-dlp (нужны, если YouTube блокирует серверный IP). Путь к файлу cookies.txt
COOKIES_TMP = None
_cookies_src = os.getenv("COOKIES_FILE")
if _cookies_src and Path(_cookies_src).exists():
    COOKIES_TMP = os.path.join(tempfile.gettempdir(), "cookies.txt")
    shutil.copyfile(_cookies_src, COOKIES_TMP)

# Groq (нейросеть): распознавание слов песни (Whisper) и подсказки по названию (LLM).
# Ключ берётся из переменной окружения GROQ_API_KEY. Без ключа бот работает как раньше.
GROQ_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_BASE = (os.getenv("GROQ_API_BASE") or "https://api.groq.com/openai/v1").rstrip("/")
GROQ_LLM = os.getenv("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
GROQ_STT = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")

# Сколько тяжёлых задач (yt-dlp / ffmpeg) выполняется одновременно
HEAVY = asyncio.Semaphore(max(1, int(os.getenv("MAX_PARALLEL", "2"))))

MAX_TG_DOWNLOAD = 20 * 1024 * 1024   # лимит Bot API на скачивание файлов
MAX_TG_UPLOAD = 50 * 1024 * 1024     # лимит Bot API на отправку файлов
MAX_TRACK_DURATION = 10 * 60         # не качаем ролики длиннее 10 минут
VIDEO_MAX_SECONDS = 5 * 60           # видео из ссылки присылаем обратно, если оно не длиннее
SAMPLE_SECONDS = 25                  # фрагмент для распознавания
MIN_SPEED, MAX_SPEED = 0.25, 3.0
URL_RE = re.compile(r"https?://\S+")
BTN_RE = re.compile(r"^(?P<text>.+?)\s+[-–—]\s+(?P<url>(?:https?://|t\.me/)\S+)$")

logging.basicConfig(level=logging.INFO)
dp = Dispatcher()
shazam = Shazam()

# Сеть ботов (создаётся в main) и «текущий бот» для обработчиков: одни и те же хендлеры обслуживают
# основной бот и все клоны, а чей это апдейт, узнаём из CUR_BOT.
NET: Network | None = None
CUR_BOT: contextvars.ContextVar = contextvars.ContextVar("cur_bot", default=None)


class BotCtxMiddleware(BaseMiddleware):
    async def __call__(self, handler, event, data):
        bot = data.get("bot")
        if bot is not None:
            CUR_BOT.set(bot.id)
        return await handler(event, data)


dp.update.outer_middleware(BotCtxMiddleware())


def on_main_bot() -> bool:
    return NET is None or NET.is_main(CUR_BOT.get())


# =====================  КАНАЛЫ (админ)  =====================

def _norm_channel(ch: str | int) -> str | int:
    if isinstance(ch, int):
        return ch
    s = str(ch).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    if not s.startswith("@"):
        s = "@" + s
    return s


def load_channels() -> list[str | int]:
    """Список каналов для постов. Файл — источник истины; env CHANNEL_ID только при первом запуске."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CHANNELS_FILE.exists():
        try:
            raw = json.loads(CHANNELS_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [_norm_channel(x) for x in raw if str(x).strip()]
        except Exception:
            logging.exception("channels load failed")
    env_ch = os.getenv("CHANNEL_ID", "").strip()
    channels: list[str | int] = [_norm_channel(env_ch)] if env_ch else []
    save_channels(channels)
    return channels


def save_channels(channels: list[str | int]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHANNELS_FILE.write_text(
        json.dumps([str(c) for c in channels], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_id_set(path: Path) -> set[int]:
    if not path.exists():
        return set()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {int(x) for x in raw if str(x).lstrip("-").isdigit()}
    except Exception:
        logging.exception("load %s failed", path)
        return set()


def _save_id_set(path: Path, ids: set[int]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(ids), ensure_ascii=False, indent=2), encoding="utf-8")


def load_users() -> set[int]:
    """Пользователи основного бота."""
    if NET is not None:
        return NET.store(NET.main_bot.id).ids()
    return _load_id_set(USERS_FILE)


def remember_user(user_id: int) -> None:
    """Запоминает пользователя за тем ботом, которому он написал (основной или клон)."""
    if NET is not None:
        NET.touch(CUR_BOT.get() or NET.main_bot.id, user_id)


def load_no_broadcast() -> set[int]:
    return _load_id_set(NO_BROADCAST_FILE)


def add_no_broadcast(user_id: int) -> None:
    s = load_no_broadcast()
    s.add(user_id)
    _save_id_set(NO_BROADCAST_FILE, s)


def is_admin(user_id: int) -> bool:
    return user_id in ADMIN_IDS


# Кэш подписки: user_id -> (ok, expires_at)
_SUB_CACHE: dict[int, tuple[bool, float]] = {}
_SUB_TTL_OK = 300.0      # 5 мин, если подписан
_SUB_TTL_FAIL = 30.0     # 30 сек, если нет — быстрее перепроверить


async def is_subscribed(bot: Bot, user_id: int) -> bool:
    """Админы всегда проходят. Остальные — только подписчики REQUIRED_CHANNEL."""
    if is_admin(user_id):
        return True
    if not on_main_bot() and not CLONE_REQUIRE_SUB:
        return True
    if NET is not None:
        bot = NET.main_bot     # клон не админ канала, поэтому подписку всегда проверяет основной бот
    now = time.time()
    cached = _SUB_CACHE.get(user_id)
    if cached and cached[1] > now:
        return cached[0]
    ok = False
    try:
        m = await bot.get_chat_member(REQUIRED_CHANNEL, user_id)
        ok = m.status in ("member", "administrator", "creator", "restricted")
    except TelegramAPIError:
        logging.warning("sub check failed for %s", user_id, exc_info=True)
        ok = False
    _SUB_CACHE[user_id] = (ok, now + (_SUB_TTL_OK if ok else _SUB_TTL_FAIL))
    if len(_SUB_CACHE) > 5000:
        # выкидываем просроченные
        dead = [k for k, v in _SUB_CACHE.items() if v[1] <= now]
        for k in dead:
            _SUB_CACHE.pop(k, None)
    return ok


def sub_kb() -> InlineKeyboardMarkup:
    b = InlineKeyboardBuilder()
    b.row(InlineKeyboardButton(text="📢 Подписаться на канал", url=REQUIRED_URL))
    b.row(InlineKeyboardButton(text="✅ Я подписался", callback_data="check_sub"))
    return b.as_markup()


async def require_sub(message: Message, bot: Bot) -> bool:
    if await is_subscribed(bot, message.from_user.id):
        return True
    await message.answer(
        "🔒 <b>Чтобы пользоваться ботом, подпишись на канал</b>\n\n"
        f'<a href="{REQUIRED_URL}">Speed Up Audio</a>\n\n'
        "После подписки нажми «Я подписался».",
        reply_markup=sub_kb(), disable_web_page_preview=True,
    )
    return False


class SubMiddleware(BaseMiddleware):
    """Проверка подписки на входящие сообщения (кроме /start и check_sub)."""

    async def __call__(self, handler, event: TelegramObject, data: dict):
        bot: Bot = data["bot"]
        user = getattr(event, "from_user", None)
        if user is None:
            return await handler(event, data)
        if is_admin(user.id):
            remember_user(user.id)
            return await handler(event, data)
        # callback check_sub и /start обрабатываются отдельно
        if isinstance(event, CallbackQuery) and (event.data or "").startswith("check_sub"):
            return await handler(event, data)
        if isinstance(event, Message) and event.text and event.text.startswith("/start"):
            return await handler(event, data)
        # pre_checkout / successful_payment всегда пропускаем
        if isinstance(event, Message) and (event.successful_payment is not None):
            return await handler(event, data)
        if not await is_subscribed(bot, user.id):
            if isinstance(event, CallbackQuery):
                await event.answer("Сначала подпишись на канал", show_alert=True)
                try:
                    await event.message.answer(
                        "🔒 <b>Подпишись на канал, чтобы пользоваться ботом</b>\n\n"
                        f'<a href="{REQUIRED_URL}">Speed Up Audio</a>',
                        reply_markup=sub_kb(), disable_web_page_preview=True,
                    )
                except Exception:
                    pass
            elif isinstance(event, Message):
                await event.answer(
                    "🔒 <b>Чтобы пользоваться ботом, подпишись на канал</b>\n\n"
                    f'<a href="{REQUIRED_URL}">Speed Up Audio</a>\n\n'
                    "После подписки нажми «Я подписался».",
                    reply_markup=sub_kb(), disable_web_page_preview=True,
                )
            return None
        remember_user(user.id)
        return await handler(event, data)


dp.message.middleware(SubMiddleware())
dp.callback_query.middleware(SubMiddleware())



class Fx(StatesGroup):
    custom_speed = State()
    tags = State()
    cover = State()


class Post(StatesGroup):
    content = State()
    buttons = State()
    confirm = State()


class Admin(StatesGroup):
    add_channel = State()
    broadcast = State()


class Circle(StatesGroup):
    video = State()


class Batch(StatesGroup):
    collect = State()
    tags = State()
    cover = State()


class TrackSkipped(Exception):
    """Трек не подошёл (слишком длинный и т.п.), сам источник при этом работает."""


# =====================  ОБЩИЕ УТИЛИТЫ  =====================

def ydl_opts(**extra) -> dict:
    opts = {
        "quiet": True, "no_warnings": True,
        "socket_timeout": 20, "retries": 3, "fragment_retries": 3, "extractor_retries": 2,
        "concurrent_fragment_downloads": 4,
    }
    if COOKIES_TMP:
        opts["cookiefile"] = COOKIES_TMP
    opts.update(extra)
    return opts


async def run_ffmpeg(*args: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-y", *args,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    await proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg не смог обработать файл")


def meta_args(title: str, artist: str, extra: dict | None = None) -> list[str]:
    """extra — дополнительные теги: album, genre, date (год), track (номер)."""
    # пустое значение удаляет тег: контейнерный мусор из m4a/mp4 не должен попасть в mp3
    args = ["-id3v2_version", "3", "-metadata", "major_brand=", "-metadata", "minor_version=",
            "-metadata", "compatible_brands=", "-metadata", f"title={title}"]
    if artist:
        args += ["-metadata", f"artist={artist}"]
    for key, value in (extra or {}).items():
        if value:
            args += ["-metadata", f"{key}={value}"]
    return args


def cover_map_args(cover: Path | None, keep: bool = True) -> list[str]:
    """Обложка: новая (вторым входом), старая из файла или никакой."""
    if cover:
        return ["-map", "1:0", "-c:v", "copy",
                "-metadata:s:v", "title=Album cover", "-metadata:s:v", "comment=Cover (front)"]
    if keep:
        return ["-map", "0:v:0?", "-c:v", "copy"]
    return []


async def retag(src: Path, dst: Path, title: str, artist: str, copy: bool = True,
                cover: Path | None = None, keep_cover: bool = True,
                bitrate: str = "256k", extra: dict | None = None) -> None:
    """Меняет теги и обложку. copy=True — звук без перекодирования (только для mp3)."""
    inputs = ["-i", str(src)] + (["-i", str(cover)] if cover else [])
    codec = ["-c:a", "copy"] if copy else ["-c:a", "libmp3lame", "-b:a", bitrate]
    await run_ffmpeg(*inputs, "-map", "0:a:0", *cover_map_args(cover, keep_cover),
                     *codec, *meta_args(title, artist, extra), str(dst))


def safe_name(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "", name).strip()[:100] or "track"


def clean_title(title: str) -> str:
    return re.sub(r"\s*[\(\[](official|lyrics?|audio|video|music video|hd|4k)[^\)\]]*[\)\]]",
                  "", title, flags=re.I).strip()


def parse_artist_title(text: str, default_artist: str = "") -> tuple[str, str]:
    """'Исполнитель - Название' -> (artist, title)."""
    if " - " in text:
        artist, title = (x.strip() for x in text.split(" - ", 1))
        return artist, title
    return default_artist, text.strip()


def guess_tags(info: dict) -> tuple[str, str]:
    """Название и исполнитель из метаданных источника."""
    title = clean_title(info.get("track") or info.get("title") or "Track")
    artist = info.get("artist") or ""
    if not artist:
        if " - " in title:
            artist, title = parse_artist_title(title)
        else:
            artist = (info.get("uploader") or info.get("channel") or "").removesuffix(" - Topic")
    return title, artist


def explain_error(e: Exception) -> str:
    s = str(e)
    if "Sign in to confirm" in s or "not a bot" in s:
        return "YouTube блокирует сервер (нужны cookies, см. README)"
    if "Private video" in s or "login required" in s.lower():
        return "видео приватное или требует входа"
    if "Video unavailable" in s or "not available" in s:
        return "видео недоступно"
    if "HTTP Error 429" in s or "Too Many Requests" in s:
        return "источник временно ограничил запросы, попробуй через минуту"
    if "HTTP Error 403" in s:
        return "источник не отдал файл (403)"
    if isinstance(e, (asyncio.TimeoutError, TimeoutError)):
        return "превышено время ожидания"
    first = s.strip().splitlines()[0] if s.strip() else type(e).__name__
    return first[:160]


# ---------- обложки ----------

async def fetch_image(url: str, dst: Path) -> bool:
    try:
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.get(url) as r:
                if r.status != 200:
                    return False
                dst.write_bytes(await r.read())
                return True
    except Exception:
        logging.warning("cover download failed", exc_info=True)
        return False


async def make_square_jpg(raw: Path, dst: Path, size: int) -> None:
    vf = f"crop='min(iw,ih)':'min(iw,ih)',scale={size}:{size}"
    await run_ffmpeg("-i", str(raw), "-vf", vf, "-frames:v", "1", "-q:v", "3", str(dst))


async def prepare_cover(raw: Path, tmp: Path) -> tuple[Path | None, Path | None]:
    """Из любой картинки делает квадратную обложку (600 px) и миниатюру для Telegram (320 px)."""
    cover, thumb = tmp / "cover.jpg", tmp / "thumb.jpg"
    try:
        await make_square_jpg(raw, cover, 600)
        await make_square_jpg(raw, thumb, 320)
        return cover, thumb
    except Exception:
        logging.warning("cover prepare failed", exc_info=True)
        return None, None


# ---------- отправка ----------

async def send_mp3(target: Message, mp3: Path, title: str, artist: str,
                   thumb: Path | None = None) -> bool:
    """Отправляет mp3 с подписью-ссылками. Возвращает False, если файл слишком большой."""
    if mp3.stat().st_size > MAX_TG_UPLOAD:
        await target.answer("⚠️ Файл больше 50 МБ, Telegram не даёт его отправить.")
        return False
    name = safe_name(f"{artist} - {title}" if artist else title)
    await target.answer_audio(
        FSInputFile(mp3, filename=f"{name}.mp3"),
        title=title, performer=artist or None, caption=CAPTION,
        thumbnail=FSInputFile(thumb) if thumb else None,
    )
    return True


async def finalize_and_send(target: Message, tmp: str, mp3: Path, title: str, artist: str,
                            cover_url: str | None = None) -> bool:
    """Вшивает теги и обложку в скачанный mp3 и отправляет."""
    tmp_dir = Path(tmp)
    cover = thumb = None
    if cover_url:
        raw = tmp_dir / "cover_raw"
        if await fetch_image(cover_url, raw):
            cover, thumb = await prepare_cover(raw, tmp_dir)
    final = tmp_dir / "final.mp3"
    try:
        await retag(mp3, final, title, artist, cover=cover)
    except Exception:
        logging.warning("retag with cover failed, retry without", exc_info=True)
        thumb = None
        await retag(mp3, final, title, artist, keep_cover=False)
    return await send_mp3(target, final, title, artist, thumb)


# =====================  ЭФФЕКТЫ, ТЕГИ, ОБЛОЖКА  =====================

@dataclass
class Session:
    user_id: int
    file_id: str
    ext: str
    title: str
    artist: str
    speed: float = 1.0
    reverb: bool = False
    eightd: bool = False
    tags_changed: bool = False          # менялись теги или обложка
    cover_file_id: str | None = None
    extra: dict = field(default_factory=dict)   # album / genre / date / track

    @property
    def has_effects(self) -> bool:
        return abs(self.speed - 1) > 1e-9 or self.reverb or self.eightd


SESSIONS: dict[str, Session] = {}
LAST_SESSION: dict[int, str] = {}   # user_id -> последняя сессия (быстрая смена тега)
PRESETS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0]


def new_session(**kwargs) -> str:
    sid = uuid.uuid4().hex[:8]
    SESSIONS[sid] = Session(**kwargs)
    while len(SESSIONS) > 500:           # защита от разрастания памяти
        SESSIONS.pop(next(iter(SESSIONS)))
    return sid


def effects_kb(sid: str, s: Session) -> InlineKeyboardMarkup:
    def spd(v: float) -> InlineKeyboardButton:
        mark = "✅ " if abs(s.speed - v) < 1e-9 else ""
        return InlineKeyboardButton(text=f"{mark}{v:g}x", callback_data=f"fx:{sid}:spd:{v}")

    custom_active = all(abs(s.speed - v) > 1e-9 for v in PRESETS)
    custom_text = f"✅ ✏️ {s.speed:g}x" if custom_active else "✏️ своё"

    b = InlineKeyboardBuilder()
    b.row(*[spd(v) for v in (0.5, 0.6, 0.7, 0.8, 0.9)])
    b.row(*[spd(v) for v in (1.0, 1.1, 1.25, 1.5)])
    b.row(spd(1.75), spd(2.0),
          InlineKeyboardButton(text=custom_text, callback_data=f"fx:{sid}:custom"))
    b.row(
        InlineKeyboardButton(text=f"🌊 Reverb {'✅' if s.reverb else '⬜'}", callback_data=f"fx:{sid}:rev"),
        InlineKeyboardButton(text=f"🎧 8D {'✅' if s.eightd else '⬜'}", callback_data=f"fx:{sid}:8d"),
    )
    b.row(
        InlineKeyboardButton(text="🏷 Теги", callback_data=f"fx:{sid}:tags"),
        InlineKeyboardButton(text=f"🖼 Обложка {'✅' if s.cover_file_id else ''}".strip(),
                             callback_data=f"fx:{sid}:cover"),
    )
    b.row(InlineKeyboardButton(text="▶️ Создать", callback_data=f"fx:{sid}:go"))
    return b.as_markup()


def menu_text(s: Session) -> str:
    if s.speed < 1:
        speed = f"{s.speed:g}x (slowed)"
    elif s.speed > 1:
        speed = f"{s.speed:g}x (speed up)"
    else:
        speed = "1x (без изменений)"
    return (
        "🎛 <b>Выбери эффекты</b>\n\n"
        f"🏷 Теги: <b>{html.escape(s.artist or '—')}</b> — <b>{html.escape(s.title)}</b>\n"
        f"🖼 Обложка: <b>{'новая' if s.cover_file_id else 'как в файле'}</b>\n"
        f"⏱ Скорость: <b>{speed}</b>\n"
        f"🌊 Reverb: <b>{'вкл' if s.reverb else 'выкл'}</b>\n"
        f"🎧 8D: <b>{'вкл' if s.eightd else 'выкл'}</b> (слушай в наушниках)\n\n"
        "Скорость меняет и тон, как в обычных slowed / sped up ремиксах. "
        "Эффекты можно комбинировать. Теги и обложку можно менять и без эффектов. "
        "Потом жми «Создать»."
    )


def build_filter(s: Session) -> str:
    f = ["aresample=44100"]
    if abs(s.speed - 1) > 1e-9:
        f += [f"asetrate={round(44100 * s.speed)}", "aresample=44100"]
    if s.eightd:
        f.append("apulsator=mode=sine:hz=0.125:offset_l=0:offset_r=0.5:amount=0.9")
    if s.reverb:
        f.append("aecho=0.8:0.88:60|120|200|320|480:0.35|0.3|0.25|0.2|0.15")
    f.append("alimiter=limit=0.95")
    return ",".join(f)


async def apply_effects(src: Path, dst: Path, s: Session, cover: Path | None = None,
                        keep_cover: bool = True, bitrate: str = "192k") -> None:
    inputs = ["-i", str(src)] + (["-i", str(cover)] if cover else [])
    await run_ffmpeg(*inputs, "-map", "0:a:0", *cover_map_args(cover, keep_cover),
                     "-ac", "2", "-af", build_filter(s),
                     "-c:a", "libmp3lame", "-b:a", bitrate, *meta_args(s.title, s.artist, s.extra), str(dst))


# =====================  ПОИСК ПЕСНИ  =====================

async def bg(func, *args):
    """Тяжёлая синхронная работа (yt-dlp, поиск) в потоке. Одновременно не больше MAX_PARALLEL."""
    async with HEAVY:
        return await asyncio.to_thread(func, *args)


async def make_sample(src: Path, dst: Path, start: float = 0, seconds: float = SAMPLE_SECONDS) -> None:
    """Фрагмент для Shazam (wav, моно). start — с какой секунды брать."""
    await run_ffmpeg("-ss", str(start), "-i", str(src), "-t", str(seconds),
                     "-vn", "-ac", "1", "-ar", "44100", str(dst))


async def make_speech_sample(src: Path, dst: Path, start: float = 0, seconds: float = 60) -> None:
    """Лёгкий mp3 для Groq Whisper (моно, 16 кГц)."""
    await run_ffmpeg("-ss", str(start), "-i", str(src), "-t", str(seconds),
                     "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", str(dst))


# ---------- ранжирование результатов поиска ----------

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
# версии, которые не нужны, если пользователь их сам не просил
VARIANT_WORDS = {
    "cover", "кавер", "karaoke", "караоке", "instrumental", "минус", "remix", "ремикс",
    "slowed", "sped", "speed", "nightcore", "8d", "reverb", "live", "reaction", "tutorial",
    "lesson", "mashup", "boosted", "loop", "hour", "hours", "час", "часа", "часов", "mix",
}


def _tokens(text: str | None) -> set[str]:
    words = _WORD_RE.findall((text or "").lower().replace("ё", "е"))
    return {w for w in words if len(w) > 1 or w.isdigit()}


def _norm_str(text: str | None) -> str:
    return " ".join(_WORD_RE.findall((text or "").lower().replace("ё", "е")))


def entry_url(e: dict) -> str:
    u = e.get("url") or ""
    return u if u.startswith("http") else f"https://www.youtube.com/watch?v={e['id']}"


def rank_score(e: dict, want: set[str], allowed: set[str]) -> float:
    title = e.get("title") or ""
    channel = e.get("channel") or e.get("uploader") or ""
    t_tok = _tokens(title)
    score = 10.0 * len(want & (t_tok | _tokens(channel))) / max(1, len(want))
    score -= 4.0 * len((t_tok & VARIANT_WORDS) - allowed)
    low = f"{title} {channel}".lower()
    if channel.lower().endswith("- topic") or "official audio" in low:
        score += 2.0
    if "vevo" in channel.lower():
        score += 1.0
    d = e.get("duration")
    if d:
        if d < 60:
            score -= 6
        elif d < 100:
            score -= 1
        elif d > MAX_TRACK_DURATION:
            score -= 20
        elif d > 480:
            score -= 2
    else:
        score -= 0.5
    if e.get("_src") == "youtube":
        score += 0.3
    return score


def match_ratio(e: dict, artist: str, title: str) -> float:
    """Какая доля слов «исполнитель + название» встречается в результате поиска."""
    want = _tokens(f"{artist} {title}")
    have = _tokens(e.get("title")) | _tokens(e.get("channel") or e.get("uploader"))
    return len(want & have) / max(1, len(want))


def rank_entries(entries: list[dict], query: str, artist: str = "", title: str = "",
                 extra: str = "") -> list[dict]:
    want = _tokens(f"{artist} {title}") or _tokens(query)
    allowed = want | _tokens(query) | _tokens(extra)
    return sorted(entries, key=lambda e: rank_score(e, want, allowed), reverse=True)


def _search_one(src: str, query: str, n: int) -> list[dict]:
    try:
        with YoutubeDL(ydl_opts(extract_flat=True)) as ydl:
            info = ydl.extract_info(f"{PREFIX[src]}{n}:{query}", download=False)
        out = []
        for e in (info.get("entries") or []) if info else []:
            if e and (e.get("url") or e.get("id")):
                e["_src"] = src
                out.append(e)
        return out
    except Exception:
        logging.warning("search failed: %s", src, exc_info=True)
        return []


def _search(query: str, per_source: int = 5, artist: str = "", title: str = "",
            extra_queries: tuple = ()) -> list[dict]:
    """Ищет во всех источниках параллельно и сортирует: сначала то, что лучше совпадает с запросом."""
    queries = [query] + [q for q in extra_queries if q and q != query]
    jobs = [(src, q) for q in queries for src in SOURCES]
    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        batches = list(pool.map(lambda j: _search_one(j[0], j[1], per_source), jobs))
    seen: set[str] = set()
    results: list[dict] = []
    for batch in batches:
        for e in batch:
            url = entry_url(e)
            if url not in seen:
                seen.add(url)
                results.append(e)
    return rank_entries(results, query, artist, title, extra=" ".join(queries))


# ---------- загрузка ----------

# Запасные «клиенты» YouTube: если по умолчанию просит войти, пробуем другие
YT_CLIENTS = (["tv", "web_safari"], ["android_vr"], ["mweb"])


def _variants(url: str) -> list[dict]:
    if re.search(r"youtu(\.be|be\.com)", url):
        return [{}] + [{"extractor_args": {"youtube": {"player_client": c}}} for c in YT_CLIENTS]
    return [{}]


def _video_level_error(ex: Exception) -> bool:
    """Проблема именно с этим роликом (а не с источником в целом)."""
    s = str(ex)
    return any(x in s for x in ("Video unavailable", "Private video", "has been removed",
                                "copyright", "not available", "age", "members-only"))


def _clean(out_dir: str, pattern: str) -> None:
    for p in Path(out_dir).glob(pattern):
        p.unlink(missing_ok=True)


def _probe(url: str) -> dict:
    """Метаданные по ссылке без скачивания (длительность, название, трек у TikTok)."""
    with YoutubeDL(ydl_opts(noplaylist=True, skip_download=True)) as ydl:
        return ydl.extract_info(url, download=False) or {}


AUDIO_EXTS = {"mp3", "m4a", "aac", "opus", "ogg", "oga", "wav", "flac", "weba"}


def _has_video(info: dict) -> bool:
    """Есть ли у ссылки видеодорожка (у SoundCloud и аудио-файлов её нет)."""
    for f in info.get("formats") or [info]:
        if f.get("vcodec") == "none" or (f.get("ext") or "").lower() in AUDIO_EXTS:
            continue
        if f.get("vcodec") or f.get("height") or f.get("width") or f.get("ext"):
            return True
    return False


def _download_from_url(url: str, out_dir: str, seconds: int = 90) -> Path:
    """Первые секунды звука по ссылке — для распознавания."""
    base = dict(format="bestaudio/best", outtmpl=os.path.join(out_dir, "dl.%(ext)s"),
                noplaylist=True, max_filesize=100 * 1024 * 1024)
    last: Exception | None = None
    plans = [(v, download_range_func(None, [(0, seconds)])) for v in _variants(url)] + [({}, None)]
    for variant, ranges in plans:
        _clean(out_dir, "dl.*")
        opts = ydl_opts(**base, **variant)
        if ranges:
            opts["download_ranges"] = ranges
        try:
            with YoutubeDL(opts) as ydl:
                ydl.extract_info(url, download=True)
            files = [p for p in Path(out_dir).glob("dl.*") if p.suffix != ".part"]
            if files:
                return files[0]
        except Exception as ex:
            logging.warning("audio download failed: %s", ex)
            last = ex
    raise last or RuntimeError("Не удалось скачать по ссылке")


def _download_video(url: str, out_dir: str) -> Path:
    """Само видео (mp4, до 720p) — чтобы прислать его обратно и вытащить из него звук."""
    fmt = ("bv*[vcodec^=avc1][height<=720]+ba[ext=m4a]/b[ext=mp4][height<=720]/"
           "bv*[height<=720]+ba/b[height<=720]/b")
    base = dict(format=fmt, outtmpl=os.path.join(out_dir, "video.%(ext)s"), noplaylist=True,
                merge_output_format="mp4", max_filesize=MAX_TG_UPLOAD - 1024 * 1024,
                match_filter=match_filter_func(f"duration <=? {VIDEO_MAX_SECONDS}"))
    last: Exception | None = None
    for variant in _variants(url):
        _clean(out_dir, "video.*")
        try:
            with YoutubeDL(ydl_opts(**base, **variant)) as ydl:
                ydl.extract_info(url, download=True)
            files = [p for p in Path(out_dir).glob("video.*") if p.suffix.lower() == ".mp4"]
            if files and files[0].stat().st_size <= MAX_TG_UPLOAD:
                return files[0]
            last = RuntimeError("видео не скачалось или слишком большое")
        except Exception as ex:
            logging.warning("video download failed: %s", ex)
            last = ex
    raise last or RuntimeError("не удалось скачать видео")


def _download_mp3(url: str, out_dir: str) -> tuple[Path, dict]:
    """Скачивает аудио целиком и конвертирует в mp3. Для YouTube пробует запасные клиенты."""
    base = dict(
        format="bestaudio[ext=m4a]/bestaudio/best", outtmpl=os.path.join(out_dir, "track.%(ext)s"),
        noplaylist=True, max_filesize=100 * 1024 * 1024,
        # «<=?»: если у ролика нет поля duration, он НЕ отбрасывается (раньше такие пропускались)
        match_filter=match_filter_func(f"duration <=? {MAX_TRACK_DURATION}"),
        postprocessors=[{"key": "FFmpegExtractAudio", "preferredcodec": "mp3",
                         "preferredquality": "192"}],
    )
    last: Exception | None = None
    for variant in _variants(url):
        _clean(out_dir, "track.*")
        try:
            with YoutubeDL(ydl_opts(**base, **variant)) as ydl:
                info = ydl.extract_info(url, download=True)
            mp3 = Path(out_dir) / "track.mp3"
            if not mp3.exists():
                raise TrackSkipped("трек слишком длинный или недоступен")
            return mp3, info or {}
        except TrackSkipped:
            raise
        except Exception as ex:
            logging.warning("mp3 download failed (%s): %s", variant or "default", ex)
            last = ex
            if _video_level_error(ex):
                break
    raise last or RuntimeError("не удалось скачать")


MAX_TRIES = 6


def _download_best(entries: list[dict], out_dir: str) -> tuple[Path, dict, dict]:
    """Пробует результаты по очереди (уже отсортированы по качеству совпадения).
    Источник отключается только после двух подряд сбоев, а не после одного."""
    fails: dict[str, int] = {}
    last: Exception | None = None
    tries = 0
    for e in entries:
        if tries >= MAX_TRIES:
            break
        src = e.get("_src", "youtube")
        if fails.get(src, 0) >= 2:
            continue
        d = e.get("duration")
        if d and d > MAX_TRACK_DURATION:
            continue
        tries += 1
        try:
            mp3, info = _download_mp3(entry_url(e), out_dir)
            return mp3, info, e
        except TrackSkipped as ex:
            last = ex
        except Exception as ex:
            logging.warning("download failed (%s): %s", src, ex)
            last = ex
            if not _video_level_error(ex):
                fails[src] = fails.get(src, 0) + 1
    raise last or RuntimeError("не нашёл подходящий трек")


RESULTS: dict[str, str] = {}   # короткий ключ кнопки -> ссылка на трек


def remember(e: dict) -> str:
    key = uuid.uuid4().hex[:8]
    RESULTS[key] = entry_url(e)
    while len(RESULTS) > 1000:
        RESULTS.pop(next(iter(RESULTS)))
    return key


async def send_alternatives(message: Message, entries: list[dict], used: dict | None,
                            header: str = "Не тот трек? Другие варианты (нажми, чтобы получить аудио):",
                            limit: int = 5) -> None:
    alts = [e for e in entries if e is not used][:limit]
    if not alts:
        return
    b = InlineKeyboardBuilder()
    for e in alts:
        d = e.get("duration")
        dur = f" ({int(d) // 60}:{int(d) % 60:02d})" if d else ""
        title = (e.get("title") or "без названия")[:46]
        b.row(InlineKeyboardButton(text=f"{ICON.get(e['_src'], '🎵')} {title}{dur}",
                                   callback_data=f"dl:{remember(e)}"))
    await message.answer(header, reply_markup=b.as_markup())


def links_block(artist: str, title: str) -> str:
    q = quote_plus(f"{artist} {title}".strip())
    return (
        f'🔗 <a href="https://open.spotify.com/search/{q}">Spotify</a> · '
        f'<a href="https://music.youtube.com/search?q={q}">YouTube Music</a> · '
        f'<a href="https://music.apple.com/search?term={q}">Apple Music</a>'
    )


def format_track(track: dict) -> str:
    title = track.get("title", "—")
    artist = track.get("subtitle", "—")
    text = f"🎵 <b>{html.escape(title)}</b>\n👤 {html.escape(artist)}\n\n"
    if track.get("url"):
        text += f'🔎 <a href="{track["url"]}">Страница в Shazam</a>\n'
    return text + links_block(artist, title)


# =====================  GROQ (нейросеть)  =====================

_STT_JUNK = re.compile(r"субтитр|amara\.org|thanks for watching|продолжение следует|подписывайтесь|www\.",
                       re.I)


async def _groq_post(path: str, **kwargs) -> dict | None:
    if not GROQ_KEY:
        return None
    try:
        timeout = aiohttp.ClientTimeout(total=kwargs.pop("timeout", 20))
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            async with sess.post(f"{GROQ_BASE}{path}", headers={"Authorization": f"Bearer {GROQ_KEY}"},
                                 **kwargs) as r:
                if r.status != 200:
                    logging.warning("groq %s -> %s %s", path, r.status, (await r.text())[:200])
                    return None
                return await r.json()
    except Exception:
        logging.warning("groq request failed", exc_info=True)
        return None


async def groq_json(system: str, user: str, max_tokens: int = 150) -> dict | None:
    data = await _groq_post("/chat/completions", json={
        "model": GROQ_LLM, "temperature": 0, "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    })
    try:
        return json.loads(data["choices"][0]["message"]["content"])
    except Exception:
        return None


async def groq_transcribe(path: Path) -> str:
    """Whisper на Groq: слова из песни. Пустая строка, если слов нет или ключа нет."""
    if not GROQ_KEY:
        return ""
    form = aiohttp.FormData()
    form.add_field("model", GROQ_STT)
    form.add_field("response_format", "json")
    form.add_field("temperature", "0")
    form.add_field("file", path.read_bytes(), filename="sample.mp3", content_type="audio/mpeg")
    data = await _groq_post("/audio/transcriptions", data=form, timeout=45)
    text = ((data or {}).get("text") or "").strip()
    if len(text) < 25 or _STT_JUNK.search(text):   # тишина / музыка без слов / «галлюцинации» Whisper
        return ""
    return text


def _as_conf(data: dict | None) -> tuple[str, str, float]:
    if not data:
        return "", "", 0.0
    try:
        conf = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        conf = 0.0
    return str(data.get("artist") or "").strip(), str(data.get("title") or "").strip(), conf


async def groq_normalize_query(text: str) -> tuple[str, str] | None:
    """Исправляет опечатки и транслит в запросе: 'ural gaisin poidem so mnoy' -> Урал Гайсин / Пойдем со мною."""
    if not GROQ_KEY or len(text) > 150:
        return None
    data = await groq_json(
        "Ты помогаешь искать песни. Пользователь пишет запрос с опечатками, транслитом или словами "
        "в произвольном порядке. Верни JSON {\"artist\": \"...\", \"title\": \"...\", \"confidence\": 0..1}: "
        "исправь опечатки и восстанови каноническое написание. Если запрос не похож на песню или ты не "
        "уверен, поставь confidence меньше 0.5. Ничего не выдумывай.", text, 80)
    artist, title, conf = _as_conf(data)
    return (artist, title) if title and conf >= 0.6 else None


async def groq_identify(path: Path, info: dict | None, exclude: set[str], start: float = 0) -> dict | None:
    """Shazam не узнал: слушаем слова (Whisper), просим LLM назвать песню и проверяем поиском."""
    if not GROQ_KEY:
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "speech.mp3"
            await make_speech_sample(path, sample, start)
            if not sample.exists() or sample.stat().st_size < 4000:
                return None
            text = await groq_transcribe(sample)
        if not text:
            return None
        info = info or {}
        context = " | ".join(x for x in (info.get("title"), (info.get("description") or "")[:250]) if x)
        data = await groq_json(
            "Ты музыкальный эксперт. По фрагменту слов (их распознала нейросеть, возможны ошибки) "
            "определи песню. Отвечай только JSON {\"artist\": \"...\", \"title\": \"...\", "
            "\"confidence\": 0..1}. Если не уверен или не знаешь такую песню, confidence меньше 0.5. "
            "Не выдумывай песни.",
            f"Слова из аудио:\n{text[:1200]}\n\nОписание видео (может не относиться к музыке): {context or '—'}",
            120)
        artist, title, conf = _as_conf(data)
        if not title or conf < 0.6:
            return None
        track = make_track(title, artist, "lyrics")
        if track_key(track) in exclude:
            return None
        # защита от выдумок: такая песня должна находиться в поиске
        entries = await bg(_search, f"{artist} - {title}", 3, artist, title)
        if not entries or max(match_ratio(e, artist, title) for e in entries[:3]) < 0.6:
            logging.info("groq guess %r - %r not confirmed by search", artist, title)
            return None
        return track
    except Exception:
        logging.warning("groq identify failed", exc_info=True)
        return None


# =====================  РАСПОЗНАВАНИЕ  =====================

def make_track(title: str, artist: str, via: str, images: dict | None = None) -> dict:
    return {"title": title, "subtitle": artist, "images": images or {}, "_via": via}


def track_key(t: dict) -> str:
    return f"{_norm_str(t.get('title'))}|{_norm_str(t.get('subtitle'))}"


_ORIGINAL_SOUND = re.compile(
    r"^(original sound|оригинальн\w* звук|оригінальн\w* звук|som original|sonido original|"
    r"son original|suara asli|orijinal ses|originalton)", re.I)


def hint_from_info(info: dict | None) -> dict | None:
    """Название трека из метаданных ссылки (TikTok отдаёт название звука)."""
    if not info:
        return None
    title = (info.get("track") or "").strip()
    artist = info.get("artist") or ", ".join(info.get("artists") or []) or ""
    if title and not _ORIGINAL_SOUND.match(title):
        return make_track(clean_title(title), artist, "meta")
    if info.get("extractor_key") in ("Soundcloud", "Bandcamp") and info.get("title"):
        t, a = guess_tags(info)
        return make_track(t, a, "meta")
    return None


async def shazam_try(path: Path, start: float) -> dict | None:
    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "sample.wav"
        try:
            await make_sample(path, sample, start)
        except Exception:
            return None
        if not sample.exists() or sample.stat().st_size < 200_000:   # меньше ~2 сек — бессмысленно
            return None
        for _ in range(2):
            try:
                result = await asyncio.wait_for(shazam.recognize(str(sample)), 45)
                track = result.get("track")
                if track:
                    track["_via"] = "shazam"
                return track
            except Exception:
                logging.warning("shazam failed", exc_info=True)
                await asyncio.sleep(1)
    return None


async def recognize_track(path: Path, offsets: tuple = (0, 20, 45),
                          exclude: set[str] | frozenset = frozenset()) -> dict | None:
    """Shazam по нескольким фрагментам. Уже отвергнутые варианты (exclude) пропускает."""
    for off in offsets:
        track = await shazam_try(path, off)
        if track and track_key(track) not in exclude:
            return track
    return None


async def find_track(path: Path, info: dict | None = None, offsets: tuple = (0, 20, 45),
                     exclude: set[str] | frozenset = frozenset(), speech_start: float = 0) -> dict | None:
    """Shazam -> слова песни через Groq -> название из метаданных ссылки."""
    track = await recognize_track(path, offsets, exclude)
    if track:
        return track
    track = await groq_identify(path, info, set(exclude), speech_start)
    if track:
        return track
    track = hint_from_info(info)
    if track and track_key(track) not in exclude:
        return track
    return None


async def send_track_audio(message: Message, track: dict) -> bool:
    """Ищет найденную песню в сети, скачивает mp3 с тегами и обложкой и отправляет."""
    title, artist = track.get("title", "Track"), track.get("subtitle", "")
    images = track.get("images") or {}
    cover_url = images.get("coverarthq") or images.get("coverart")
    notice = await message.answer("⬇️ Скачиваю аудио...")
    ok = False
    try:
        entries = await bg(_search, f"{artist} - {title}".strip(" -"), 5, artist, title,
                           (f"{artist} {title} official audio",))
        if not entries:
            raise RuntimeError("не нашёл аудио в интернете")
        with tempfile.TemporaryDirectory() as tmp:
            mp3, info, _ = await bg(_download_best, entries, tmp)
            ok = await finalize_and_send(message, tmp, mp3, title, artist,
                                         cover_url or info.get("thumbnail"))
    except Exception as e:
        logging.exception("send_track_audio error")
        await message.answer("⚠️ Песню нашёл, но скачать аудио не получилось: "
                             f"{html.escape(explain_error(e))}")
    try:
        await notice.delete()
    except TelegramAPIError:
        pass
    return ok


# =====================  КАРТОЧКА РЕЗУЛЬТАТА (как в примере)  =====================
# Видео из ссылки + подпись «Название — Исполнитель», «Speed Up Audio | Tipoke Music»
# и кнопки: Google / YouTube Music / Spotify, поиск по исполнителю, «Неправильная песня».

CARDS: dict[str, dict] = {}


def new_card(ctx: dict) -> str:
    key = uuid.uuid4().hex[:8]
    CARDS[key] = {**ctx, "tried": set(), "round": 0, "busy": False, "last": None}
    while len(CARDS) > 500:
        CARDS.pop(next(iter(CARDS)))
    return key


def slim_info(info: dict | None) -> dict:
    keep = ("track", "artist", "artists", "title", "uploader", "extractor_key", "duration")
    out = {k: info[k] for k in keep if info and info.get(k) is not None}
    if info and info.get("description"):
        out["description"] = str(info["description"])[:300]
    return out


def card_caption(track: dict | None, ctx: dict, note: str = "") -> str:
    lines = []
    if track:
        title, artist = track.get("title", "Track"), track.get("subtitle", "")
        lines.append(f"<code>{html.escape(f'{title} — {artist}' if artist else title)}</code>")
        if track.get("_via") == "lyrics":
            lines.append("🤖 Определил по словам песни, может быть неточно")
        elif track.get("_via") == "meta":
            lines.append("ℹ️ Название взято из описания ссылки")
    if note:
        lines.append(note)
    tail = CAPTION
    return "\n".join(lines) + ("\n\n" if lines else "") + tail


def card_kb(key: str, track: dict | None) -> InlineKeyboardMarkup:
    b = InlineKeyboardBuilder()
    if track:
        artist, title = track.get("subtitle", ""), track.get("title", "")
        q = quote_plus(f"{artist} {title}".strip())
        sp = quote(f"{artist} {title}".strip(), safe="")
        b.row(
            InlineKeyboardButton(text="Google", url=f"https://www.google.com/search?q={q}"),
            InlineKeyboardButton(text="YouTube Music", url=f"https://music.youtube.com/search?q={q}"),
            InlineKeyboardButton(text="Spotify", url=f"https://open.spotify.com/search/{sp}"),
        )
        if artist:
            b.row(InlineKeyboardButton(text="🔍 Поиск по исполнителю", callback_data=f"cardartist:{key}"))
        b.row(InlineKeyboardButton(text="❌ Неправильная песня ❌", callback_data=f"cardwrong:{key}"))
    else:
        b.row(InlineKeyboardButton(text="🔄 Попробовать ещё раз", callback_data=f"cardwrong:{key}"))
    return b.as_markup()


async def edit_card(msg: Message, is_media: bool, text: str, kb: InlineKeyboardMarkup | None) -> None:
    try:
        if is_media:
            await msg.edit_caption(caption=text, reply_markup=kb)
        else:
            await msg.edit_text(text, reply_markup=kb, disable_web_page_preview=True)
    except TelegramBadRequest as e:
        if "not modified" not in str(e):
            raise


async def show_card_result(message: Message, card_msg: Message, is_media: bool, key: str,
                           track: dict | None) -> None:
    ctx = CARDS[key]
    ctx["last"] = track
    if track:
        ctx["tried"].add(track_key(track))
        await edit_card(card_msg, is_media, card_caption(track, ctx), card_kb(key, track))
        await send_track_audio(message, track)
    else:
        await edit_card(card_msg, is_media,
                        card_caption(None, ctx, "😕 Не смог определить песню.\n"
                                                "Напиши её название текстом, я найду."),
                        card_kb(key, None))


async def prepare_link(url: str, tmp: str) -> dict:
    """Скачивает видео по ссылке (если оно короткое) или звук. Возвращает video/audio/info."""
    info: dict = {}
    try:
        info = await bg(_probe, url)
    except Exception as e:
        logging.warning("probe failed: %s", e)
    duration = info.get("duration")
    if info and _has_video(info) and (duration is None or duration <= VIDEO_MAX_SECONDS):
        try:
            video = await bg(_download_video, url, tmp)
            return {"video": video, "audio": video, "info": info}
        except Exception as e:
            logging.warning("video skipped: %s", e)
    audio = await bg(_download_from_url, url, tmp, 90)
    return {"video": None, "audio": audio, "info": info}


async def handle_link(message: Message, url: str) -> None:
    status = await message.reply("🔎 Ищу...")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            media = await prepare_link(url, tmp)
            info = media["info"]
            ctx = {"kind": "url", "url": url, "info": slim_info(info),
                   "source": info.get("webpage_url") or url}
            # распознаём параллельно с отправкой видео
            rec = asyncio.create_task(find_track(media["audio"], info))
            card_msg, is_media = status, False
            if media["video"]:
                try:
                    dur = info.get("duration")
                    card_msg = await message.answer_video(
                        FSInputFile(media["video"]), caption="🔎 Определяю песню…",
                        supports_streaming=True, duration=int(dur) if dur else None)
                    is_media = True
                    await status.delete()
                except Exception:
                    logging.warning("send video failed", exc_info=True)
                    card_msg, is_media = status, False
            if not is_media:
                await status.edit_text("🔎 Определяю песню…")
            try:
                track = await rec
            except Exception:
                logging.exception("find_track failed")
                track = None
            key = new_card(ctx)
            await show_card_result(message, card_msg, is_media, key, track)
    except Exception as e:
        logging.exception("link error")
        try:
            await status.edit_text(f"⚠️ Не получилось обработать ссылку: {html.escape(explain_error(e))}")
        except TelegramAPIError:
            await message.answer(f"⚠️ Не получилось обработать ссылку: {html.escape(explain_error(e))}")


async def fetch_ctx_audio(bot: Bot, ctx: dict, tmp: str) -> Path:
    if ctx["kind"] == "tg":
        dst = Path(tmp) / "input"
        await bot.download(ctx["file_id"], destination=dst)
        return dst
    return await bg(_download_from_url, ctx["url"], tmp, 180)


@dp.callback_query(F.data.startswith("cardwrong:"))
async def on_card_wrong(cb: CallbackQuery, bot: Bot):
    key = cb.data.split(":", 1)[1]
    ctx = CARDS.get(key)
    if not ctx:
        await cb.answer("Карточка устарела, пришли ссылку заново", show_alert=True)
        return
    if ctx["busy"]:
        await cb.answer("Уже ищу...")
        return
    ctx["busy"] = True
    await cb.answer("Ищу другой вариант...")
    msg, is_media = cb.message, cb.message.text is None
    prev = ctx.get("last")
    try:
        await edit_card(msg, is_media, card_caption(None, ctx, "🔄 Ищу другой вариант…"), None)
        ctx["round"] += 1
        base = 12 + 48 * (ctx["round"] - 1)
        with tempfile.TemporaryDirectory() as tmp:
            audio = await fetch_ctx_audio(bot, ctx, tmp)
            track = await find_track(audio, ctx.get("info"), (base, base + 20, base + 40),
                                     ctx["tried"], speech_start=base)
        if track:
            await show_card_result(msg, msg, is_media, key, track)
        else:
            await edit_card(msg, is_media,
                            card_caption(prev, ctx, "⚠️ Других вариантов не нашёл. "
                                                    "Напиши название текстом, я найду."),
                            card_kb(key, prev))
    except Exception as e:
        logging.exception("wrong-song error")
        await edit_card(msg, is_media,
                        card_caption(prev, ctx, f"⚠️ Не получилось: {html.escape(explain_error(e))}"),
                        card_kb(key, prev))
    finally:
        ctx["busy"] = False


@dp.callback_query(F.data.startswith("cardartist:"))
async def on_card_artist(cb: CallbackQuery):
    ctx = CARDS.get(cb.data.split(":", 1)[1])
    track = ctx.get("last") if ctx else None
    if not track or not track.get("subtitle"):
        await cb.answer("Исполнитель неизвестен", show_alert=True)
        return
    artist = track["subtitle"].split(",")[0].strip()
    await cb.answer("Ищу треки...")
    entries = await bg(_search, artist, 8, artist, "")
    entries = [e for e in entries if match_ratio(e, artist, "") >= 0.5]
    if not entries:
        await cb.message.answer(f"😕 Не нашёл треки исполнителя «{html.escape(artist)}».")
        return
    await send_alternatives(cb.message, entries, None,
                            header=f"🔍 Треки: <b>{html.escape(artist)}</b>\nНажми, чтобы получить аудио:",
                            limit=8)


# =====================  /start И МЕНЮ  =====================

def start_kb(user_id: int | None = None) -> InlineKeyboardMarkup:
    b = InlineKeyboardBuilder()
    b.row(InlineKeyboardButton(text="🔎 Найти песню", callback_data="menu:search"))
    b.row(InlineKeyboardButton(text="🎛 Эффекты · теги · обложка", callback_data="menu:fx"))
    b.row(InlineKeyboardButton(text="📦 Пакет треков (теги, обложка, mp3)", callback_data="menu:batch"))
    b.row(InlineKeyboardButton(text="⭕ Видео в кружок", callback_data="menu:circle"))
    b.row(InlineKeyboardButton(text="🤖 Создать такого же бота", callback_data="menu:clone"))
    if user_id and NET is not None and NET.owned_by(user_id):
        b.row(InlineKeyboardButton(text="🗂 Мои боты", callback_data="menu:mybots"))
    if user_id and admin_here(user_id):
        b.row(InlineKeyboardButton(text="📢 Пост в канал", callback_data="menu:post"))
        b.row(InlineKeyboardButton(text="🛠 Админ-панель", callback_data="menu:admin"))
    last = [InlineKeyboardButton(text="⭐ Донат", callback_data="menu:donate")]
    if WEBAPP_URL and on_main_bot():    # Mini App проверяет подпись токеном основного бота
        last.append(InlineKeyboardButton(text="📱 Mini App", web_app=WebAppInfo(url=WEBAPP_URL)))
    b.row(*last)
    return b.as_markup()


@dp.message(CommandStart())
async def start(message: Message, state: FSMContext, bot: Bot):
    await state.clear()
    remember_user(message.from_user.id)
    if not await is_subscribed(bot, message.from_user.id):
        await message.answer(
            "👋 <b>Привет!</b>\n\n"
            "Чтобы пользоваться ботом, подпишись на канал "
            f'<a href="{REQUIRED_URL}">Speed Up Audio</a>, '
            "затем нажми «Я подписался».",
            reply_markup=sub_kb(), disable_web_page_preview=True,
        )
        return
    await message.answer(
        "🎧 <b>Speed Up Audio</b>\n\n"
        "Выбери функцию или просто пришли:\n\n"
        "• <b>аудиофайл</b> — эффекты, теги, обложка\n"
        "• <b>голосовое / видео / ссылку</b> — найду песню\n"
        "• <b>название</b> — сразу пришлю трек\n"
        "• <b>картинку с подписью</b> после аудио — быстрые теги\n"
        "• /batch — сразу много треков: общие теги, нумерация, обложка",
        reply_markup=start_kb(message.from_user.id),
    )
    await send_banner(bot, message.chat.id)


@dp.callback_query(F.data == "check_sub")
async def on_check_sub(cb: CallbackQuery, bot: Bot, state: FSMContext):
    _SUB_CACHE.pop(cb.from_user.id, None)  # принудительная перепроверка
    if await is_subscribed(bot, cb.from_user.id):
        await cb.answer("Отлично, доступ открыт!")
        await state.clear()
        await cb.message.answer(
            "🎧 <b>Speed Up Audio</b>\n\n"
            "Готово! Выбери функцию или пришли аудио / название / ссылку.",
            reply_markup=start_kb(cb.from_user.id),
        )
    else:
        await cb.answer("Подписка не найдена. Подпишись и попробуй ещё раз.", show_alert=True)


@dp.message(Command("cancel"))
async def cancel(message: Message, state: FSMContext):
    await state.clear()
    BATCHES.pop(message.from_user.id, None)
    await message.answer("Отменено. Пришли аудио, видео, ссылку или название 🎧")


@dp.callback_query(F.data.startswith("menu:"))
async def on_menu(cb: CallbackQuery, state: FSMContext):
    action = cb.data.split(":", 1)[1]
    await cb.answer()
    if action == "search":
        await cb.message.answer(
            "🔎 Пришли <b>голосовое, видео, кружок</b> или <b>ссылку</b>, "
            "либо напиши название песни."
        )
    elif action == "fx":
        await cb.message.answer(
            "🎛 Пришли <b>аудиофайл</b> (mp3, m4a…).\n\n"
            "Открою меню: speed up / slowed, reverb, 8D, теги и обложка."
        )
    elif action == "tags":
        await cb.message.answer(
            "🏷 Пришли аудиофайл — в меню будут «Теги» и «Обложка».\n\n"
            "Быстрый способ: аудио, затем картинка с подписью "
            "<code>Исполнитель - Название</code>."
        )
    elif action == "circle":
        await begin_circle(cb.message, state)
    elif action == "batch":
        await begin_batch(cb.message, cb.from_user.id, state)
    elif action == "donate":
        await send_donate(cb.message)
    elif action == "post":
        await begin_post(cb.message, cb.from_user.id, state)
    elif action == "admin":
        await show_admin(cb.message, cb.from_user.id)
    elif action == "clone":
        await begin_clone(cb.message, state, cb.from_user.id)
    elif action == "mybots":
        text, kb = mybots_view(cb.from_user.id)
        await cb.message.answer(text, reply_markup=kb)


# =====================  ДОНАТ (Stars + другое)  =====================

def donate_kb(user_id: int | None = None) -> InlineKeyboardMarkup:
    b = InlineKeyboardBuilder()
    row = []
    for n in STAR_AMOUNTS:
        row.append(InlineKeyboardButton(text=f"⭐ {n}", callback_data=f"stars:{n}"))
        if len(row) == 3:
            b.row(*row)
            row = []
    if row:
        b.row(*row)
    if user_id and user_id in load_no_broadcast():
        b.row(InlineKeyboardButton(text="✅ Рассылка уже отключена", callback_data="nobc:info"))
    else:
        b.row(InlineKeyboardButton(
            text=f"🔕 Отключить рассылку навсегда — {NO_BROADCAST_STARS} ⭐",
            callback_data="nobc:buy",
        ))
    b.row(InlineKeyboardButton(text="💜 DonationAlerts", url=DONATE_ALERTS_URL))
    b.row(InlineKeyboardButton(text="💳 ЮMoney", url=YOOMONEY_URL))
    b.row(InlineKeyboardButton(text="💎 Крипта (TON)", url=TONKEEPER_URL))
    return b.as_markup()


async def send_donate(message: Message) -> None:
    uid = message.from_user.id if message.from_user else None
    text = (
        "⭐ <b>Поддержать проект</b>\n\n"
        "Самый простой способ — <b>Telegram Stars</b>. "
        "Выбери сумму кнопкой ниже.\n\n"
        f"🔕 Можно навсегда отключить рассылку бота за <b>{NO_BROADCAST_STARS} ⭐</b>.\n\n"
        "Другие способы:\n"
        "• DonationAlerts / ЮMoney — по кнопкам\n"
        f"• TON: <code>{CRYPTO_ADDRESS}</code>"
    )
    await message.answer(text, reply_markup=donate_kb(uid), disable_web_page_preview=True)


@dp.message(Command("donate"))
async def cmd_donate(message: Message):
    await send_donate(message)


@dp.callback_query(F.data.startswith("stars:"))
async def on_stars(cb: CallbackQuery, bot: Bot):
    try:
        amount = int(cb.data.split(":", 1)[1])
    except ValueError:
        await cb.answer("Неверная сумма", show_alert=True)
        return
    if amount not in STAR_AMOUNTS:
        await cb.answer("Неверная сумма", show_alert=True)
        return
    await cb.answer()
    await bot.send_invoice(
        chat_id=cb.from_user.id,
        title="Поддержка Speed Up Audio",
        description=f"Донат {amount} ⭐ — спасибо за поддержку!",
        payload=f"donate_stars_{amount}",
        currency="XTR",
        prices=[LabeledPrice(label="Донат", amount=amount)],
        provider_token="",
    )


@dp.pre_checkout_query()
async def on_pre_checkout(query: PreCheckoutQuery, bot: Bot):
    await bot.answer_pre_checkout_query(query.id, ok=True)


@dp.callback_query(F.data == "nobc:info")
async def on_nobc_info(cb: CallbackQuery):
    await cb.answer("Рассылка для тебя уже отключена навсегда.", show_alert=True)


@dp.callback_query(F.data == "nobc:buy")
async def on_nobc_buy(cb: CallbackQuery, bot: Bot):
    if cb.from_user.id in load_no_broadcast():
        await cb.answer("Уже отключено", show_alert=True)
        return
    await cb.answer()
    await bot.send_invoice(
        chat_id=cb.from_user.id,
        title="Отключить рассылку",
        description=f"Навсегда отключить сообщения рассылки от бота ({NO_BROADCAST_STARS} ⭐)",
        payload="no_broadcast",
        currency="XTR",
        prices=[LabeledPrice(label="Без рассылки", amount=NO_BROADCAST_STARS)],
        provider_token="",
    )


@dp.message(F.successful_payment)
async def on_success_payment(message: Message):
    sp = message.successful_payment
    stars = sp.total_amount
    payload = sp.invoice_payload or ""
    if payload == "no_broadcast":
        add_no_broadcast(message.from_user.id)
        await message.answer(
            "🔕 <b>Рассылка отключена навсегда</b>\n\n"
            "Ты больше не будешь получать массовые сообщения от бота. "
            "Обычные ответы на твои запросы работают как раньше.\n\n"
            f"Списано: <b>{stars} ⭐</b>"
        )
        note = "отключил рассылку"
    else:
        await message.answer(
            f"💜 <b>Спасибо за поддержку!</b>\n\n"
            f"Получено: <b>{stars} ⭐</b>\n"
            "Ты помогаешь развивать бота 🚀"
        )
        note = "донат"
    for admin_id in ADMIN_IDS:
        try:
            await message.bot.send_message(
                admin_id,
                f"⭐ {note}: <code>{message.from_user.id}</code> "
                f"(@{message.from_user.username or '—'}) — <b>{stars} Stars</b>",
            )
        except Exception:
            pass


# =====================  АДМИН-ПАНЕЛЬ  =====================

def admin_kb() -> InlineKeyboardMarkup:
    b = InlineKeyboardBuilder()
    b.row(InlineKeyboardButton(text="📢 Список каналов", callback_data="adm:list"))
    b.row(InlineKeyboardButton(text="➕ Добавить канал", callback_data="adm:add"))
    b.row(InlineKeyboardButton(text="🗑 Убрать канал", callback_data="adm:del"))
    b.row(InlineKeyboardButton(text="📣 Рассылка", callback_data="adm:bc"))
    b.row(InlineKeyboardButton(text="📺 Реклама", callback_data="ad:menu"),
          InlineKeyboardButton(text="🌐 Сеть ботов", callback_data="net:list:0"))
    b.row(InlineKeyboardButton(text="📝 Пост в канал", callback_data="menu:post"))
    b.row(InlineKeyboardButton(text="« В меню", callback_data="adm:back"))
    return b.as_markup()


async def show_admin(message: Message, user_id: int) -> None:
    if not is_admin(user_id):
        await message.answer("Только для админов.")
        return
    if not on_main_bot():
        await message.answer("Админ-панель доступна в основном боте.")
        return
    chans = load_channels()
    users = load_users()
    muted = load_no_broadcast()
    lines = "\n".join(f"• <code>{html.escape(str(c))}</code>" for c in chans) or "— пока нет —"
    await message.answer(
        "🛠 <b>Админ-панель</b>\n\n"
        f"Каналы:\n{lines}\n\n"
        f"Пользователей бота: <b>{len(users)}</b>\n"
        f"Ботов в сети: <b>{len(NET.all_ids())}</b>, уникальных людей: <b>{len(NET.all_user_ids())}</b>\n"
        f"Отключили рассылку: <b>{len(muted)}</b>\n"
        f"Подписка обязательна: <code>{html.escape(REQUIRED_CHANNEL)}</code>\n"
        f"Посты в: <code>{html.escape(str(CHANNEL_ID) or '—')}</code>",
        reply_markup=admin_kb(),
    )


@dp.message(Command("admin"))
async def cmd_admin(message: Message, state: FSMContext):
    await state.clear()
    await show_admin(message, message.from_user.id)


@dp.callback_query(F.data.startswith("adm:"))
async def on_admin(cb: CallbackQuery, state: FSMContext):
    if not admin_here(cb.from_user.id):
        await cb.answer("Нет доступа", show_alert=True)
        return
    action = cb.data.split(":", 1)[1]
    await cb.answer()
    if action == "back":
        await state.clear()
        await cb.message.answer("Меню:", reply_markup=start_kb(cb.from_user.id))
        return
    if action == "list":
        chans = load_channels()
        text = "📢 <b>Каналы</b>\n\n" + (
            "\n".join(f"• <code>{html.escape(str(c))}</code>" for c in chans) or "Пусто"
        )
        await cb.message.answer(text, reply_markup=admin_kb())
        return
    if action == "add":
        await state.set_state(Admin.add_channel)
        await cb.message.answer(
            "Пришли @username канала или числовой id (например <code>-100123…</code>).\n"
            "Бот должен быть админом канала с правом публикации.\n\n/cancel — отмена"
        )
        return
    if action == "del":
        chans = load_channels()
        if not chans:
            await cb.message.answer("Список каналов пуст.", reply_markup=admin_kb())
            return
        b = InlineKeyboardBuilder()
        for c in chans:
            b.row(InlineKeyboardButton(text=f"🗑 {c}", callback_data=f"admrm:{c}"))
        b.row(InlineKeyboardButton(text="« Назад", callback_data="adm:list"))
        await cb.message.answer("Какой канал убрать?", reply_markup=b.as_markup())
        return
    if action == "bc":
        users = load_users()
        muted = load_no_broadcast()
        recipients = len(users - muted)
        await state.set_state(Admin.broadcast)
        await cb.message.answer(
            f"📣 <b>Рассылка</b>\n\n"
            f"Получателей: <b>{recipients}</b> "
            f"(всего {len(users)}, без рассылки {len(muted)})\n\n"
            "Пришли текст или медиа с подписью — это уйдёт всем пользователям бота, "
            "кроме тех, кто отключил рассылку.\n\n/cancel — отмена"
        )
        return


@dp.callback_query(F.data.startswith("admrm:"))
async def on_admin_remove(cb: CallbackQuery):
    if not is_admin(cb.from_user.id):
        await cb.answer("Нет доступа", show_alert=True)
        return
    raw = cb.data.split(":", 1)[1]
    target = _norm_channel(raw)
    chans = load_channels()
    chans = [c for c in chans if str(_norm_channel(c)) != str(target)]
    save_channels(chans)
    await cb.answer("Удалено")
    await cb.message.answer(
        f"✅ Канал <code>{html.escape(str(target))}</code> убран.\n\n"
        "Осталось:\n" + ("\n".join(f"• <code>{html.escape(str(c))}</code>" for c in chans) or "— пусто —"),
        reply_markup=admin_kb(),
    )


@dp.message(Admin.add_channel, F.text)
async def on_admin_add_channel(message: Message, state: FSMContext):
    if not is_admin(message.from_user.id):
        await state.clear()
        return
    text = message.text.strip()
    if text.startswith("/"):
        await state.clear()
        await message.answer("Отменено.")
        return
    ch = _norm_channel(text)
    chans = load_channels()
    if str(ch) in {str(_norm_channel(c)) for c in chans}:
        await message.answer("Этот канал уже в списке.", reply_markup=admin_kb())
        await state.clear()
        return
    chans.append(ch)
    save_channels(chans)
    await state.clear()
    await message.answer(
        f"✅ Добавлен: <code>{html.escape(str(ch))}</code>\n\n"
        "Убедись, что бот — админ канала с правом постить.",
        reply_markup=admin_kb(),
    )


@dp.message(Admin.broadcast)
async def on_broadcast_content(message: Message, state: FSMContext, bot: Bot):
    if not is_admin(message.from_user.id):
        await state.clear()
        return
    if message.text and message.text.startswith("/"):
        await state.clear()
        await message.answer("Отменено.", reply_markup=admin_kb())
        return
    await state.clear()
    users = load_users()
    muted = load_no_broadcast()
    targets = [uid for uid in users if uid not in muted]
    status = await message.answer(f"📣 Рассылаю… 0/{len(targets)}")
    ok = fail = 0
    for i, uid in enumerate(targets, 1):
        try:
            await bot.copy_message(uid, message.chat.id, message.message_id)
            ok += 1
        except TelegramAPIError:
            fail += 1
        if i % 25 == 0:
            try:
                await status.edit_text(f"📣 Рассылаю… {i}/{len(targets)}")
            except TelegramBadRequest:
                pass
        await asyncio.sleep(0.05)
    await status.edit_text(
        f"✅ Рассылка завершена\n\nДоставлено: <b>{ok}</b>\nОшибок: <b>{fail}</b>",
        reply_markup=admin_kb(),
    )


# =====================  СЕТЬ БОТОВ: клоны, статистика, реклама  =====================

class CloneFlow(StatesGroup):
    token = State()


class AdFlow(StatesGroup):
    content = State()
    buttons = State()


def admin_here(user_id: int) -> bool:
    """Админ-функции работают только в основном боте (клоны не владеют каналами и админкой сети)."""
    return is_admin(user_id) and on_main_bot()


def fmt_date(ts: float) -> str:
    return time.strftime("%d.%m.%Y", time.localtime(ts)) if ts else "—"


def stat_line(bid: int) -> str:
    st = NET.store(bid).stats()
    return f"всего <b>{st['total']}</b> · за сутки {st['day']} · за неделю {st['week']}"


def ad_title(ad: dict) -> str:
    plain = re.sub(r"<[^>]+>", "", ad.get("html") or "").strip().replace("\n", " ")
    return plain[:40] or {"photo": "📷 фото", "video": "🎬 видео", "animation": "🎞 гиф"}.get(ad["type"], "без текста")


async def send_banner(bot: Bot, chat_id: int) -> None:
    """Баннер из рекламной кампании под меню /start (если для этого бота есть активный баннер)."""
    if NET is None or chat_id in load_no_broadcast():
        return
    banners = NET.ads.banners_for(str(bot.id))
    if not banners:
        return
    ad = random.choice(banners)
    try:
        await send_ad(bot, NET.main_bot, NET.ads, ad, chat_id)
        NET.ads.bump(ad["id"], str(bot.id), "views")
    except Exception:
        logging.warning("banner failed", exc_info=True)


# ---------- создать такого же бота ----------

CLONE_INTRO = (
    "🤖 <b>Создать такого же бота</b>\n\n"
    "1. Открой @BotFather, отправь /newbot и получи токен.\n"
    "2. Пришли токен сюда (выглядит как <code>123456789:AAH…</code>).\n\n"
    "Бот будет работать в сети Speed Up Audio: в нём может показываться реклама, "
    "а владелец сети видит статистику. Управление: /mybots\n\n/cancel — отмена"
)


async def begin_clone(message: Message, state: FSMContext, user_id: int) -> None:
    await state.clear()
    if len(NET.owned_by(user_id)) >= MAX_CLONES_PER_USER and not is_admin(user_id):
        await message.answer(f"У тебя уже {MAX_CLONES_PER_USER} бота — это максимум. Лишний можно удалить: /mybots")
        return
    await state.set_state(CloneFlow.token)
    await message.answer(CLONE_INTRO, disable_web_page_preview=True)


@dp.message(CloneFlow.token, F.text)
async def on_clone_token(message: Message, state: FSMContext):
    text = message.text.strip()
    if text.startswith("/"):
        await state.clear()
        await message.answer("Отменено.")
        return
    try:                                   # токен лучше не оставлять в переписке
        await message.delete()
    except TelegramAPIError:
        pass
    if len(NET.owned_by(message.from_user.id)) >= MAX_CLONES_PER_USER and not is_admin(message.from_user.id):
        await state.clear()
        await message.answer(f"Максимум {MAX_CLONES_PER_USER} бота. Лишний можно удалить: /mybots")
        return
    wait = await message.answer("⏳ Проверяю токен и запускаю бота…")
    try:
        info = await NET.add(text, message.from_user.id)
    except ValueError as e:
        await wait.edit_text(f"⚠️ {html.escape(str(e))}\n\nПришли токен ещё раз или /cancel.")
        return
    except Exception:
        logging.exception("clone add failed")
        await wait.edit_text("⚠️ Не получилось запустить бота. Попробуй позже.")
        return
    await state.clear()
    await wait.edit_text(
        f"✅ <b>Готово!</b> Твой бот @{html.escape(info['username'])} запущен.\n\n"
        "Открой его и нажми /start. Управление: /mybots")
    for aid in ADMIN_IDS:
        try:
            await NET.main_bot.send_message(
                aid, f"🤖 Подключён новый бот @{html.escape(info['username'])} "
                     f"(владелец <code>{message.from_user.id}</code>)")
        except TelegramAPIError:
            pass


def mybots_view(user_id: int) -> tuple[str, InlineKeyboardMarkup]:
    ids = NET.owned_by(user_id)
    b = InlineKeyboardBuilder()
    if not ids:
        b.row(InlineKeyboardButton(text="🤖 Создать бота", callback_data="menu:clone"))
        return "У тебя пока нет своих ботов.", b.as_markup()
    lines = []
    for bid in ids:
        info = NET.clone_info(bid)
        state_txt = "🟢 работает" if NET.running(bid) else ("🔴 токен отозван" if info.get("revoked") else "⏸ остановлен")
        lines.append(f"• @{html.escape(info['username'])} — {state_txt}\n  {stat_line(bid)}")
        toggle = (InlineKeyboardButton(text=f"⏸ @{info['username']}", callback_data=f"mb:stop:{bid}")
                  if NET.running(bid) else
                  InlineKeyboardButton(text=f"▶️ @{info['username']}", callback_data=f"mb:go:{bid}"))
        b.row(toggle, InlineKeyboardButton(text="🗑 Удалить", callback_data=f"mb:del:{bid}"))
    b.row(InlineKeyboardButton(text="🤖 Создать ещё", callback_data="menu:clone"))
    return "🗂 <b>Твои боты</b>\n\n" + "\n".join(lines), b.as_markup()


@dp.message(Command("mybots"))
async def cmd_mybots(message: Message, state: FSMContext):
    await state.clear()
    text, kb = mybots_view(message.from_user.id)
    await message.answer(text, reply_markup=kb)


@dp.callback_query(F.data.startswith("mb:"))
async def on_mybots(cb: CallbackQuery):
    _, action, raw = cb.data.split(":", 2)
    bid = int(raw)
    info = NET.clone_info(bid)
    if not info or (info["owner_id"] != cb.from_user.id and not is_admin(cb.from_user.id)):
        await cb.answer("Нет доступа", show_alert=True)
        return
    await cb.answer()
    if action == "stop":
        await NET.stop(bid)
    elif action == "go":
        if info.get("revoked"):
            await cb.message.answer("Токен этого бота отозван в @BotFather. Удали бота и подключи заново.")
            return
        await NET.resume(bid)
    elif action == "del":
        b = InlineKeyboardBuilder()
        b.row(InlineKeyboardButton(text="🗑 Да, удалить", callback_data=f"mb:delok:{bid}"),
              InlineKeyboardButton(text="« Назад", callback_data=f"mb:list:{bid}"))
        await cb.message.edit_text(f"Удалить @{html.escape(info['username'])} из сети? Бот перестанет отвечать.",
                                   reply_markup=b.as_markup())
        return
    elif action == "delok":
        await NET.remove(bid)
    text, kb = mybots_view(cb.from_user.id)
    try:
        await cb.message.edit_text(text, reply_markup=kb)
    except TelegramBadRequest:
        pass


# ---------- админ: подключённые боты ----------

def net_view() -> tuple[str, InlineKeyboardMarkup]:
    ids = NET.all_ids()
    total = sum(NET.store(i).stats()["total"] for i in ids)
    lines = [f"🌐 <b>Сеть ботов</b>\n\nБотов: <b>{len(ids)}</b> (клонов {len(ids) - 1})\n"
             f"Уникальных людей: <b>{len(NET.all_user_ids())}</b> (аккаунтов в ботах: {total})\n"]
    b = InlineKeyboardBuilder()
    for bid in ids:
        mark = "🟢" if NET.running(bid) else "⏸"
        lines.append(f"{html.escape(NET.label(bid)) if NET.is_main(bid) else mark + ' ' + html.escape(NET.label(bid))}: {stat_line(bid)}")
        if not NET.is_main(bid):
            b.row(InlineKeyboardButton(text=f"{mark} {NET.label(bid)} · {NET.store(bid).stats()['total']}",
                                       callback_data=f"net:bot:{bid}"))
    b.row(InlineKeyboardButton(text="📺 Реклама во всю сеть", callback_data="ad:new:all"))
    b.row(InlineKeyboardButton(text="📺 Все рекламы", callback_data="ad:menu"),
          InlineKeyboardButton(text="🛠 Админ-панель", callback_data="net:admin"))
    return "\n".join(lines), b.as_markup()


def net_bot_view(bid: int) -> tuple[str, InlineKeyboardMarkup]:
    info = NET.clone_info(bid)
    state_txt = "🟢 работает" if NET.running(bid) else ("🔴 токен отозван" if info.get("revoked") else "⏸ остановлен")
    text = (f"🤖 <b>@{html.escape(info['username'])}</b> ({html.escape(info.get('name', ''))})\n\n"
            f"Статус: {state_txt}\nВладелец: <code>{info['owner_id']}</code>\n"
            f"Подключён: {fmt_date(info['created'])}\nПользователи: {stat_line(bid)}")
    b = InlineKeyboardBuilder()
    b.row(InlineKeyboardButton(text="📺 Реклама в этот бот", callback_data=f"ad:new:{bid}"))
    if NET.running(bid):
        b.row(InlineKeyboardButton(text="⏸ Остановить", callback_data=f"net:stop:{bid}"))
    else:
        b.row(InlineKeyboardButton(text="▶️ Запустить", callback_data=f"net:go:{bid}"))
    b.row(InlineKeyboardButton(text="🗑 Отключить и удалить", callback_data=f"net:del:{bid}"))
    b.row(InlineKeyboardButton(text="« К списку", callback_data="net:list:0"))
    return text, b.as_markup()


@dp.callback_query(F.data.startswith("net:"))
async def on_net(cb: CallbackQuery):
    if not admin_here(cb.from_user.id):
        await cb.answer("Нет доступа", show_alert=True)
        return
    parts = cb.data.split(":")
    action, bid = parts[1], int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
    await cb.answer()
    if action == "admin":
        await show_admin(cb.message, cb.from_user.id)
        return
    if bid and not NET.clone_info(bid):
        action = "list"
    if action == "stop":
        await NET.stop(bid)
    elif action == "go":
        await NET.resume(bid)
    elif action == "del":
        b = InlineKeyboardBuilder()
        b.row(InlineKeyboardButton(text="🗑 Да, удалить", callback_data=f"net:delok:{bid}"),
              InlineKeyboardButton(text="« Назад", callback_data=f"net:bot:{bid}"))
        await cb.message.edit_text(f"Отключить и удалить @{html.escape(NET.clone_info(bid)['username'])}?",
                                   reply_markup=b.as_markup())
        return
    elif action == "delok":
        await NET.remove(bid)
        action = "list"
    if action in ("list", "delok") or not NET.clone_info(bid):
        text, kb = net_view()
    else:
        text, kb = net_bot_view(bid)
    try:
        await cb.message.edit_text(text, reply_markup=kb)
    except TelegramBadRequest:
        await cb.message.answer(text, reply_markup=kb)


# ---------- админ: реклама ----------

def ads_menu_view() -> tuple[str, InlineKeyboardMarkup]:
    ads = sorted(NET.ads.ads.values(), key=lambda a: a["created"], reverse=True)[:10]
    b = InlineKeyboardBuilder()
    lines = ["📺 <b>Реклама</b>\n"]
    for ad in ads:
        t = NET.ads.totals(ad)
        mode = AD_MODES[ad["mode"]]
        flag = "" if ad["mode"] == "send" else (" 🟢" if ad["active"] else " ⏸")
        lines.append(f"• {mode}{flag} «{html.escape(ad_title(ad))}» — доставлено {t['ok']}, показов {t['views']}")
        b.row(InlineKeyboardButton(text=f"{mode[:1]} {ad_title(ad)[:30]}", callback_data=f"ad:view:{ad['id']}"))
    if not ads:
        lines.append("Пока ни одной рекламы.")
    b.row(InlineKeyboardButton(text="➕ Новая реклама", callback_data="ad:new:pick"))
    b.row(InlineKeyboardButton(text="🌐 Сеть ботов", callback_data="net:list:0"),
          InlineKeyboardButton(text="🛠 Админ-панель", callback_data="net:admin"))
    lines.append("\n📣 Рассылка уходит всем людям в выбранных ботах.\n"
                 "📌 Баннер показывается под меню /start, пока включён.")
    return "\n".join(lines), b.as_markup()


def ad_view(ad: dict) -> tuple[str, InlineKeyboardMarkup]:
    t = NET.ads.totals(ad)
    rows = []
    for key, row in ad["stats"].items():
        label = NET.label(int(key)) if key.isdigit() and int(key) in NET.bots else key
        rows.append(f"• {html.escape(label)}: доставлено {row.get('ok', 0)}, ошибок {row.get('fail', 0)}, "
                    f"показов {row.get('views', 0)}")
    target = "вся сеть" if "all" in ad["targets"] else ", ".join(
        html.escape(NET.label(int(x))) for x in ad["targets"] if x.isdigit())
    text = (f"📺 <b>{AD_MODES[ad['mode']]}</b> «{html.escape(ad_title(ad))}»\n\n"
            f"Создана: {fmt_date(ad['created'])}\nКуда: {target}\n"
            f"Итого: доставлено <b>{t['ok']}</b>, ошибок {t['fail']}, показов баннера {t['views']}\n\n"
            + ("\n".join(rows) or "Статистики пока нет."))
    b = InlineKeyboardBuilder()
    if ad["mode"] == "banner":
        b.row(InlineKeyboardButton(text="⏸ Выключить" if ad["active"] else "▶️ Включить",
                                   callback_data=f"ad:tog:{ad['id']}"))
    b.row(InlineKeyboardButton(text="🗑 Удалить", callback_data=f"ad:del:{ad['id']}"))
    b.row(InlineKeyboardButton(text="« К рекламам", callback_data="ad:menu"))
    return text, b.as_markup()


def ad_targets_kb(sel: list[str]) -> InlineKeyboardMarkup:
    b = InlineKeyboardBuilder()
    all_sel = "all" in sel
    b.row(InlineKeyboardButton(text=("✅ " if all_sel else "⬜ ") + "🌐 Вся сеть (и будущие боты)",
                               callback_data="ad:t:all"))
    for bid in NET.all_ids():
        mark = "✅" if (all_sel or str(bid) in sel) else "⬜"
        b.row(InlineKeyboardButton(text=f"{mark} {NET.label(bid)} · {NET.store(bid).stats()['total']}",
                                   callback_data=f"ad:t:{bid}"))
    b.row(InlineKeyboardButton(text="➡️ Далее", callback_data="ad:t:next"),
          InlineKeyboardButton(text="✖ Отмена", callback_data="ad:cancel"))
    return b.as_markup()


async def edit_or_answer(cb: CallbackQuery, text: str, kb: InlineKeyboardMarkup) -> None:
    try:
        await cb.message.edit_text(text, reply_markup=kb)
    except TelegramBadRequest:
        await cb.message.answer(text, reply_markup=kb)


@dp.callback_query(F.data.startswith("ad:"))
async def on_ad_cb(cb: CallbackQuery, state: FSMContext):
    if not admin_here(cb.from_user.id):
        await cb.answer("Нет доступа", show_alert=True)
        return
    parts = cb.data.split(":")
    action, arg = parts[1], (parts[2] if len(parts) > 2 else "")
    await cb.answer()
    data = await state.get_data()

    if action == "menu":
        await state.clear()
        text, kb = ads_menu_view()
        await edit_or_answer(cb, text, kb)
    elif action == "view":
        ad = NET.ads.get(arg)
        if ad:
            text, kb = ad_view(ad)
            await edit_or_answer(cb, text, kb)
    elif action == "tog":
        ad = NET.ads.get(arg)
        if ad:
            ad["active"] = not ad["active"]
            NET.ads.save()
            text, kb = ad_view(ad)
            await edit_or_answer(cb, text, kb)
    elif action == "del":
        NET.ads.delete(arg)
        text, kb = ads_menu_view()
        await edit_or_answer(cb, text, kb)
    elif action == "cancel":
        await state.clear()
        await cb.message.answer("Отменено.")
    elif action == "new":
        await state.clear()
        await state.update_data(ad_targets=[] if arg == "pick" else [arg])
        await state.set_state(AdFlow.content)
        await cb.message.answer(
            "📺 <b>Новая реклама</b>\n\nПришли само объявление: текст, фото, видео или гиф "
            "(с подписью, если нужна). Форматирование сохранится.\n"
            "Фото и видео до 20 МБ, подпись до 1024 символов.\n\n/cancel — отмена")
    elif action == "skipbtn":
        await state.update_data(ad_buttons=None)
        await ask_ad_mode(cb.message, state)
    elif action == "mode":
        await state.update_data(ad_mode=arg)
        sel = data.get("ad_targets", [])
        await cb.message.answer("Куда показывать? Отметь боты и нажми «Далее».", reply_markup=ad_targets_kb(sel))
    elif action == "t":
        sel = list(data.get("ad_targets", []))
        if arg == "all":
            sel = [] if "all" in sel else ["all"]
        elif arg == "next":
            if not sel:
                await cb.answer("Выбери хотя бы один бот", show_alert=True)
                return
            await show_ad_confirm(cb.message, state)
            return
        else:
            if "all" in sel:
                sel = [str(i) for i in NET.all_ids() if str(i) != arg]
            elif arg in sel:
                sel.remove(arg)
            else:
                sel.append(arg)
        await state.update_data(ad_targets=sel)
        try:
            await cb.message.edit_reply_markup(reply_markup=ad_targets_kb(sel))
        except TelegramBadRequest:
            pass
    elif action == "go":
        await launch_ad(cb, state)


@dp.message(AdFlow.content)
async def on_ad_content(message: Message, state: FSMContext):
    if not admin_here(message.from_user.id):
        await state.clear()
        return
    if message.text and message.text.startswith("/"):
        await state.clear()
        await message.answer("Отменено.")
        return
    html_text = message.html_text if (message.text or message.caption) else ""
    if message.text:
        content = {"type": "text", "html": html_text}
    else:
        if message.photo:
            kind, media = "photo", message.photo[-1]
        elif message.video:
            kind, media = "video", message.video
        elif message.animation:
            kind, media = "animation", message.animation
        else:
            await message.answer("Нужен текст, фото, видео или гиф. Пришли ещё раз или /cancel.")
            return
        if (media.file_size or 0) > 20 * 1024 * 1024:
            await message.answer("Файл больше 20 МБ, его не получится переслать в другие боты. Пришли поменьше.")
            return
        if len(message.caption or "") > 1024:
            await message.answer("Подпись длиннее 1024 символов. Сократи и пришли заново.")
            return
        content = {"type": kind, "html": html_text, "file": media.file_id,
                   "filename": getattr(media, "file_name", None) or kind}
    await state.update_data(ad_content=content)
    await state.set_state(AdFlow.buttons)
    b = InlineKeyboardBuilder()
    b.row(InlineKeyboardButton(text="Без кнопок", callback_data="ad:skipbtn"))
    await message.answer(
        "Добавить кнопки-ссылки? Каждая строка — ряд, кнопки в ряду через |:\n\n"
        "<code>Канал - https://t.me/speedupaudioe | Сайт - https://example.com</code>\n\n"
        "Или нажми «Без кнопок».", reply_markup=b.as_markup(), disable_web_page_preview=True)


@dp.message(AdFlow.buttons, F.text)
async def on_ad_buttons(message: Message, state: FSMContext):
    if not admin_here(message.from_user.id):
        await state.clear()
        return
    if message.text.startswith("/"):
        await state.clear()
        await message.answer("Отменено.")
        return
    rows = parse_buttons(message.text)
    if not rows:
        await message.answer("Не разобрал. Формат: <code>Текст - https://ссылка</code>. Пришли ещё раз.")
        return
    await state.update_data(ad_buttons=[[list(x) for x in row] for row in rows])
    await ask_ad_mode(message, state)


async def ask_ad_mode(message: Message, state: FSMContext) -> None:
    await state.set_state(None)
    b = InlineKeyboardBuilder()
    b.row(InlineKeyboardButton(text=AD_MODES["send"] + " (одним сообщением всем)", callback_data="ad:mode:send"))
    b.row(InlineKeyboardButton(text=AD_MODES["banner"] + " (под меню, пока включён)", callback_data="ad:mode:banner"))
    await message.answer("Формат рекламы:", reply_markup=b.as_markup())


async def show_ad_confirm(message: Message, state: FSMContext) -> None:
    data = await state.get_data()
    content, targets, mode = data.get("ad_content"), data.get("ad_targets"), data.get("ad_mode")
    if not content or not targets or not mode:
        await message.answer("Сессия устарела, начни заново: /admin")
        await state.clear()
        return
    ad = {**content, "buttons": data.get("ad_buttons"), "file_ids": {}}
    try:
        await send_ad(message.bot, NET.main_bot, NET.ads, ad, message.chat.id)   # предпросмотр
    except Exception as e:
        await message.answer(f"⚠️ Объявление не отправляется: {html.escape(str(e))}\nНачни заново: /admin")
        await state.clear()
        return
    muted = load_no_broadcast()
    people = NET.recipients(targets, muted)
    where = "вся сеть" if "all" in targets else ", ".join(html.escape(NET.label(int(t))) for t in targets)
    b = InlineKeyboardBuilder()
    b.row(InlineKeyboardButton(text="🚀 Запустить", callback_data="ad:go"),
          InlineKeyboardButton(text="✖ Отмена", callback_data="ad:cancel"))
    await message.answer(
        f"Так увидят люди. Формат: <b>{AD_MODES[mode]}</b>\nКуда: {where}\n"
        + (f"Получат сейчас: <b>{people}</b> чел. (без тех, кто отключил рассылку)" if mode == "send"
           else "Баннер появится под меню /start в выбранных ботах."),
        reply_markup=b.as_markup())


AD_TASKS: set[asyncio.Task] = set()


async def launch_ad(cb: CallbackQuery, state: FSMContext) -> None:
    data = await state.get_data()
    content, targets, mode = data.get("ad_content"), data.get("ad_targets"), data.get("ad_mode")
    await state.clear()
    if not content or not targets or not mode:
        await cb.message.answer("Сессия устарела, начни заново: /admin")
        return
    ad = NET.ads.create({**content, "buttons": data.get("ad_buttons"), "targets": targets, "mode": mode})
    if mode == "banner":
        text, kb = ad_view(ad)
        await cb.message.answer("✅ Баннер включён.\n\n" + text, reply_markup=kb)
        return
    status = await cb.message.answer("📣 Рассылаю…")

    async def progress(done: int, total: int) -> None:
        try:
            await status.edit_text(f"📣 Рассылаю… {done}/{total}")
        except TelegramBadRequest:
            pass

    async def job() -> None:
        try:
            await NET.run_ad(ad["id"], load_no_broadcast(), progress)
            text, kb = ad_view(NET.ads.get(ad["id"]))
            await status.edit_text("✅ Рассылка завершена\n\n" + text, reply_markup=kb)
        except Exception:
            logging.exception("ad job failed")
            await status.edit_text("⚠️ Рассылка прервалась, подробности в логах. Статистика сохранена.")

    t = asyncio.create_task(job())
    AD_TASKS.add(t)
    t.add_done_callback(AD_TASKS.discard)


# =====================  ВИДЕО В КРУЖОК  =====================

async def make_circle(src: Path, dst: Path) -> None:
    """Квадрат по центру кадра, 640x640, до 60 секунд (требования кружков Telegram)."""
    vf = "crop='min(iw,ih)':'min(iw,ih)',scale=640:640,format=yuv420p"
    await run_ffmpeg("-i", str(src), "-t", "60", "-vf", vf,
                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                     "-maxrate", "1500k", "-bufsize", "3000k",
                     "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(dst))


async def begin_circle(message: Message, state: FSMContext) -> None:
    await state.clear()
    await state.set_state(Circle.video)
    await message.answer(
        "⭕ Пришли видео, и я сделаю из него кружок.\n\n"
        "Я вырежу квадрат по центру кадра. Кружок в Telegram длится до 60 секунд, "
        "если видео длиннее, я его обрежу.\n\nОтмена: /cancel"
    )


@dp.message(Command("circle"))
async def cmd_circle(message: Message, state: FSMContext):
    await begin_circle(message, state)


@dp.message(Circle.video, F.video | F.video_note | F.animation | F.document.mime_type.startswith("video/"))
async def on_circle_video(message: Message, bot: Bot, state: FSMContext):
    media = message.video or message.video_note or message.animation or message.document
    if media.file_size and media.file_size > MAX_TG_DOWNLOAD:
        await message.reply("Видео больше 20 МБ, Telegram не даёт мне его скачать. Пришли покороче.")
        return
    status = await message.reply("⭕ Делаю кружок, это может занять до минуты...")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "input", Path(tmp) / "circle.mp4"
            await bot.download(media.file_id, destination=src)
            await make_circle(src, out)
            duration = getattr(media, "duration", None)
            await message.answer_video_note(FSInputFile(out), length=640,
                                            duration=min(int(duration), 60) if duration else None)
        await status.delete()
        await state.clear()
    except Exception:
        logging.exception("circle error")
        await status.edit_text("⚠️ Не получилось сделать кружок. Попробуй другое видео.")


@dp.message(Circle.video, F.text)
async def on_circle_wrong(message: Message):
    await message.reply("Пришли видео, из которого сделать кружок. Отмена: /cancel")


# =====================  ПОСТЫ В КАНАЛ  =====================

def post_ready(user_id: int) -> str | None:
    """Возвращает текст ошибки или None, если всё готово."""
    if not CHANNEL_ID or not ADMIN_IDS:
        return ("Посты не настроены. Укажи переменные окружения CHANNEL_ID (канал) "
                "и ADMIN_IDS (твой Telegram id, узнать можно у @userinfobot).")
    if user_id not in ADMIN_IDS:
        return "Эта функция доступна только админам бота."
    return None


def rows_to_kb(rows: list | None) -> InlineKeyboardMarkup | None:
    if not rows:
        return None
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=t, url=u) for t, u in row] for row in rows
    ])


def parse_buttons(text: str) -> list | None:
    """Каждая строка — ряд кнопок. Кнопки в ряду разделяются знаком |."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        row = []
        for part in line.split("|"):
            m = BTN_RE.match(part.strip())
            if not m:
                return None
            url = m["url"]
            if url.startswith("t.me/"):
                url = "https://" + url
            row.append((m["text"].strip(), url))
        rows.append(row)
    return rows or None


async def begin_post(message: Message, user_id: int, state: FSMContext) -> None:
    if not on_main_bot():
        await message.answer("Посты в каналы доступны только в основном боте.")
        return
    error = post_ready(user_id)
    if error:
        await message.answer(error)
        return
    await state.clear()
    await state.set_state(Post.content)
    await message.answer(
        f"📢 Пост в <b>{html.escape(str(CHANNEL_ID))}</b>\n\n"
        "Пришли сам пост: текст, фото, видео, аудио или файл (с подписью, если нужна). "
        "Форматирование сохранится.\n\nОтмена: /cancel"
    )


@dp.message(Command("post"))
async def cmd_post(message: Message, state: FSMContext):
    await begin_post(message, message.from_user.id, state)


@dp.message(Post.content)
async def post_content(message: Message, state: FSMContext):
    await state.update_data(src_chat=message.chat.id, src_msg=message.message_id)
    await state.set_state(Post.buttons)
    skip = InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="⏭ Без кнопок", callback_data="post:skip"),
        InlineKeyboardButton(text="❌ Отмена", callback_data="post:cancel"),
    ]])
    await message.answer(
        "Теперь кнопки под постом. Каждая строка — один ряд, формат:\n\n"
        "<code>Текст кнопки - https://ссылка</code>\n\n"
        "Несколько кнопок в одном ряду разделяй знаком |:\n"
        "<code>Канал - https://t.me/speedupaudioe | Музыка - https://t.me/tipokeee</code>\n\n"
        "Или нажми «Без кнопок».",
        reply_markup=skip, disable_web_page_preview=True,
    )


async def show_preview(bot: Bot, chat_id: int, state: FSMContext) -> None:
    data = await state.get_data()
    await bot.copy_message(chat_id, data["src_chat"], data["src_msg"],
                           reply_markup=rows_to_kb(data.get("rows")))
    await state.set_state(Post.confirm)
    confirm = InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="✅ Опубликовать", callback_data="post:publish"),
        InlineKeyboardButton(text="❌ Отмена", callback_data="post:cancel"),
    ]])
    await bot.send_message(
        chat_id,
        f"👆 Так пост будет выглядеть в канале "
        f"<b>{html.escape(str(CHANNEL_ID))}</b>. Публикуем?",
        reply_markup=confirm,
    )


@dp.message(Post.buttons, F.text)
async def post_buttons(message: Message, state: FSMContext, bot: Bot):
    rows = parse_buttons(message.text)
    if not rows:
        await message.reply(
            "Не разобрал кнопки 🤔 Формат строки: "
            "<code>Текст - https://ссылка</code>. Попробуй ещё раз или нажми «Без кнопок»."
        )
        return
    await state.update_data(rows=rows)
    await show_preview(bot, message.chat.id, state)


@dp.callback_query(F.data == "post:cancel")
async def post_cancel(cb: CallbackQuery, state: FSMContext):
    await state.clear()
    await cb.answer()
    await cb.message.answer("Отменено.")


@dp.callback_query(Post.buttons, F.data == "post:skip")
async def post_skip(cb: CallbackQuery, state: FSMContext, bot: Bot):
    await cb.answer()
    await state.update_data(rows=None)
    await show_preview(bot, cb.message.chat.id, state)


@dp.callback_query(Post.confirm, F.data == "post:publish")
async def post_publish(cb: CallbackQuery, state: FSMContext, bot: Bot):
    if post_ready(cb.from_user.id):
        await cb.answer("Нет доступа", show_alert=True)
        return
    data = await state.get_data()
    await cb.answer()
    try:
        await bot.copy_message(CHANNEL_ID, data["src_chat"], data["src_msg"],
                               reply_markup=rows_to_kb(data.get("rows")))
        await cb.message.answer("✅ Пост опубликован!")
        await state.clear()
    except TelegramAPIError as e:
        await cb.message.answer(
            f"⚠️ Не получилось опубликовать: {html.escape(e.message)}\n\n"
            "Проверь, что бот добавлен в канал администратором с правом публикации "
            "и что CHANNEL_ID указан верно."
        )


# =====================  ПАКЕТНЫЙ РЕЖИМ (/batch)  =====================
# Много треков за раз: общие теги, нумерация, «Исполнитель - Название» из имени файла,
# обложка для всех, конвертация в mp3 с выбором битрейта, копия slowed / sped up.

BATCH_MAX = 15
BATCH_SPEEDS = (0, 0.8, 1.25, 1.5)          # 0 = без копии
BATCH_BITRATES = ("128k", "192k", "256k", "320k")
TAG_KEYS = {"исполнитель": "artist", "артист": "artist", "artist": "artist",
            "альбом": "album", "album": "album", "жанр": "genre", "genre": "genre",
            "год": "year", "year": "year"}


@dataclass
class BatchSession:
    user_id: int
    files: list = field(default_factory=list)     # {file_id, name, ext, title, artist}
    artist: str = ""
    album: str = ""
    genre: str = ""
    year: str = ""
    number: bool = True                           # нумеровать по порядку
    parse_name: bool = True                       # «Исполнитель - Название» из имени файла
    speed: float = 0                              # 0 — без копии
    bitrate: str = "192k"
    as_zip: bool = False
    cover_file_id: str | None = None
    version: int = 0                              # для «склейки» уведомлений о файлах
    ctl: Message | None = None                    # сообщение со счётчиком файлов
    busy: bool = False


BATCHES: dict[int, BatchSession] = {}


def parse_batch_tags(text: str) -> tuple[dict, str | None]:
    """Строки «Ключ: значение». «-» очищает поле. Возвращает (теги, ошибка)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([^:=]+?)\s*[:=]\s*(.*?)\s*$", line)
        key = TAG_KEYS.get(m.group(1).lower()) if m else None
        if not key:
            continue
        value = "" if m.group(2) in ("-", "—", "–") else m.group(2)
        if key == "year" and value and not re.fullmatch(r"\d{4}", value):
            return {}, "Год должен состоять из четырёх цифр, например 2024."
        out[key] = value
    if not out:
        return {}, "Не нашёл ни одного поля."
    return out, None


def batch_names(b: BatchSession, f: dict) -> tuple[str, str]:
    """(название, исполнитель) для файла: имя файла -> теги из файла -> имя без расширения."""
    stem = Path(f["name"]).stem if f["name"] else ""
    artist, title = f["artist"], f["title"]
    if b.parse_name and " - " in stem:
        artist, title = parse_artist_title(stem)
    elif not title:
        title = stem or "Track"
    if b.artist:
        artist = b.artist
    return title, artist


def batch_extra(b: BatchSession, number: int) -> dict:
    extra = {}
    if b.album:
        extra["album"] = b.album
    if b.genre:
        extra["genre"] = b.genre
    if b.year:
        extra["date"] = b.year
    if b.number:
        extra["track"] = str(number)
    return extra


def speed_label(v: float) -> str:
    return f"speed up {v:g}x" if v > 1 else f"slowed {v:g}x"


def batch_menu_text(b: BatchSession) -> str:
    preview = []
    for f in b.files[:5]:
        title, artist = batch_names(b, f)
        preview.append(f"• {html.escape(artist + ' — ' if artist else '')}{html.escape(title)}")
    if len(b.files) > 5:
        preview.append(f"… и ещё {len(b.files) - 5}")
    return (
        f"📦 <b>Пакет: {len(b.files)} файл(ов)</b>\n" + "\n".join(preview) + "\n\n"
        f"👤 Исполнитель: <b>{html.escape(b.artist or 'из файла')}</b>\n"
        f"💿 Альбом: <b>{html.escape(b.album or '—')}</b>\n"
        f"🎼 Жанр: <b>{html.escape(b.genre or '—')}</b>\n"
        f"📅 Год: <b>{html.escape(b.year or '—')}</b>\n"
        f"🖼 Обложка: <b>{'новая для всех' if b.cover_file_id else 'как в файлах'}</b>\n"
        f"🔢 Нумерация: <b>{'вкл' if b.number else 'выкл'}</b>   "
        f"📝 Имя файла → теги: <b>{'вкл' if b.parse_name else 'выкл'}</b>\n"
        f"⏱ Копия: <b>{speed_label(b.speed) if b.speed else 'нет'}</b>   "
        f"🎚 Битрейт: <b>{b.bitrate}</b>\n"
        f"📤 Отправка: <b>{'одним архивом' if b.as_zip else 'файлами'}</b>"
    )


def batch_kb(b: BatchSession) -> InlineKeyboardMarkup:
    def mark(cond: bool) -> str:
        return "✅ " if cond else ""
    k = InlineKeyboardBuilder()
    k.row(InlineKeyboardButton(text="✏️ Теги", callback_data="bt:tags"),
          InlineKeyboardButton(text=f"🖼 Обложка {'✅' if b.cover_file_id else ''}".strip(),
                               callback_data="bt:cover"))
    k.row(InlineKeyboardButton(text=f"{mark(b.number)}🔢 Нумерация", callback_data="bt:num"),
          InlineKeyboardButton(text=f"{mark(b.parse_name)}📝 Имя → теги", callback_data="bt:parse"))
    k.row(*[InlineKeyboardButton(text=f"{mark(abs(b.speed - v) < 1e-9)}{'без копии' if not v else f'{v:g}x'}",
                                 callback_data=f"bt:spd:{v}") for v in BATCH_SPEEDS])
    k.row(*[InlineKeyboardButton(text=f"{mark(b.bitrate == r)}{r[:-1]}", callback_data=f"bt:br:{r}")
            for r in BATCH_BITRATES])
    k.row(InlineKeyboardButton(text=f"{mark(b.as_zip)}📦 Одним архивом", callback_data="bt:zip"))
    k.row(InlineKeyboardButton(text="▶️ Создать", callback_data="bt:go"),
          InlineKeyboardButton(text="❌ Отмена", callback_data="bt:cancel"))
    return k.as_markup()


async def begin_batch(message: Message, user_id: int, state: FSMContext) -> None:
    await state.clear()
    BATCHES[user_id] = BatchSession(user_id=user_id)
    while len(BATCHES) > 200:
        BATCHES.pop(next(iter(BATCHES)))
    await state.set_state(Batch.collect)
    await message.answer(
        "📦 <b>Пакетный режим</b>\n\n"
        f"Присылай аудиофайлы (mp3, wav, flac, ogg, m4a), до {BATCH_MAX} штук, каждый до 20 МБ. "
        "Потом нажми «Готово», задашь общие теги, обложку и параметры.\n\n"
        "Всё приводится к mp3. Отмена: /cancel")


@dp.message(Command("batch"))
async def cmd_batch(message: Message, state: FSMContext):
    await begin_batch(message, message.from_user.id, state)


async def refresh_collect(message: Message, b: BatchSession) -> None:
    """Одно сообщение-счётчик внизу чата. Ждём паузу, чтобы не отвечать на каждый файл альбома."""
    b.version += 1
    version = b.version
    await asyncio.sleep(0.8)
    if version != b.version:
        return
    if b.ctl:
        try:
            await b.ctl.delete()
        except TelegramAPIError:
            pass
    kb = InlineKeyboardMarkup(inline_keyboard=[[
        InlineKeyboardButton(text="✅ Готово", callback_data="bt:done"),
        InlineKeyboardButton(text="❌ Отмена", callback_data="bt:cancel"),
    ]])
    b.ctl = await message.answer(
        f"📥 Принято файлов: <b>{len(b.files)}</b> из {BATCH_MAX}. Присылай ещё или жми «Готово».",
        reply_markup=kb)


@dp.message(Batch.collect, F.audio | F.document.mime_type.startswith("audio/"))
async def on_batch_file(message: Message, state: FSMContext):
    b = BATCHES.get(message.from_user.id)
    if not b:
        await state.clear()
        await message.reply("Сессия устарела, начни заново: /batch")
        return
    media = message.audio or message.document
    name = media.file_name or ""
    if len(b.files) >= BATCH_MAX:
        await message.reply(f"Максимум {BATCH_MAX} файлов за раз. Нажми «Готово».")
        return
    if media.file_size and media.file_size > MAX_TG_DOWNLOAD:
        await message.reply(f"«{html.escape(name or 'файл')}» больше 20 МБ, пропускаю.")
        return
    ext = Path(name).suffix.lower() or (".mp3" if media.mime_type == "audio/mpeg" else "")
    b.files.append({"file_id": media.file_id, "name": name, "ext": ext,
                    "title": getattr(media, "title", None) or "",
                    "artist": getattr(media, "performer", None) or ""})
    await refresh_collect(message, b)


@dp.message(Batch.collect, F.text)
async def on_batch_collect_text(message: Message):
    await message.reply("Сейчас я жду аудиофайлы. Когда пришлёшь все, нажми «Готово». Отмена: /cancel")


async def show_batch_menu(message: Message, b: BatchSession) -> None:
    await message.answer(batch_menu_text(b), reply_markup=batch_kb(b))


@dp.message(Batch.tags, F.text)
async def on_batch_tags(message: Message, state: FSMContext):
    b = BATCHES.get(message.from_user.id)
    if not b:
        await state.clear()
        await message.reply("Сессия устарела, начни заново: /batch")
        return
    tags, error = parse_batch_tags(message.text)
    if error:
        await message.reply(f"{error}\n\nФормат:\n<code>Исполнитель: Имя\nАльбом: Название\n"
                            "Жанр: Pop\nГод: 2024</code>\nМожно только часть полей. Отмена: /cancel")
        return
    for k, v in tags.items():
        setattr(b, k, v)
    await state.clear()
    await show_batch_menu(message, b)


@dp.message(Batch.cover, F.photo | F.document.mime_type.startswith("image/"))
async def on_batch_cover(message: Message, state: FSMContext):
    b = BATCHES.get(message.from_user.id)
    await state.clear()
    if not b:
        await message.reply("Сессия устарела, начни заново: /batch")
        return
    b.cover_file_id = message.photo[-1].file_id if message.photo else message.document.file_id
    await show_batch_menu(message, b)


@dp.message(Batch.cover, F.text)
async def on_batch_cover_wrong(message: Message):
    await message.reply("Пришли картинку (как фото или файлом). Отмена: /cancel")


@dp.callback_query(F.data.startswith("bt:"))
async def on_batch_cb(cb: CallbackQuery, bot: Bot, state: FSMContext):
    b = BATCHES.get(cb.from_user.id)
    action, _, value = cb.data[3:].partition(":")
    if not b:
        await cb.answer("Сессия устарела, начни заново: /batch", show_alert=True)
        return
    if b.busy:
        await cb.answer("Подожди, идёт обработка...", show_alert=True)
        return
    if action == "cancel":
        BATCHES.pop(cb.from_user.id, None)
        await state.clear()
        await cb.answer("Отменено")
        await cb.message.answer("Пакет отменён.")
        return
    if action == "done":
        if not b.files:
            await cb.answer("Сначала пришли хотя бы один файл", show_alert=True)
            return
        await state.clear()
        await cb.answer()
        await show_batch_menu(cb.message, b)
        return
    if action == "tags":
        await state.set_state(Batch.tags)
        await cb.answer()
        await cb.message.answer(
            "✏️ Пришли общие теги, по строке на поле:\n\n"
            "<code>Исполнитель: Имя\nАльбом: Название\nЖанр: Pop\nГод: 2024</code>\n\n"
            "Можно только часть полей. «-» очищает поле. Исполнитель заменит исполнителя у всех треков. "
            "Отмена: /cancel")
        return
    if action == "cover":
        await state.set_state(Batch.cover)
        await cb.answer()
        await cb.message.answer("🖼 Пришли картинку: обрежу до квадрата и вставлю во все треки.")
        return
    if action == "go":
        b.busy = True
        await cb.answer()
        try:
            await run_batch(bot, cb.message, b)
        finally:
            b.busy = False
        return
    if action == "num":
        b.number = not b.number
    elif action == "parse":
        b.parse_name = not b.parse_name
    elif action == "spd":
        b.speed = float(value)
    elif action == "br" and value in BATCH_BITRATES:
        b.bitrate = value
    elif action == "zip":
        b.as_zip = not b.as_zip
    await cb.answer()
    try:
        await cb.message.edit_text(batch_menu_text(b), reply_markup=batch_kb(b))
    except TelegramBadRequest:
        pass


async def run_batch(bot: Bot, status: Message, b: BatchSession) -> None:
    total = len(b.files) * (2 if b.speed else 1)
    done = sent = 0
    errors: list[str] = []
    built: list[tuple[Path, str, str, str]] = []     # для архива: файл, название, исполнитель, папка

    async def progress(label: str) -> None:
        try:
            await status.edit_text(f"⏳ Обрабатываю {done}/{total}: {html.escape(label)}")
        except TelegramBadRequest:
            pass

    async def build(make) -> None:
        try:
            await make(True)
        except RuntimeError:                      # мешает старая обложка файла — пробуем без неё
            await make(False)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cover = thumb = None
            if b.cover_file_id:
                raw = tmp_dir / "cover_raw"
                await bot.download(b.cover_file_id, destination=raw)
                cover, thumb = await prepare_cover(raw, tmp_dir)
            await progress("начинаю")
            for i, f in enumerate(b.files, 1):
                label = f["name"] or f"трек {i}"
                title, artist = batch_names(b, f)
                extra = batch_extra(b, i)
                src = tmp_dir / f"in{i}"
                try:
                    await bot.download(f["file_id"], destination=src)
                except Exception as e:
                    logging.exception("batch download")
                    errors.append(f"{label}: не скачался ({explain_error(e)})")
                    done += 2 if b.speed else 1
                    continue
                jobs = [(title, "", None)]
                if b.speed:
                    jobs.append((f"{title} ({speed_label(b.speed)})",
                                 "speed_up" if b.speed > 1 else "slowed", b.speed))
                for job_title, folder, spd in jobs:
                    out = tmp_dir / f"out{i}_{'fx' if spd else 'main'}.mp3"
                    try:
                        if spd:
                            s = Session(user_id=b.user_id, file_id="", ext=f["ext"], title=job_title,
                                        artist=artist, speed=spd, extra=extra)
                            await build(lambda keep: apply_effects(src, out, s, cover, keep, b.bitrate))
                        else:
                            await build(lambda keep: retag(src, out, job_title, artist,
                                                           copy=(f["ext"] == ".mp3"), cover=cover,
                                                           keep_cover=keep, bitrate=b.bitrate, extra=extra))
                        if b.as_zip:
                            built.append((out, job_title, artist, folder))
                        elif await send_mp3(status, out, job_title, artist, thumb):
                            sent += 1
                            await asyncio.sleep(0.4)     # не упираемся в лимиты Telegram
                    except Exception as e:
                        logging.exception("batch item")
                        errors.append(f"{label}{' (копия)' if spd else ''}: {explain_error(e)}")
                    done += 1
                    await progress(label)

            if b.as_zip and built:
                names: dict[str, int] = {}
                zpath = tmp_dir / "music.zip"
                with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:    # mp3 уже сжат
                    for out, t, a, folder in built:
                        base = safe_name(f"{a} - {t}" if a else t)
                        names[f"{folder}/{base}"] = names.get(f"{folder}/{base}", 0) + 1
                        n = names[f"{folder}/{base}"]
                        z.write(out, f"{folder + '/' if folder else ''}{base}{f' ({n})' if n > 1 else ''}.mp3")
                if zpath.stat().st_size <= MAX_TG_UPLOAD:
                    await status.answer_document(FSInputFile(zpath, filename="music.zip"), caption=CAPTION)
                    sent = len(built)
                else:
                    await status.answer("⚠️ Архив больше 50 МБ, отправляю файлами.")
                    for out, t, a, _ in built:
                        if await send_mp3(status, out, t, a, thumb):
                            sent += 1
                            await asyncio.sleep(0.4)
    except Exception as e:
        logging.exception("batch error")
        errors.append(explain_error(e))

    text = f"✅ Готово: отправлено <b>{sent}</b> из {total}."
    if errors:
        text += "\n\n⚠️ Не получилось:\n" + "\n".join(f"• {html.escape(x)}" for x in errors[:10])
    text += "\n\nНовый пакет: /batch"
    try:
        await status.edit_text(text)
    except TelegramAPIError:
        await status.answer(text)
    BATCHES.pop(b.user_id, None)


# =====================  ВВОД ЗНАЧЕНИЙ (скорость / теги / обложка)  =====================

@dp.message(Fx.custom_speed, F.text)
async def on_custom_speed(message: Message, state: FSMContext):
    data = await state.get_data()
    s = SESSIONS.get(data.get("sid"))
    try:
        value = float(message.text.strip().replace(",", "."))
    except ValueError:
        value = None
    if value is None or not MIN_SPEED <= value <= MAX_SPEED:
        await message.reply(f"Нужно число от {MIN_SPEED:g} до {MAX_SPEED:g}, например 0.85. "
                            "Или /cancel.")
        return
    await state.clear()
    if not s:
        await message.reply("Сессия устарела, пришли файл заново.")
        return
    s.speed = value
    await message.answer(menu_text(s), reply_markup=effects_kb(data["sid"], s))


@dp.message(Fx.tags, F.text)
async def on_tags_input(message: Message, state: FSMContext):
    data = await state.get_data()
    s = SESSIONS.get(data.get("sid"))
    await state.clear()
    if not s:
        await message.reply("Сессия устарела, пришли файл заново.")
        return
    s.artist, s.title = parse_artist_title(message.text, default_artist=s.artist)
    s.tags_changed = True
    await message.answer(menu_text(s), reply_markup=effects_kb(data["sid"], s))


@dp.message(Fx.cover, F.photo | F.document.mime_type.startswith("image/"))
async def on_cover_input(message: Message, state: FSMContext):
    data = await state.get_data()
    s = SESSIONS.get(data.get("sid"))
    await state.clear()
    if not s:
        await message.reply("Сессия устарела, пришли файл заново.")
        return
    s.cover_file_id = message.photo[-1].file_id if message.photo else message.document.file_id
    s.tags_changed = True
    await message.answer(menu_text(s), reply_markup=effects_kb(data["sid"], s))


@dp.message(Fx.cover, F.text)
async def on_cover_wrong(message: Message):
    await message.reply("Пришли картинку (как фото или файлом). Отмена: /cancel")


# =====================  АВТООПРЕДЕЛЕНИЕ ТИПА СООБЩЕНИЯ  =====================

# аудиофайл -> эффекты, теги, обложка
@dp.message(F.audio | F.document.mime_type.startswith("audio/"))
async def on_audio_file(message: Message, state: FSMContext):
    await state.clear()
    media = message.audio or message.document
    if media.file_size and media.file_size > MAX_TG_DOWNLOAD:
        await message.reply("Файл больше 20 МБ, Telegram не даёт мне его скачать.")
        return

    file_name = media.file_name or ""
    ext = Path(file_name).suffix.lower() or (".mp3" if media.mime_type == "audio/mpeg" else "")
    title = getattr(media, "title", None)
    artist = getattr(media, "performer", None)
    if not title:
        artist_guess, title = parse_artist_title(Path(file_name).stem or "Track")
        artist = artist or artist_guess
    sid = new_session(user_id=message.from_user.id, file_id=media.file_id, ext=ext,
                      title=title, artist=artist or "")
    LAST_SESSION[message.from_user.id] = sid
    s = SESSIONS[sid]
    await message.reply(menu_text(s), reply_markup=effects_kb(sid, s))


# картинка после аудио: подпись = теги, картинка = обложка. Сразу присылает готовый трек
@dp.message(F.photo | F.document.mime_type.startswith("image/"))
async def on_quick_tag(message: Message, bot: Bot):
    sid = LAST_SESSION.get(message.from_user.id)
    s = SESSIONS.get(sid) if sid else None
    if not s:
        await message.reply("Сначала пришли аудиофайл, а потом картинку с подписью "
                            "<code>Исполнитель - Название</code>.")
        return
    s.cover_file_id = message.photo[-1].file_id if message.photo else message.document.file_id
    s.tags_changed = True
    caption = (message.caption or "").strip()
    if not caption:                       # только обложка: показываем меню, можно добавить эффекты
        await message.reply(menu_text(s), reply_markup=effects_kb(sid, s))
        return
    s.artist, s.title = parse_artist_title(caption.splitlines()[0], default_artist=s.artist)
    status = await message.reply("🏷 Применяю теги и обложку...")
    await render(bot, status, sid, s)


# гс / видео / кружок -> поиск песни
@dp.message(F.voice | F.video | F.video_note)
async def on_media_recognize(message: Message, bot: Bot, state: FSMContext):
    await state.clear()
    media = message.voice or message.video or message.video_note
    if media.file_size and media.file_size > MAX_TG_DOWNLOAD:
        await message.reply("Файл больше 20 МБ, Telegram не даёт мне его скачать. Пришли покороче.")
        return
    status = await message.reply("🎧 Слушаю...")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "input"
            await bot.download(media.file_id, destination=src)
            track = await find_track(src)
    except Exception:
        logging.exception("media error")
        await status.edit_text("⚠️ Не получилось обработать файл.")
        return
    key = new_card({"kind": "tg", "file_id": media.file_id, "info": {}, "source": None})
    await show_card_result(message, status, False, key, track)


# текст: ссылка -> видео + поиск песни, иначе поиск по названию (сразу присылает аудио)
@dp.message(F.text)
async def on_text(message: Message):
    text = message.text.strip()
    url_match = URL_RE.search(text)
    if url_match:
        await handle_link(message, url_match.group(0))
        return

    status = await message.reply("🔎 Ищу...")
    # Groq исправляет опечатки/транслит; обычный запрос тоже ищем, чтобы не потерять точное совпадение
    norm = await groq_normalize_query(text)
    artist, title = norm if norm else ("", "")
    query = f"{artist} - {title}".strip(" -") if norm else text
    entries = await bg(_search, query, 5, artist, title, (text,) if norm else ())
    if not entries:
        await status.edit_text("😕 Ничего не нашёл.")
        return
    await status.edit_text("⬇️ Нашёл, скачиваю аудио...")
    used = None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            mp3, info, used = await bg(_download_best, entries, tmp)
            t_title, t_artist = guess_tags(info)
            await finalize_and_send(message, tmp, mp3, t_title, t_artist, info.get("thumbnail"))
        await status.delete()
    except Exception as e:
        logging.exception("search download error")
        await status.edit_text(f"⚠️ Не получилось скачать аудио: {html.escape(explain_error(e))}")
    await send_alternatives(message, entries, used)


# =====================  КНОПКИ: скачать трек / эффекты  =====================

@dp.callback_query(F.data.startswith("dl:"))
async def on_download(cb: CallbackQuery):
    url = RESULTS.get(cb.data.split(":", 1)[1])
    if not url:
        await cb.answer("Результат устарел, повтори поиск", show_alert=True)
        return
    await cb.answer("Скачиваю...")
    status = await cb.message.answer("⬇️ Скачиваю аудио...")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            mp3, info = await bg(_download_mp3, url, tmp)
            title, artist = guess_tags(info)
            await finalize_and_send(cb.message, tmp, mp3, title, artist, info.get("thumbnail"))
        await status.delete()
    except Exception as e:
        logging.exception("download error")
        await status.edit_text(f"⚠️ Не получилось скачать: {html.escape(explain_error(e))}")


async def refresh_menu(cb: CallbackQuery, sid: str, s: Session) -> None:
    try:
        await cb.message.edit_text(menu_text(s), reply_markup=effects_kb(sid, s))
    except TelegramBadRequest:
        pass  # "message is not modified"


@dp.callback_query(F.data.startswith("fx:"))
async def on_fx(cb: CallbackQuery, bot: Bot, state: FSMContext):
    _, sid, action, *rest = cb.data.split(":")
    s = SESSIONS.get(sid)
    if not s:
        await cb.answer("Сессия устарела, пришли файл заново", show_alert=True)
        return
    if cb.from_user.id != s.user_id:
        await cb.answer("Это не твой трек 🙂", show_alert=True)
        return

    if action == "spd":
        s.speed = float(rest[0])
        await refresh_menu(cb, sid, s)
    elif action == "rev":
        s.reverb = not s.reverb
        await refresh_menu(cb, sid, s)
    elif action == "8d":
        s.eightd = not s.eightd
        await refresh_menu(cb, sid, s)
    elif action == "custom":
        await state.set_state(Fx.custom_speed)
        await state.update_data(sid=sid)
        await cb.message.answer(f"Напиши скорость числом от {MIN_SPEED:g} до {MAX_SPEED:g}, "
                                "например 0.85 или 1.3")
    elif action == "tags":
        await state.set_state(Fx.tags)
        await state.update_data(sid=sid)
        await cb.message.answer(
            "Напиши новые теги в формате:\n<code>Исполнитель - Название</code>\n\n"
            f"Сейчас: {html.escape(s.artist or '—')} - {html.escape(s.title)}\n"
            "Если напишешь только название, исполнитель останется прежним.")
    elif action == "cover":
        await state.set_state(Fx.cover)
        await state.update_data(sid=sid)
        await cb.message.answer("🖼 Пришли картинку для обложки (фото или файл-изображение). "
                                "Я обрежу её до квадрата и вставлю в трек.")
    elif action == "go":
        if not s.has_effects and not s.tags_changed:
            await cb.answer("Выбери эффект или измени теги / обложку", show_alert=True)
            return
        await cb.answer()
        await render(bot, cb.message, sid, s)
        return
    await cb.answer()


async def build_audio(src: Path, out: Path, s: Session, cover: Path | None) -> None:
    """Эффекты и/или теги и обложка. Если старая обложка файла мешает, пробует без неё."""
    async def build(keep: bool) -> None:
        if s.has_effects:
            await apply_effects(src, out, s, cover, keep)
        else:                                       # только теги и обложка
            await retag(src, out, s.title, s.artist, copy=(s.ext == ".mp3"),
                        cover=cover, keep_cover=keep)
    try:
        await build(True)
    except RuntimeError:
        await build(False)


async def render(bot: Bot, status: Message, sid: str, s: Session) -> None:
    """Собирает трек с эффектами, тегами и обложкой. status — сообщение с прогрессом."""
    await status.edit_text("⏳ Обрабатываю, это может занять до минуты...")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "input"
            await bot.download(s.file_id, destination=src)
            cover = thumb = None
            if s.cover_file_id:
                raw = tmp_dir / "cover_raw"
                await bot.download(s.cover_file_id, destination=raw)
                cover, thumb = await prepare_cover(raw, tmp_dir)
            out = tmp_dir / "result.mp3"

            await build_audio(src, out, s, cover)
            ok = await send_mp3(status, out, s.title, s.artist, thumb)
        if ok:
            await status.edit_text("✅ Готово! Можешь выбрать другие эффекты:\n\n" + menu_text(s),
                                   reply_markup=effects_kb(sid, s))
        else:
            await status.edit_text(menu_text(s), reply_markup=effects_kb(sid, s))
    except Exception:
        logging.exception("render error")
        await status.edit_text("⚠️ Не получилось обработать файл. Попробуй другой.",
                               reply_markup=effects_kb(sid, s))


# =====================  ЗАПУСК  =====================

# =====================  API ДЛЯ MINI APP  =====================

MAX_UPLOAD = 40 * 1024 * 1024
JOBS: dict[str, dict] = {}
ACTIVE_USERS: set[int] = set()
BG_TASKS: set = set()


class ChatTarget:
    """Как Message, но отправляет в чат по id (для задач из Mini App)."""
    def __init__(self, bot: Bot, chat_id: int):
        self.bot, self.chat_id = bot, chat_id

    async def answer(self, text: str, **kw):
        return await self.bot.send_message(self.chat_id, text, **kw)

    async def answer_audio(self, audio, **kw):
        return await self.bot.send_audio(self.chat_id, audio, **kw)


def check_init_data(init_data: str) -> dict | None:
    """Проверяет подпись Telegram (initData) и возвращает пользователя."""
    try:
        parsed = dict(parse_qsl(init_data, keep_blank_values=True))
        received = parsed.pop("hash", "")
        check = "\n".join(f"{k}={v}" for k, v in sorted(parsed.items()))
        secret = hmac.new(b"WebAppData", TOKEN.encode(), hashlib.sha256).digest()
        calc = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
        if not received or not hmac.compare_digest(calc, received):
            return None
        if time.time() - int(parsed.get("auth_date", 0)) > 24 * 3600:
            return None
        return json.loads(parsed["user"])
    except Exception:
        return None


def auth(request: web.Request) -> dict:
    user = check_init_data(request.headers.get("X-Init-Data", ""))
    if not user:
        raise web.HTTPUnauthorized(text=json.dumps({"error": "Открой Mini App из бота в Telegram"}),
                                   content_type="application/json")
    return user


def err(message: str, status: int = 400) -> web.Response:
    return web.json_response({"error": message}, status=status)


async def read_form(request: web.Request, tmp: Path) -> dict:
    """Читает multipart: файлы сохраняет в tmp (имя файла = имя поля), остальное в строки."""
    form: dict = {}
    total = 0
    reader = await request.multipart()
    async for part in reader:
        if not part.name:
            continue
        if part.filename:
            path = tmp / part.name
            with open(path, "wb") as f:
                while chunk := await part.read_chunk(256 * 1024):
                    total += len(chunk)
                    if total > MAX_UPLOAD:
                        raise web.HTTPRequestEntityTooLarge(max_size=MAX_UPLOAD, actual_size=total)
                    f.write(chunk)
            form[part.name] = path
            form[f"{part.name}_name"] = part.filename
            form[f"{part.name}_type"] = part.headers.get("Content-Type", "")
        else:
            form[part.name] = (await part.text()).strip()
    return form


async def prepare_request(request: web.Request) -> tuple[dict, Path, dict]:
    """Проверяет пользователя и читает форму. Папку tmp потом удаляет задача."""
    user = auth(request)
    tmp = Path(tempfile.mkdtemp())
    try:
        return user, tmp, await read_form(request, tmp)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def start_job(user_id: int, tmp: Path | None, make_coro) -> web.Response:
    """Запускает долгую задачу в фоне. Клиент опрашивает /api/job/<id>."""
    if user_id in ACTIVE_USERS:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
        return err("Подожди, предыдущая задача ещё выполняется", 429)
    ACTIVE_USERS.add(user_id)
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"status": "running"}
    while len(JOBS) > 200:
        JOBS.pop(next(iter(JOBS)))

    async def runner():
        try:
            JOBS[jid] = {"status": "done", **((await make_coro()) or {})}
        except Exception as e:
            logging.exception("job failed")
            JOBS[jid] = {"status": "error", "error": explain_error(e)}
        finally:
            ACTIVE_USERS.discard(user_id)
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    task = asyncio.create_task(runner())
    BG_TASKS.add(task)
    task.add_done_callback(BG_TASKS.discard)
    return web.json_response({"job": jid})


async def send_found(target: ChatTarget, tmp: Path, track: dict) -> dict:
    title, artist = track.get("title", "Track"), track.get("subtitle", "")
    images = track.get("images") or {}
    entries = await bg(_search, f"{artist} - {title}".strip(" -"), 5, artist, title,
                       (f"{artist} {title} official audio",))
    if not entries:
        raise RuntimeError("не нашёл аудио в интернете")
    mp3, info, _ = await bg(_download_best, entries, str(tmp))
    await finalize_and_send(target, str(tmp), mp3, title, artist,
                            images.get("coverarthq") or images.get("coverart") or info.get("thumbnail"))
    return {"title": title, "artist": artist}


async def api_me(request: web.Request) -> web.Response:
    user = auth(request)
    return web.json_response({"admin": is_admin(user["id"]), "subscribed": True})


async def api_job(request: web.Request) -> web.Response:
    auth(request)
    return web.json_response(JOBS.get(request.match_info["jid"], {"error": "Задача не найдена"}))


async def api_search(request: web.Request) -> web.Response:
    auth(request)
    query = ((await request.json()).get("query") or "").strip()
    if not query:
        return err("Введи название песни")
    entries = await bg(_search, query)
    return web.json_response({"results": [
        {"key": remember(e), "title": e.get("title") or "без названия",
         "src": e["_src"], "duration": e.get("duration")} for e in entries]})


async def api_download(request: web.Request) -> web.Response:
    user = auth(request)
    url = RESULTS.get((await request.json()).get("key"))
    if not url:
        return err("Результат устарел, повтори поиск", 404)
    tmp = Path(tempfile.mkdtemp())
    target = ChatTarget(request.app["bot"], user["id"])

    async def work():
        mp3, info = await bg(_download_mp3, url, str(tmp))
        title, artist = guess_tags(info)
        await finalize_and_send(target, str(tmp), mp3, title, artist, info.get("thumbnail"))
        return {"title": title, "artist": artist}
    return start_job(user["id"], tmp, work)


async def api_find(request: web.Request) -> web.Response:
    user, tmp, form = await prepare_request(request)
    link = form.get("url", "")
    if not link and "media" not in form:
        shutil.rmtree(tmp, ignore_errors=True)
        return err("Вставь ссылку или загрузи файл")
    target = ChatTarget(request.app["bot"], user["id"])

    async def work():
        path = await bg(_download_from_url, link, str(tmp)) if link else form["media"]
        track = await find_track(path)
        if not track:
            raise RuntimeError("не удалось узнать песню")
        return await send_found(target, tmp, track)
    return start_job(user["id"], tmp, work)


async def api_remix(request: web.Request) -> web.Response:
    user, tmp, form = await prepare_request(request)
    if "audio" not in form:
        shutil.rmtree(tmp, ignore_errors=True)
        return err("Загрузи аудиофайл")
    try:
        speed = min(max(float(form.get("speed", "1").replace(",", ".")), MIN_SPEED), MAX_SPEED)
    except ValueError:
        speed = 1.0
    file_name = form.get("audio_name", "")
    name_artist, name_title = parse_artist_title(Path(file_name).stem or "Track")
    s = Session(user_id=user["id"], file_id="", ext=Path(file_name).suffix.lower(),
                title=form.get("title") or name_title, artist=form.get("artist") or name_artist,
                speed=speed, reverb=form.get("reverb") == "1", eightd=form.get("eightd") == "1",
                tags_changed=True)
    target = ChatTarget(request.app["bot"], user["id"])

    async def work():
        cover = thumb = None
        if "cover" in form:
            cover, thumb = await prepare_cover(form["cover"], tmp)
        out = tmp / "result.mp3"
        await build_audio(form["audio"], out, s, cover)
        if not await send_mp3(target, out, s.title, s.artist, thumb):
            raise RuntimeError("файл больше 50 МБ")
        return {"title": s.title, "artist": s.artist}
    return start_job(user["id"], tmp, work)


async def api_circle(request: web.Request) -> web.Response:
    user, tmp, form = await prepare_request(request)
    if "video" not in form:
        shutil.rmtree(tmp, ignore_errors=True)
        return err("Загрузи видео")
    bot: Bot = request.app["bot"]

    async def work():
        out = tmp / "circle.mp4"
        await make_circle(form["video"], out)
        await bot.send_video_note(user["id"], FSInputFile(out), length=640)
        return {"title": "кружок"}
    return start_job(user["id"], tmp, work)


async def api_post(request: web.Request) -> web.Response:
    user, tmp, form = await prepare_request(request)
    problem = post_ready(user["id"])
    rows = parse_buttons(form["buttons"]) if form.get("buttons") else None
    text = form.get("text", "")
    if problem or (form.get("buttons") and not rows) or (not text and "media" not in form):
        shutil.rmtree(tmp, ignore_errors=True)
        if problem:
            return err(problem, 403)
        if form.get("buttons") and not rows:
            return err("Не разобрал кнопки. Формат строки: Текст - https://ссылка")
        return err("Добавь текст или файл")
    bot: Bot = request.app["bot"]
    kb = rows_to_kb(rows)

    async def work():
        if not CHANNEL_ID:
            raise RuntimeError("CHANNEL_ID не задан")
        if "media" in form:
            f = FSInputFile(form["media"], filename=form.get("media_name"))
            kind = form.get("media_type", "")
            send = (bot.send_photo if kind.startswith("image/") else
                    bot.send_video if kind.startswith("video/") else
                    bot.send_audio if kind.startswith("audio/") else bot.send_document)
            await send(CHANNEL_ID, f, caption=text or None, reply_markup=kb)
        else:
            await bot.send_message(CHANNEL_ID, text, reply_markup=kb)
        return {"title": "пост опубликован"}
    return start_job(user["id"], tmp, work)


async def webapp_page(request: web.Request) -> web.Response:
    page = WEBAPP_FILE.read_text(encoding="utf-8")
    values = {
        "SPEEDUP": SPEEDUP_URL, "TIPOKE": TIPOKE_URL,
        "DONATIONALERTS": DONATE_ALERTS_URL, "YOOMONEY": YOOMONEY_URL, "CRYPTO": CRYPTO_ADDRESS,
    }
    for key, value in values.items():
        page = page.replace(f"__{key}__", html.escape(value, quote=True))
    return web.Response(text=page, content_type="text/html")


async def start_health_server(bot: Bot) -> None:
    """Если Render задал PORT (Web Service) — поднимаем мини-сервер для health check."""
    port = os.getenv("PORT")
    if not port:
        return
    app = web.Application()
    app["bot"] = bot
    app.router.add_get("/", lambda request: web.Response(text="ok"))
    app.router.add_get("/app", webapp_page)
    app.router.add_get("/api/me", api_me)
    app.router.add_get("/api/job/{jid}", api_job)
    app.router.add_post("/api/search", api_search)
    app.router.add_post("/api/download", api_download)
    app.router.add_post("/api/find", api_find)
    app.router.add_post("/api/remix", api_remix)
    app.router.add_post("/api/circle", api_circle)
    app.router.add_post("/api/post", api_post)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", int(port)).start()


BASE_COMMANDS = [
    BotCommand(command="start", description="Меню функций"),
    BotCommand(command="batch", description="Пакет треков: теги, обложка, mp3"),
    BotCommand(command="circle", description="Видео в кружок"),
    BotCommand(command="donate", description="Поддержать Stars"),
    BotCommand(command="mybots", description="Мои боты"),
    BotCommand(command="cancel", description="Отменить действие"),
]
ADMIN_COMMANDS = [
    BotCommand(command="admin", description="Админ-панель"),
    BotCommand(command="post", description="Пост в канал"),
]


async def main():
    global NET
    # таймаут по умолчанию (60 с) мал для отправки аудио и видео — из-за него трек «не скачивался»
    bot = Bot(TOKEN, session=AiohttpSession(timeout=300),
              default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    NET = Network(dp, bot, DATA_DIR, BASE_COMMANDS)      # клоны получают команды без админских
    await bot.set_my_commands(BASE_COMMANDS + ADMIN_COMMANDS)
    await start_health_server(bot)

    async def on_startup() -> None:
        await NET.start_all()          # поднимаем подключённые боты-клоны

    async def on_shutdown() -> None:
        await NET.shutdown()

    dp.startup.register(on_startup)
    dp.shutdown.register(on_shutdown)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
