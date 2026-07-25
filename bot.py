
import os
import re
import time
import asyncio
import logging
import shutil
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import aiohttp
from dotenv import load_dotenv
import yt_dlp

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)
from telegram.constants import ParseMode, ChatAction
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    CallbackQueryHandler,
    MessageHandler,
    ContextTypes,
    filters,
)
from telegram.error import TelegramError, TimedOut, NetworkError

# =====================================================================
# CONFIGURATION
# =====================================================================

load_dotenv()  # Load BOT_TOKEN from a local .env file

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()

# Render (and similar free hosting platforms) only allow *Web Services*
# on the free tier, and a Web Service must bind to a port so Render's
# health check passes. This env var is automatically set by Render;
# it will be absent when running locally in Pydroid 3, in which case
# the keep-alive server below simply never starts.
PORT = os.getenv("PORT")

# Folder where media is temporarily downloaded before being sent
DOWNLOAD_DIR = Path("downloads")
DOWNLOAD_DIR.mkdir(exist_ok=True)

# Telegram bot API upload limit for standard (non-local) servers, in bytes
MAX_UPLOAD_SIZE = 50 * 1024 * 1024  # 50 MB

# How often (in seconds) the progress message is allowed to be edited.
# Telegram rate-limits message edits, so we throttle updates.
PROGRESS_EDIT_INTERVAL = 3

# Many "Lite" app share links (Facebook Lite, TikTok Lite, mobile
# Instagram) get blocked or served a stripped-down page when requests
# arrive without a normal desktop browser User-Agent. Sending one makes
# extraction far more reliable.
DESKTOP_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# Optional cookies file (Netscape format, exported from a logged-in
# browser session) placed next to bot.py. Instagram and Facebook
# increasingly require a logged-in session to view Reels/videos, even
# ones that are technically public. If this file exists it is used
# automatically; if not, the bot just proceeds without it (some public
# content will still work fine without cookies).
COOKIES_FILE = Path("cookies.txt")

# Logging setup
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
# Silence overly chatty libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("MediaDownloaderBot")


# =====================================================================
# PLATFORM DETECTION
# =====================================================================

# Regex patterns used to recognize which platform a link belongs to.
# These are used only for display purposes ("Detected: YouTube" etc.)
# yt-dlp itself decides internally whether it can actually extract media.
PLATFORM_PATTERNS = {
    "YouTube": re.compile(r"(youtube\.com|youtu\.be)", re.IGNORECASE),
    # Instagram share links are the same domain regardless of the app
    # (regular or Lite), so a single pattern covers both.
    "Instagram": re.compile(r"instagram\.com", re.IGNORECASE),
    # Facebook Lite / mobile shares commonly use m., mbasic., web., or
    # the fb.watch short-link domain instead of plain facebook.com.
    "Facebook": re.compile(
        r"((m|mbasic|web|touch|beta)\.facebook\.com|facebook\.com|fb\.watch)",
        re.IGNORECASE,
    ),
    # TikTok Lite shares are frequently shortened links on vm./vt./m.
    # subdomains rather than the full www.tiktok.com URL.
    "TikTok": re.compile(r"((vm|vt|m)\.tiktok\.com|tiktok\.com)", re.IGNORECASE),
    "X (Twitter)": re.compile(r"(twitter\.com|x\.com)", re.IGNORECASE),
    "Threads": re.compile(r"threads\.net", re.IGNORECASE),
    "Likee": re.compile(r"likee\.(video|com)", re.IGNORECASE),
    "Snapchat": re.compile(r"snapchat\.com", re.IGNORECASE),
    "WhatsApp": re.compile(r"whatsapp\.(com|net)", re.IGNORECASE),
}

# Short/redirect-style link domains that need to be resolved to their
# final canonical URL before being handed to yt-dlp. "Lite" versions of
# apps (Facebook Lite, TikTok Lite) frequently generate share links on
# these shortened domains, and yt-dlp's extractors sometimes expect the
# fully-resolved URL rather than the short one.
REDIRECT_DOMAINS = re.compile(
    r"(vm\.tiktok\.com|vt\.tiktok\.com|fb\.watch|mbasic\.facebook\.com)",
    re.IGNORECASE,
)

# A generic URL matcher used to pull the first link out of any message
URL_REGEX = re.compile(r"(https?://[^\s]+)", re.IGNORECASE)

# File extensions considered "direct media" for the raw-download fallback
DIRECT_MEDIA_EXTENSIONS = (
    ".mp4", ".mov", ".mkv", ".webm", ".3gp",
    ".jpg", ".jpeg", ".png", ".gif", ".webp",
    ".mp3", ".m4a", ".ogg", ".pdf",
)


def detect_platform(url: str) -> str:
    """Return a human-readable platform name detected from the URL."""
    for name, pattern in PLATFORM_PATTERNS.items():
        if pattern.search(url):
            return name
    return "Direct Link"


def extract_url(text: str) -> str | None:
    """Pull the first http(s) URL out of a block of text, if any."""
    if not text:
        return None
    match = URL_REGEX.search(text)
    return match.group(1) if match else None


async def resolve_redirect(url: str) -> str:
    """
    Follow short/redirect links (e.g. vm.tiktok.com, fb.watch,
    mbasic.facebook.com) to their final canonical URL.

    "Lite" apps (Facebook Lite, TikTok Lite) very often generate these
    shortened share links, and some extractors fail on the short form
    even though they work fine once the link is resolved. If anything
    goes wrong here we simply fall back to the original URL so the
    download attempt can still proceed.
    """
    if not REDIRECT_DOMAINS.search(url):
        return url

    headers = {"User-Agent": DESKTOP_USER_AGENT}
    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:
            async with session.get(url, allow_redirects=True) as resp:
                final_url = str(resp.url)
                if final_url:
                    logger.info("Resolved redirect link %s -> %s", url, final_url)
                    return final_url
    except Exception as exc:
        logger.info("Could not resolve redirect for %s (%s); using original URL", url, exc)

    return url


# =====================================================================
# PROGRESS TRACKING
# =====================================================================

class ProgressState:
    """
    Small thread-safe-ish container used to pass download progress
    from yt-dlp's synchronous progress_hook (which runs in a worker
    thread) to the async task that periodically edits the Telegram
    status message.
    """

    def __init__(self):
        self.percent: float = 0.0
        self.status: str = "starting"  # starting | downloading | finished | error
        self.speed: str = ""
        self.eta: str = ""
        self.filename: str = ""

    def update_from_ytdlp(self, d: dict) -> None:
        """Called synchronously by yt-dlp on its download thread."""
        status = d.get("status")
        if status == "downloading":
            self.status = "downloading"
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            downloaded = d.get("downloaded_bytes", 0)
            if total:
                self.percent = downloaded / total * 100
            self.speed = d.get("_speed_str", "").strip()
            self.eta = d.get("_eta_str", "").strip()
        elif status == "finished":
            self.status = "finished"
            self.percent = 100.0
            self.filename = d.get("filename", "")
        elif status == "error":
            self.status = "error"


def make_progress_bar(percent: float, width: int = 18) -> str:
    """Render a simple text-based progress bar."""
    percent = max(0.0, min(100.0, percent))
    filled = int(width * percent / 100)
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {percent:5.1f}%"


async def progress_updater(
    message,
    state: ProgressState,
    platform: str,
    stop_event: asyncio.Event,
) -> None:
    """
    Background task that periodically edits the status message with
    the latest download progress until `stop_event` is set.
    """
    last_text = ""
    while not stop_event.is_set():
        try:
            if state.status == "downloading":
                text = (
                    f"⬇️ *Downloading from {platform}*\n\n"
                    f"`{make_progress_bar(state.percent)}`\n"
                    f"Speed: `{state.speed or 'N/A'}`  |  ETA: `{state.eta or 'N/A'}`"
                )
            elif state.status == "finished":
                text = f"✅ *Download complete!* Preparing to upload...\n\n`{make_progress_bar(100)}`"
            else:
                text = f"🔄 *Fetching info from {platform}...*"

            if text != last_text:
                await message.edit_text(text, parse_mode=ParseMode.MARKDOWN)
                last_text = text
        except TelegramError:
            # Ignore "message not modified" and transient edit failures
            pass
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Progress updater non-fatal error: %s", exc)

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=PROGRESS_EDIT_INTERVAL)
        except asyncio.TimeoutError:
            continue


# =====================================================================
# DOWNLOAD LOGIC
# =====================================================================

def _run_ytdlp_download(url: str, out_dir: Path, state: ProgressState) -> Path:
    """
    Blocking function that performs the actual yt-dlp download.
    Must be executed inside a worker thread via asyncio.to_thread().
    Returns the path to the downloaded file.
    """
    output_template = str(out_dir / "%(title).80s.%(ext)s")

    def hook(d):
        state.update_from_ytdlp(d)

    ydl_opts = {
        # Prefer the best pre-merged (single file) quality so no ffmpeg
        # merge step is required -- important for Pydroid 3 compatibility,
        # since ffmpeg is often unavailable on Android/Termux-like setups.
        "format": "best[ext=mp4]/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [hook],
        "restrictfilenames": True,
        "retries": 5,
        "socket_timeout": 30,
        # A normal desktop User-Agent avoids the stripped-down / blocked
        # responses that "Lite" app share links (Facebook Lite, TikTok
        # Lite, mobile Instagram) sometimes trigger.
        "http_headers": {"User-Agent": DESKTOP_USER_AGENT},
        # Some Facebook/TikTok links redirect through their mobile site;
        # make sure yt-dlp follows those redirects itself as well.
        "extractor_retries": 3,
    }

    # If the user has provided a browser-exported cookies.txt, use it.
    # This is often required for Instagram/Facebook Reels that Meta has
    # started gating behind a logged-in session, even when the content
    # itself is technically public.
    if COOKIES_FILE.exists():
        ydl_opts["cookiefile"] = str(COOKIES_FILE)

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        # extract_info can return a playlist-like dict even with noplaylist
        # in edge cases (e.g. single-video "playlists"); handle both.
        if "entries" in info and info["entries"]:
            info = info["entries"][0]
        filename = ydl.prepare_filename(info)
        return Path(filename)


async def download_via_ytdlp(url: str, out_dir: Path, state: ProgressState) -> Path:
    """Async wrapper that runs the blocking yt-dlp download in a thread."""
    return await asyncio.to_thread(_run_ytdlp_download, url, out_dir, state)


async def download_direct_link(url: str, out_dir: Path, state: ProgressState) -> Path:
    """
    Fallback downloader for plain direct media links (used for WhatsApp
    media links, public Snapchat CDN links, or any raw file URL that
    yt-dlp does not recognize as a supported site).
    """
    state.status = "downloading"

    # Derive a reasonably sensible filename from the URL
    name_guess = url.split("?")[0].rstrip("/").split("/")[-1] or "file"
    if "." not in name_guess:
        name_guess += ".bin"
    dest_path = out_dir / name_guess

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=60)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0

            with open(dest_path, "wb") as f:
                async for chunk in resp.content.iter_chunked(1024 * 256):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        state.percent = downloaded / total * 100

    state.status = "finished"
    state.percent = 100.0
    return dest_path


async def is_direct_media_url(url: str) -> bool:
    """Heuristic check: does this URL point straight at a media file?"""
    lowered = url.split("?")[0].lower()
    if lowered.endswith(DIRECT_MEDIA_EXTENSIONS):
        return True
    # Try a lightweight HEAD request to inspect the content type
    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.head(url, allow_redirects=True) as resp:
                content_type = resp.headers.get("Content-Type", "")
                return content_type.startswith(("video/", "image/", "audio/"))
    except Exception:
        return False


async def download_media(url: str, out_dir: Path, state: ProgressState) -> Path:
    """
    Master download dispatcher.
    Tries yt-dlp first (covers YouTube, Instagram, Facebook, TikTok,
    X/Twitter, Threads, Likee, Snapchat public posts). Falls back to a
    plain HTTP downloader for direct file links (e.g. WhatsApp media
    links, raw CDN URLs).
    """
    # "Lite" apps (Facebook Lite, TikTok Lite) often generate shortened
    # share links (vm.tiktok.com, fb.watch, mbasic.facebook.com). Resolve
    # those to their final URL first, since some extractors handle the
    # canonical link far more reliably than the short redirect form.
    url = await resolve_redirect(url)

    try:
        return await download_via_ytdlp(url, out_dir, state)
    except Exception as ytdlp_error:
        logger.info("yt-dlp could not handle URL, trying direct download: %s", ytdlp_error)
        if await is_direct_media_url(url):
            return await download_direct_link(url, out_dir, state)

        error_text = str(ytdlp_error).lower()
        if "login" in error_text or "rate-limit" in error_text or "private" in error_text:
            raise RuntimeError(
                "This content requires a logged-in session to access (common for "
                "Instagram/Facebook Reels). Add a browser-exported 'cookies.txt' "
                "file next to bot.py to enable access to this kind of link."
            ) from ytdlp_error

        # Re-raise the original, more descriptive yt-dlp error
        raise ytdlp_error


# =====================================================================
# TELEGRAM HANDLERS
# =====================================================================

WELCOME_MESSAGE = (
    "👋 *Welcome to the Universal Media Downloader Bot!*\n\n"
    "Send me a link from any of the platforms below and I'll fetch the "
    "highest quality media for you, straight into this chat. 🎬📥\n\n"
    "*Supported platforms:*\n"
    "▫️ YouTube (Videos & Shorts)\n"
    "▫️ Instagram (Reels & Posts)\n"
    "▫️ Facebook (Videos & Reels)\n"
    "▫️ TikTok\n"
    "▫️ X (Twitter)\n"
    "▫️ Threads\n"
    "▫️ Likee\n"
    "▫️ Snapchat (Public)\n"
    "▫️ WhatsApp (Direct/Public media links)\n\n"
    "Just paste a link below to get started! 🚀"
)

HELP_MESSAGE = (
    "🛠 *How to use this bot:*\n\n"
    "1️⃣ Copy a link from any supported platform.\n"
    "2️⃣ Paste it here in the chat.\n"
    "3️⃣ Wait while I download it — you'll see a live progress bar.\n"
    "4️⃣ Receive your media file right here!\n\n"
    "⚠️ *Note:* Telegram bots can only upload files up to 50MB. "
    "Larger videos may fail to send even if the download succeeds."
)


def main_keyboard() -> InlineKeyboardMarkup:
    """Build the inline keyboard shown on the welcome message."""
    buttons = [
        [
            InlineKeyboardButton("ℹ️ Help", callback_data="help"),
            InlineKeyboardButton("📋 Supported Sites", callback_data="platforms"),
        ],
    ]
    return InlineKeyboardMarkup(buttons)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /start command with a beautiful welcome message."""
    await update.message.reply_text(
        WELCOME_MESSAGE,
        parse_mode=ParseMode.MARKDOWN,
        reply_markup=main_keyboard(),
        disable_web_page_preview=True,
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle the /help command."""
    await update.message.reply_text(HELP_MESSAGE, parse_mode=ParseMode.MARKDOWN)


async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle inline keyboard button presses."""
    query = update.callback_query
    await query.answer()

    if query.data == "help":
        await query.message.reply_text(HELP_MESSAGE, parse_mode=ParseMode.MARKDOWN)
    elif query.data == "platforms":
        platforms_text = "📋 *Supported Platforms:*\n\n" + "\n".join(
            f"▫️ {name}" for name in PLATFORM_PATTERNS.keys()
        )
        await query.message.reply_text(platforms_text, parse_mode=ParseMode.MARKDOWN)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Main message handler: auto-detects a link in the incoming message
    and, if found, downloads and sends the media back to the user.
    """
    message = update.message
    if message is None or not message.text:
        return

    url = extract_url(message.text)
    if not url:
        await message.reply_text(
            "🤔 I couldn't find a valid link in your message.\n"
            "Please send a direct link from a supported platform.",
        )
        return

    platform = detect_platform(url)

    # Unique working folder per request to avoid filename collisions
    job_dir = DOWNLOAD_DIR / f"{message.chat_id}_{int(time.time() * 1000)}"
    job_dir.mkdir(parents=True, exist_ok=True)

    status_message = await message.reply_text(
        f"🔎 *Detected platform:* {platform}\n⏳ Preparing download...",
        parse_mode=ParseMode.MARKDOWN,
    )

    state = ProgressState()
    stop_event = asyncio.Event()
    updater_task = asyncio.create_task(
        progress_updater(status_message, state, platform, stop_event)
    )

    try:
        await context.bot.send_chat_action(chat_id=message.chat_id, action=ChatAction.UPLOAD_VIDEO)

        file_path = await download_media(url, job_dir, state)

        # Stop the progress updater now that the download has finished
        stop_event.set()
        await updater_task

        if not file_path.exists():
            raise FileNotFoundError("Downloaded file could not be located on disk.")

        file_size = file_path.stat().st_size
        if file_size > MAX_UPLOAD_SIZE:
            size_mb = file_size / (1024 * 1024)
            await status_message.edit_text(
                f"⚠️ *File downloaded successfully but is too large to send.*\n\n"
                f"Size: `{size_mb:.1f} MB` (Telegram bot limit is 50MB).",
                parse_mode=ParseMode.MARKDOWN,
            )
            return

        await status_message.edit_text(
            "📤 *Uploading to Telegram...*", parse_mode=ParseMode.MARKDOWN
        )

        # Decide how to send based on file extension
        ext = file_path.suffix.lower()
        with open(file_path, "rb") as media_file:
            caption = f"✅ Downloaded from *{platform}*"
            if ext in (".jpg", ".jpeg", ".png", ".webp"):
                await message.reply_photo(media_file, caption=caption, parse_mode=ParseMode.MARKDOWN)
            elif ext in (".mp3", ".m4a", ".ogg"):
                await message.reply_audio(media_file, caption=caption, parse_mode=ParseMode.MARKDOWN)
            else:
                await message.reply_video(
                    media_file, caption=caption, parse_mode=ParseMode.MARKDOWN, supports_streaming=True
                )

        await status_message.delete()

    except (TimedOut, NetworkError) as net_err:
        logger.warning("Network error while handling %s: %s", url, net_err)
        await status_message.edit_text(
            "🌐 *Network error occurred.* Please try again in a moment.",
            parse_mode=ParseMode.MARKDOWN,
        )
    except Exception as exc:
        logger.exception("Failed to process URL %s", url)
        error_text = str(exc)
        if len(error_text) > 300:
            error_text = error_text[:300] + "..."
        await status_message.edit_text(
            f"❌ *Download failed for {platform}.*\n\n`{error_text}`\n\n"
            "This may be a private/unavailable post, an unsupported link, "
            "or a temporary platform restriction.",
            parse_mode=ParseMode.MARKDOWN,
        )
    finally:
        stop_event.set()
        if not updater_task.done():
            try:
                await updater_task
            except Exception:
                pass
        # Clean up downloaded files to save storage space on the device
        shutil.rmtree(job_dir, ignore_errors=True)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Global error handler to catch anything unhandled elsewhere."""
    logger.error("Unhandled exception: %s", context.error, exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text(
                "⚠️ An unexpected error occurred. Please try again."
            )
        except Exception:
            pass


# =====================================================================
# KEEP-ALIVE WEB SERVER (for Render's free Web Service tier)
# =====================================================================
#
# Render's free plan only supports "Web Services", which must respond
# on a port for Render's health check to consider the deploy healthy.
# Our bot itself only does Telegram polling and doesn't need a port --
# so this tiny HTTP server exists purely to satisfy that requirement.
#
# It does nothing but reply "OK" to any GET request. Pair this with an
# external uptime pinger (e.g. UptimeRobot / cron-job.org) hitting the
# service URL every 5-10 minutes so Render doesn't spin it down after
# 15 minutes of inactivity.
#
# This block is inert when PORT is not set (e.g. running locally on
# Pydroid 3), so it never interferes with normal local use.

class _KeepAliveHandler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (required method name from base class)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"Bot is alive and running.")

    def log_message(self, format, *args):  # noqa: A002
        # Silence the default per-request console logging (keep-alive
        # pings would otherwise spam the log every few minutes).
        pass


def start_keep_alive_server() -> None:
    """
    Start the keep-alive HTTP server in a background daemon thread if
    a PORT has been provided by the hosting platform (Render sets this
    automatically for Web Services).
    """
    if not PORT:
        return  # Not running on Render (or similar) -- nothing to do

    def _serve():
        server = HTTPServer(("0.0.0.0", int(PORT)), _KeepAliveHandler)
        logger.info("Keep-alive web server listening on port %s", PORT)
        server.serve_forever()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()


# =====================================================================
# APPLICATION ENTRY POINT
# =====================================================================

def build_application() -> Application:
    """Construct and configure the python-telegram-bot Application."""
    if not BOT_TOKEN:
        raise RuntimeError(
            "BOT_TOKEN is missing. Create a '.env' file next to bot.py containing:\n"
            "    BOT_TOKEN=your_telegram_bot_token_here"
        )

    app = ApplicationBuilder().token(BOT_TOKEN).build()

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CallbackQueryHandler(button_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.add_error_handler(error_handler)

    return app


def main() -> None:
    """Entry point: build the bot and start polling for updates."""
    logger.info("Starting Telegram Universal Media Downloader Bot...")
    start_keep_alive_server()
    application = build_application()
    application.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


if __name__ == "__main__":
    main()
