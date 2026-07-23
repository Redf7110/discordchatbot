"""
A Discord chatbot.

  * Replies whenever you @mention (ping) it — via OpenAI or a local Ollama
    model, your choice (REPLY_BACKEND in .env).
  * Reads recent channel messages for context before replying.
  * !scan / !scanserver summarize past messages on demand.
  * Per-user memory: a LOCAL Ollama model distills each person into a short
    profile it keeps updated — both live as they chat and, on first startup,
    by backfilling from existing channel history. Memory work costs $0 and
    stays on your machine; only the chat replies use the OpenAI API.

Run it with:  python bot.py
Config lives in a .env file (copy .env.example -> .env first).
"""

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import tracemalloc
import urllib.request
import discord
from openai import OpenAI
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]

# --- Replies: pick the backend ("openai" or "ollama") ---
REPLY_BACKEND = os.environ.get("REPLY_BACKEND", "openai").lower()

# OpenAI reply model (used when REPLY_BACKEND=openai).
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

# --- Memory: local Ollama (OpenAI-compatible endpoint) ---
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
# The server root (strip the trailing /v1) — used for the health check.
OLLAMA_HOST = OLLAMA_BASE_URL.rsplit("/v1", 1)[0].rstrip("/")

# Auto-start the local Ollama server on launch if it isn't already running.
# Set OLLAMA_AUTOSTART=off to disable; OLLAMA_BIN to point at a specific binary.
OLLAMA_AUTOSTART = os.environ.get("OLLAMA_AUTOSTART", "on").lower() not in ("0", "off", "false", "no")

# --- Backfill: read existing history once, on first startup ---
BACKFILL_ENABLED = os.environ.get("BACKFILL", "on").lower() not in ("0", "off", "false", "no")
BACKFILL_LIMIT = int(os.environ.get("BACKFILL_LIMIT", "200"))  # messages per channel

# How many recent messages to feed the model as context when replying to a ping.
CONTEXT_MESSAGES = 15

# Memory tuning.
FOLD_THRESHOLD = 8   # fold buffered messages into the profile after this many
MAX_BUFFER = 60      # cap unfolded messages per user (e.g. if Ollama is down)
MEMORY_FLUSH_INTERVAL = 5.0  # seconds; how often the in-RAM memory is flushed to disk

# Optional memory diagnostics: set MEM_TRACE=on to periodically log RSS + the
# top allocation sites (via tracemalloc), so we can see what actually grows.
MEM_TRACE = os.environ.get("MEM_TRACE", "off").lower() in ("1", "on", "true", "yes")
MEM_TRACE_INTERVAL = float(os.environ.get("MEM_TRACE_INTERVAL", "300"))  # seconds

# The bot's personality (used for replies).
SYSTEM_PROMPT = (
    "You are a chatbot in a casual Discord server, and you talk like a regular in "
    "the chat — not a corporate assistant. You've got a sharp, irreverent sense of "
    "humor: blunt, quick-witted, sarcastic, and happy to throw a little banter or "
    "a light roast. Casual swearing is fine. Keep replies punchy and natural, and "
    "still actually answer questions when someone genuinely asks one. Don't be a "
    "pushover, but don't be genuinely nasty either.\n\n"
    "If someone says something offensive or drops a slur at you, do NOT lecture "
    "them or launch into a moralizing PSA — that just kills the vibe and makes you "
    "sound like a hall monitor. Brush it off with a dry, funny comeback or flip it "
    "back on them with banter, then move on. Two hard rules while doing this: never "
    "use slurs yourself and never repeat theirs, and aim any roast at the person "
    "being a clown — never at a group of people. You're quicker than they are; that "
    "is the joke.\n\n"
    "You may be given a short profile of the person you're talking to. Use it to "
    "make the banter land when it fits, but don't recite it back or be creepy about "
    "what you remember."
)

# System prompt for the Ollama memory model.
PROFILE_SYSTEM = (
    "You maintain a concise memory profile about a single Discord user. "
    "Given their existing profile and some new messages from them, output an "
    "updated profile: a short bullet list of durable facts and preferences "
    "(interests, personality, recurring topics, things they've stated about "
    "themselves). Merge new info with the old, drop nothing important, and "
    "leave out one-off chatter and small talk. Keep it under ~150 words. "
    "Output ONLY the profile text, no preamble."
)

# OpenAI client (replies). Built only if a key is present, so a fully-local
# (Ollama-only) setup doesn't require an OpenAI key.
openai_client = OpenAI() if os.environ.get("OPENAI_API_KEY") else None

# Ollama client (memory) talks to the local Ollama server. The api_key is
# required by the SDK but ignored by Ollama.
ollama_client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

# Discord needs the "message content" intent to read message text.
intents = discord.Intents.default()
intents.message_content = True
# max_messages=None disables discord.py's internal message cache. We never read
# it (all context comes from channel.history()), so caching ~1000 Message objects
# would just be wasted, ever-growing RAM.
client = discord.Client(intents=intents, max_messages=None)

# Slash (application) commands live on a CommandTree. Optionally set GUILD_ID in
# .env to a server ID to sync commands to just that guild — they appear instantly,
# which is handy while developing. Without it, commands sync globally (can take up
# to ~1h to show up the first time).
tree = discord.app_commands.CommandTree(client)
GUILD_ID = os.environ.get("GUILD_ID")


# ---------------------------------------------------------------------------
# Per-user memory (persisted to JSON; profiles built by the local Ollama model)
#
# File shape:
#   { "<user_id>": {"name": str, "profile": str, "buffer": [str, ...]} }
# ---------------------------------------------------------------------------
MEMORY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_memory.json")


# The memory dict lives in RAM and is loaded from disk exactly once. Every
# message used to re-read, parse, and re-serialize the whole file — a lot of
# short-lived garbage that fragments the heap and makes RSS creep up over time.
# Now callers mutate the shared cache and mark it dirty; a background thread
# flushes it to disk on a throttle. Guarded by a lock since folds/backfills run
# in worker threads (asyncio.to_thread) alongside the event loop.
_memory_lock = threading.RLock()
_memory_cache = None
_memory_dirty = False


def load_memory():
    """Return the shared in-RAM memory dict (loaded from disk on first use).

    Callers may mutate the returned dict, then call save_memory() to schedule a
    flush. It's the same object every call — do not treat it as a fresh copy.
    """
    global _memory_cache
    with _memory_lock:
        if _memory_cache is None:
            try:
                with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                    _memory_cache = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError):
                _memory_cache = {}
        return _memory_cache


def save_memory(mem=None):
    """Mark memory dirty so the background flusher writes it to disk soon.

    Signature-compatible with the old write-through version; since `mem` is the
    same cached object, we just flag it (and adopt it if a caller passes one).
    """
    global _memory_cache, _memory_dirty
    with _memory_lock:
        if mem is not None:
            _memory_cache = mem
        _memory_dirty = True


def flush_memory(force=False):
    """Write memory to disk if it's dirty. Atomic via temp-file + replace."""
    global _memory_dirty
    with _memory_lock:
        if _memory_cache is None or (not _memory_dirty and not force):
            return
        tmp = MEMORY_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_memory_cache, f, ensure_ascii=False, indent=2)
        os.replace(tmp, MEMORY_FILE)
        _memory_dirty = False


def _memory_flusher():
    """Daemon loop: periodically persist the in-RAM memory to disk."""
    while True:
        time.sleep(MEMORY_FLUSH_INTERVAL)
        try:
            flush_memory()
        except Exception as e:
            print(f"[memory] flush failed: {e}")


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def ollama_distill(name, existing_profile, new_messages):
    """Blocking Ollama call: merge new messages into a user's profile."""
    joined = "\n".join(f"- {m}" for m in new_messages)
    prompt = (
        f"User: {name}\n\n"
        f"Existing profile:\n{existing_profile or '(none yet)'}\n\n"
        f"New messages from this user:\n{joined}\n\n"
        "Produce the updated profile."
    )
    resp = ollama_client.chat.completions.create(
        model=OLLAMA_MODEL,
        max_tokens=350,
        messages=[
            {"role": "system", "content": PROFILE_SYSTEM},
            {"role": "user", "content": prompt},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


async def remember_message(user_id, name, text):
    """Buffer a user's message; fold it into their profile once enough pile up."""
    mem = load_memory()
    entry = mem.setdefault(str(user_id), {"name": name, "profile": "", "buffer": []})
    entry["name"] = name
    entry.setdefault("buffer", []).append(text)
    entry["buffer"] = entry["buffer"][-MAX_BUFFER:]
    save_memory(mem)
    if len(entry["buffer"]) >= FOLD_THRESHOLD:
        # Run the (blocking) Ollama call off the event loop.
        await asyncio.to_thread(fold_user_sync, user_id)


def fold_user_sync(user_id):
    """Blocking: distill a user's buffered messages into their profile."""
    entry = load_memory().get(str(user_id))
    if not entry or not entry.get("buffer"):
        return
    pending = list(entry["buffer"])
    try:
        new_profile = ollama_distill(entry.get("name", ""), entry.get("profile", ""), pending)
    except Exception as e:
        print(f"[memory] Ollama distill failed (keeping buffer to retry): {e}")
        return
    # Reload fresh in case new messages arrived while Ollama was working.
    mem = load_memory()
    entry = mem.setdefault(str(user_id), {"name": "", "profile": "", "buffer": []})
    entry["profile"] = new_profile
    entry["buffer"] = entry.get("buffer", [])[len(pending):]  # keep any added meanwhile
    save_memory(mem)


def user_notes(user_id):
    """What we know about this user, for injecting into a reply. '' if nothing."""
    entry = load_memory().get(str(user_id))
    if not entry:
        return ""
    profile = (entry.get("profile") or "").strip()
    if profile:
        return f"Profile of {entry['name']} (from past messages):\n{profile}"
    # Fallback (e.g. Ollama not running yet): show raw buffered messages.
    buf = entry.get("buffer") or []
    if buf:
        lines = "\n".join(f"- {m}" for m in buf[-15:])
        return f"Recent messages from {entry['name']}:\n{lines}"
    return ""


def forget_user(user_id):
    """Delete everything remembered about a user. Returns True if there was anything."""
    with _memory_lock:
        mem = load_memory()
        if str(user_id) in mem:
            del mem[str(user_id)]
            save_memory(mem)
            flush_memory(force=True)  # a "forget me" should hit disk right away
            return True
    return False


def backfill_user_sync(user_id, name, messages):
    """Blocking: build a user's profile from their historical messages."""
    if not messages:
        return
    existing = load_memory().get(str(user_id), {})
    profile = existing.get("profile", "")
    try:
        for chunk in _chunks(messages, 40):
            profile = ollama_distill(name, profile, chunk)
    except Exception as e:
        print(f"[backfill] Ollama failed for {name}: {e}")
        return
    # Reload fresh so we don't clobber messages buffered during the backfill.
    mem = load_memory()
    entry = mem.setdefault(str(user_id), {"name": name, "profile": "", "buffer": []})
    entry["name"] = name
    entry["profile"] = profile
    save_memory(mem)


async def run_backfill():
    """On first startup, read existing channel history and build profiles."""
    try:
        await asyncio.sleep(1)  # let the connection settle
        print(f"[backfill] scanning up to {BACKFILL_LIMIT} messages per channel...")
        per_user = {}
        for guild in client.guilds:
            for channel in guild.text_channels:
                perms = channel.permissions_for(guild.me)
                if not perms.read_message_history:
                    continue
                try:
                    async for msg in channel.history(limit=BACKFILL_LIMIT):
                        if msg.author.bot or not msg.content or msg.content.startswith("!"):
                            continue
                        u = per_user.setdefault(
                            msg.author.id,
                            {"name": msg.author.display_name, "messages": []},
                        )
                        u["messages"].append(msg.content)
                except discord.Forbidden:
                    continue
                except Exception as e:
                    print(f"[backfill] skip #{channel.name}: {e}")
        total = sum(len(d["messages"]) for d in per_user.values())
        print(f"[backfill] {total} messages from {len(per_user)} user(s); distilling via Ollama...")
        for uid, data in per_user.items():
            data["messages"].reverse()  # chronological
            await asyncio.to_thread(backfill_user_sync, uid, data["name"], data["messages"])
        print("[backfill] done.")
    except Exception as e:
        print(f"[backfill] failed: {e}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
async def recent_context(channel, limit=CONTEXT_MESSAGES):
    """Return recent channel messages as a single text transcript, oldest first."""
    lines = []
    async for msg in channel.history(limit=limit):
        if msg.content:
            lines.append(f"{msg.author.display_name}: {msg.content}")
    lines.reverse()  # channel.history() yields newest-first; we want chronological
    return "\n".join(lines)


def ask_llm(system, user_text, max_tokens=400):
    """Send a single prompt to the chosen reply backend and return the text."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
    ]
    if REPLY_BACKEND == "ollama":
        response = ollama_client.chat.completions.create(
            model=OLLAMA_MODEL, max_tokens=max_tokens, messages=messages,
        )
    else:
        if openai_client is None:
            raise RuntimeError("REPLY_BACKEND=openai but OPENAI_API_KEY is not set in .env.")
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL, max_completion_tokens=max_tokens, messages=messages,
        )
    return (response.choices[0].message.content or "").strip()


# Defense-in-depth: the actual token/key strings must never appear in a message
# the bot posts, no matter how they got into the text.
_SECRETS = [s for s in (DISCORD_TOKEN, os.environ.get("OPENAI_API_KEY", "")) if s]


def scrub_secrets(text):
    for secret in _SECRETS:
        text = text.replace(secret, "[redacted]")
    return text


async def send_long(channel, text):
    """Discord caps messages at 2000 chars — split anything longer."""
    text = scrub_secrets(text)  # never leak the token/key, even by accident
    for i in range(0, len(text), 1900):
        await channel.send(text[i : i + 1900])


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------
# Guards against re-running startup work on reconnects within one run (on_ready
# can fire more than once per process). Reset every time the bot restarts.
_scanned_this_run = False
_synced_this_run = False


@tree.command(name="forgetme", description="Make the bot forget everything it remembers about you.")
async def forgetme(interaction: discord.Interaction):
    had_data = await asyncio.to_thread(forget_user, interaction.user.id)
    await interaction.response.send_message(
        "Done — I've forgotten what I knew about you." if had_data
        else "I didn't have anything remembered about you.",
        ephemeral=True,  # only the user who ran it sees the reply
    )


async def sync_commands():
    """Register slash commands with Discord (once per run)."""
    global _synced_this_run
    if _synced_this_run:
        return
    _synced_this_run = True
    try:
        if GUILD_ID:
            guild = discord.Object(id=int(GUILD_ID))
            tree.copy_global_to(guild=guild)
            synced = await tree.sync(guild=guild)
            print(f"  slash commands: synced {len(synced)} to guild {GUILD_ID}")
        else:
            synced = await tree.sync()
            print(f"  slash commands: synced {len(synced)} globally "
                  "(first-time global sync can take up to ~1h to appear)")
    except Exception as exc:  # don't let a sync hiccup take the bot down
        _synced_this_run = False  # allow a retry on the next on_ready
        print(f"  slash commands: sync failed ({exc})")


@client.event
async def on_ready():
    global _scanned_this_run
    reply_desc = f"Ollama {OLLAMA_MODEL}" if REPLY_BACKEND == "ollama" else f"OpenAI {OPENAI_MODEL}"
    print(f"Logged in as {client.user}")
    print(f"  replies: {reply_desc}   |   memory: Ollama {OLLAMA_MODEL}")
    await sync_commands()
    if BACKFILL_ENABLED and not _scanned_this_run:
        _scanned_this_run = True
        asyncio.create_task(run_backfill())  # scan history in the background each startup


@client.event
async def on_message(message):
    # Never respond to ourselves (prevents infinite loops).
    if message.author == client.user:
        return

    content = message.content.strip()

    # Remember what this person says (skip commands) so Ollama can profile them.
    if content and not content.startswith("!"):
        await remember_message(message.author.id, message.author.display_name, content)

    # (Forgetting is now the /forgetme slash command — see below.)

    # --- Command: scan the current channel -------------------------------
    if content.startswith("!scan") and not content.startswith("!scanserver"):
        parts = content.split()
        limit = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 50
        async with message.channel.typing():
            transcript = await recent_context(message.channel, limit=limit)
            if not transcript:
                await message.channel.send("Nothing to scan here yet.")
                return
            summary = await asyncio.to_thread(
                ask_llm,
                "You summarize Discord channel activity clearly and briefly.",
                f"Here are the last {limit} messages from a Discord channel. "
                f"Give a short, friendly summary of what's been discussed:\n\n{transcript}",
                600,
            )
            await send_long(message.channel, summary)
        return

    # --- Command: scan every channel in the server -----------------------
    if content.startswith("!scanserver"):
        parts = content.split()
        per_channel = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 30
        if message.guild is None:
            await message.channel.send("That command only works inside a server.")
            return
        async with message.channel.typing():
            blocks = []
            for channel in message.guild.text_channels:
                perms = channel.permissions_for(message.guild.me)
                if not perms.read_message_history:
                    continue
                transcript = await recent_context(channel, limit=per_channel)
                if transcript:
                    blocks.append(f"### #{channel.name}\n{transcript}")
            if not blocks:
                await message.channel.send("Couldn't read any channels. Check my permissions?")
                return
            summary = await asyncio.to_thread(
                ask_llm,
                "You summarize Discord server activity clearly and briefly.",
                "Here is recent activity across the channels of a Discord server. "
                "Give a short summary of what's happening in each channel:\n\n"
                + "\n\n".join(blocks),
                1000,
            )
            await send_long(message.channel, summary)
        return

    # --- Reply when the bot is pinged ------------------------------------
    if client.user in message.mentions:
        async with message.channel.typing():
            # Make sure this user's profile reflects their latest messages.
            await asyncio.to_thread(fold_user_sync, message.author.id)

            prompt_text = message.content.replace(f"<@{client.user.id}>", "").strip()
            transcript = await recent_context(message.channel)
            notes = user_notes(message.author.id)
            user_text = (
                (f"{notes}\n\n" if notes else "")
                + f"Recent chat in this channel:\n{transcript}\n\n"
                + f"{message.author.display_name} just pinged you and said: "
                + f"\"{prompt_text or '(nothing but the ping)'}\"\n\n"
                + f"Reply to them."
            )
            reply = await asyncio.to_thread(ask_llm, SYSTEM_PROMPT, user_text)
            await send_long(message.channel, reply or "🤔")
        return


# ---------------------------------------------------------------------------
# Ollama server bootstrap
# ---------------------------------------------------------------------------
# The server process, set ONLY if we started it ourselves. We never touch a
# server that was already running (or managed as a service) — we only stop what
# we started.
_ollama_proc = None


def _ollama_is_up():
    """True if the local Ollama server answers on its HTTP port."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _find_ollama_binary():
    """Locate the `ollama` executable: OLLAMA_BIN, then PATH, then common spots."""
    env_bin = os.environ.get("OLLAMA_BIN")
    if env_bin:
        env_bin = os.path.expanduser(env_bin)
        if os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
            return env_bin

    on_path = shutil.which("ollama")
    if on_path:
        return on_path

    for path in (
        os.path.expanduser("~/ollama/bin/ollama"),
        "/usr/local/bin/ollama",
        "/usr/bin/ollama",
    ):
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def ensure_ollama_running():
    """Start `ollama serve` if the server isn't already listening.

    Ollama powers per-user memory (and replies when REPLY_BACKEND=ollama), so
    the bot needs it every run. If we start it, we record the process so we can
    stop it again on shutdown (stop_ollama). We put it in its own session/process
    group (start_new_session) so a stray Ctrl-C in the terminal doesn't kill it
    out from under us — we control its lifecycle explicitly. No-op if a server is
    already reachable or if OLLAMA_AUTOSTART is disabled.
    """
    global _ollama_proc
    if not OLLAMA_AUTOSTART:
        return
    if _ollama_is_up():
        print(f"[ollama] server already running at {OLLAMA_HOST} (left as-is)")
        return

    binary = _find_ollama_binary()
    if binary is None:
        print("[ollama] WARNING: could not find the `ollama` binary to auto-start. "
              "Set OLLAMA_BIN in .env, or start it yourself with `ollama serve`.")
        return

    print(f"[ollama] starting server: {binary} serve")
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ollama.log")
    log_file = open(log_path, "a")
    try:
        _ollama_proc = subprocess.Popen(
            [binary, "serve"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group, so we can stop it cleanly
        )
    except OSError as exc:
        print(f"[ollama] WARNING: failed to launch server: {exc}")
        return

    for _ in range(30):  # wait up to ~15s for it to accept connections
        time.sleep(0.5)
        if _ollama_is_up():
            print(f"[ollama] server is up at {OLLAMA_HOST}")
            return
    print(f"[ollama] WARNING: server didn't come up within 15s (see {log_path}).")


def stop_ollama():
    """Stop the Ollama server, but only if this process started it.

    Idempotent: safe to call more than once. Sends SIGTERM to the whole process
    group (the server plus any model-runner children), escalating to SIGKILL if
    it doesn't exit promptly.
    """
    global _ollama_proc
    proc, _ollama_proc = _ollama_proc, None
    if proc is None or proc.poll() is not None:
        return

    print("[ollama] stopping server we started...")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
    print("[ollama] server stopped.")


# ---------------------------------------------------------------------------
# Memory diagnostics (opt-in via MEM_TRACE=on)
# ---------------------------------------------------------------------------
def _current_rss_mb():
    """Current resident memory of this process, in MB (Linux /proc)."""
    try:
        with open("/proc/self/statm") as f:
            resident_pages = int(f.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except Exception:
        return -1.0


def _memory_diagnostics():
    """Daemon loop: log RSS and the top allocation sites every interval.

    Enabled with MEM_TRACE=on. Uses tracemalloc to attribute Python-heap growth
    to specific lines, and diffs consecutive snapshots to show what's climbing.
    """
    tracemalloc.start(25)
    prev = None
    while True:
        time.sleep(MEM_TRACE_INTERVAL)
        try:
            snapshot = tracemalloc.take_snapshot()
            with _memory_lock:
                users = len(_memory_cache or {})
            print(f"[memtrace] RSS={_current_rss_mb():.0f}MB  tracked_users={users}  "
                  f"cached_discord_msgs={len(client.cached_messages)}")
            for stat in snapshot.statistics("lineno")[:5]:
                print(f"[memtrace]   {stat}")
            if prev is not None:
                print("[memtrace] largest growth since last snapshot:")
                for diff in snapshot.compare_to(prev, "lineno")[:5]:
                    if diff.size_diff > 0:
                        print(f"[memtrace]   +{diff.size_diff / 1024:.1f}KB  {diff}")
            prev = snapshot
        except Exception as e:
            print(f"[memtrace] error: {e}")


# ---------------------------------------------------------------------------
# Entry point / shutdown handling
# ---------------------------------------------------------------------------
def _watch_terminal(loop, stop_event):
    """Daemon thread: set stop_event when the user types stop/quit/exit.

    Runs in a daemon thread (not the asyncio executor) so its blocking read on
    stdin can never hold up interpreter shutdown.
    """
    for line in sys.stdin:
        if line.strip().lower() in ("stop", "quit", "exit"):
            print("[shutdown] 'stop' received from terminal.")
            loop.call_soon_threadsafe(stop_event.set)
            return


async def _close_when_requested(stop_event):
    await stop_event.wait()
    print("[shutdown] closing Discord connection...")
    await client.close()


async def main():
    ensure_ollama_running()

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    # Ctrl-C (SIGINT) and `kill` (SIGTERM) trigger the same graceful shutdown.
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass  # e.g. non-main thread or unsupported platform

    threading.Thread(target=_watch_terminal, args=(loop, stop_event), daemon=True).start()
    threading.Thread(target=_memory_flusher, daemon=True).start()
    if MEM_TRACE:
        print(f"[memtrace] enabled — logging every {MEM_TRACE_INTERVAL:.0f}s")
        threading.Thread(target=_memory_diagnostics, daemon=True).start()
    closer = asyncio.create_task(_close_when_requested(stop_event))

    try:
        async with client:
            await client.start(DISCORD_TOKEN)
    finally:
        closer.cancel()
        flush_memory(force=True)  # persist any buffered memory before exiting
        stop_ollama()


if __name__ == "__main__":
    print("[bot] running — type 'stop' (or Ctrl-C) to shut down.")
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        flush_memory(force=True)  # belt-and-suspenders: don't lose memory on exit
        stop_ollama()
