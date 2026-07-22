# Discord Chatbot 🤖

A Discord bot powered by OpenAI that:

- **Replies whenever you @mention (ping) it.**
- **Reads recent channel messages for context** before answering.
- **Scans past messages** in a channel (`!scan`) or across a whole server (`!scanserver`) and summarizes them.

---

## 1. One-time setup

### a. Install Python packages

From this folder, in a terminal:

```powershell
pip install -r requirements.txt
```

### b. Create the Discord bot & get its token

1. Go to the **[Discord Developer Portal](https://discord.com/developers/applications)** → **New Application**.
2. Open the **Bot** tab → **Reset Token** → **Copy** the token. Keep it secret.
3. On that same Bot tab, scroll to **Privileged Gateway Intents** and turn ON **Message Content Intent**. (Without this the bot can't read messages — replies and scanning won't work.)

### c. Get your OpenAI API key

1. Go to **[platform.openai.com/api-keys](https://platform.openai.com/api-keys)** → **Create new secret key**.
2. Copy the key. You'll need a little credit on your account — this bot is *cheap* (see [Costs](#costs)) but not free.

### d. Fill in your secrets

Copy the example file and edit it:

```powershell
copy .env.example .env
```

Open `.env` and paste in your `DISCORD_TOKEN` and `OPENAI_API_KEY`. The `.env` file is git-ignored, so your secrets never get committed.

### e. Invite the bot to your server

1. In the Developer Portal → **OAuth2 → URL Generator**.
2. Under **Scopes**, check **`bot`**.
3. Under **Bot Permissions**, check: **Read Messages/View Channels**, **Send Messages**, **Read Message History**.
4. Copy the generated URL at the bottom, open it in your browser, and pick your server.

---

## 2. Run it

```powershell
python bot.py
```

You should see `Logged in as ...`. Now go to your server and try:

- **@YourBot hey what's up** — it replies, and remembers what you say for next time.
- **`!scan`** — summarizes the last 50 messages in this channel. (`!scan 100` for more.)
- **`!scanserver`** — summarizes recent activity across every channel it can read. (`!scanserver 50` for more per channel.)
- **`!forgetme`** — makes the bot delete everything it remembers about you.

---

## 3. Costs

The bot uses **`gpt-4o-mini`** by default — a cheap, fast model. A typical reply costs a *fraction of a cent*. You can change the model in `.env`:

| Model | Rough cost (input / output per 1M tokens) | When to use |
|---|---|---|
| `gpt-4o-mini` | ~$0.15 / $0.60 | Default — cheap and capable |
| `gpt-4o` | ~$2.50 / $10 | Smarter replies |

> **Want $0 replies?** Set `REPLY_BACKEND=ollama` in `.env`. Replies then come from
> your local Ollama model (the same one used for memory) — completely free and
> offline, no OpenAI key needed. The tradeoff is reply quality: `gpt-4o-mini` is
> generally sharper than a small local model like `llama3.2`, but for casual chat
> the local model is perfectly fine. `REPLY_BACKEND=openai` (default) uses OpenAI.

---

## 4. Keeping it online 24/7 (no PC needed)

`python bot.py` only runs while your computer is on. To keep the bot online around the clock without your PC, host it on a free/cheap always-on server. The genuinely-free option:

> ⚠️ **Memory (Ollama) needs RAM.** `llama3.2` wants ~4–8 GB of RAM to run well.
> The *free* Oracle micro VM (1 GB) is **too small** for it. Your options:
> - Run the whole bot on a machine with enough RAM (a home PC left on, a Raspberry Pi 5 with 8 GB, or a larger paid VPS).
> - Or run the bot on the small free VM but point `OLLAMA_BASE_URL` at a separate machine that runs Ollama (e.g. your home PC) — note that machine must be on for memory to work.
> - Or set `BACKFILL=off` and accept the raw-message fallback (no Ollama) if you only need light memory.

### Oracle Cloud "Always Free" VM (free forever)

1. Sign up at **[oracle.com/cloud/free](https://www.oracle.com/cloud/free/)** and create an **Always Free** VM instance (Ubuntu).
2. SSH into it, then copy the project over and install:
   ```bash
   sudo apt update && sudo apt install -y python3-pip git
   git clone <your-repo>   # or scp/copy the files over
   cd discordchatbot
   pip3 install -r requirements.txt
   # create your .env file on the server too (with your real tokens)
   ```
3. Run it as a **systemd service** so it starts on boot and restarts if it
   ever crashes. A ready-made unit file, `discord-bot.service`, is included:
   ```bash
   # Edit discord-bot.service first if your username or path differ (see below),
   # then install and start it:
   sudo cp discord-bot.service /etc/systemd/system/discord-bot.service
   sudo systemctl daemon-reload
   sudo systemctl enable --now discord-bot

   # Check it's running / view logs:
   systemctl status discord-bot
   journalctl -u discord-bot -f
   ```

   **Before installing, check these three lines in `discord-bot.service`:**
   - `User=` — the Linux user (e.g. `ubuntu`).
   - `WorkingDirectory=` — the absolute path to this project folder (must contain `bot.py` and `.env`).
   - `ExecStart=` — the path to `python3` (find it with `which python3`).

   After editing the service file later, run `sudo systemctl daemon-reload && sudo systemctl restart discord-bot`.

### Other options

- **A cheap VPS** (e.g. a $4–6/month DigitalOcean or Hetzner droplet) — simplest and most reliable, but not free.
- **A Raspberry Pi** at home — one-time hardware cost, then free to run.

---

## 5. Per-user memory (local, via Ollama)

The bot keeps a short **profile** of each person and updates it as they chat, so
it recalls their interests and preferences in later conversations. All memory work
runs on a **local Ollama model** — it's free, private, and never leaves your
machine. Only the chat replies use the OpenAI API.

### Set up Ollama (required for memory)

1. Install **[Ollama](https://ollama.com)** (Windows/Mac/Linux).
2. Pull the model the bot uses for memory:
   ```powershell
   ollama pull llama3.2
   ```
3. Make sure Ollama is running (it runs as a background service after install;
   `ollama list` should work). Then start the bot as usual.

> If Ollama isn't running, the bot still works — it just falls back to storing
> raw recent messages instead of distilled profiles, and prints a warning.

### How it works

- As people chat, their messages are buffered and — every few messages — the local
  model folds them into a running profile in `user_memory.json`.
- **Every startup:** the bot scans recent history, reading up to ~200 messages per
  channel (configurable via `BACKFILL_LIMIT`) and folding it into each person's
  profile. This runs every time the bot wakes up, so it catches up on anything said
  while it was offline. (Set `BACKFILL=off` to skip it.) It runs in the background,
  so the bot still responds to pings while it's scanning.
- `user_memory.json` holds user data and is **git-ignored** so it's never committed.
- Anyone can run **`!forgetme`** to wipe their own stored profile.
- Tuning knobs near the top of `bot.py`: `OLLAMA_MODEL`, `FOLD_THRESHOLD`,
  `MAX_BUFFER`, `BACKFILL_LIMIT`.

---

## 6. Customizing the personality

Edit the `SYSTEM_PROMPT` near the top of `bot.py` to change how the bot talks. Restart the bot to apply changes.
