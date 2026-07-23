"""
Build a "persona" for the bot from a Discord data export, so it can reply in
your voice.

It reads the export's Messages/c*/messages.json (which contain only messages
YOU sent), filters out noise, distills a short style guide via the local Ollama
model, samples real messages as few-shot examples, and writes persona.json —
which bot.py loads automatically to reply as you.

Usage:
  python ingest_export.py /path/to/extracted/package [--name "Your Name"]

Everything runs locally against Ollama; none of your data leaves the machine.
"""

import argparse
import glob
import json
import os
import re

from openai import OpenAI

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
PERSONA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "persona.json")

client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")

STYLE_SYSTEM = (
    "You are a writing-style analyst. You are given a batch of real chat messages "
    "written by ONE person, plus a running style guide describing how they write. "
    "Update the style guide so that someone reading it could convincingly imitate "
    "this person. Focus on HOW they write, not what topics come up: typical message "
    "length, capitalization (do they lowercase everything?), punctuation habits, "
    "slang and filler words, emoji/emoticon use, how they abbreviate, tone and "
    "attitude, and any recurring phrases. Be concrete and specific. Output ONLY the "
    "updated style guide as a tight bulleted list, under ~180 words."
)


def load_messages(export_dir, year=None):
    """Return all usable message strings the user sent, across every channel.

    If `year` is given (e.g. "2026"), keep only messages sent in that year.
    """
    pattern = os.path.join(export_dir, "Messages", "*", "messages.json")
    out = []
    for path in glob.glob(pattern):
        try:
            with open(path, encoding="utf-8") as f:
                msgs = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        for m in msgs:
            if year and not (m.get("Timestamp") or "").startswith(year):
                continue
            c = (m.get("Contents") or "").strip()
            if not c:
                continue
            if c.startswith(("!", "/")):                 # bot/slash commands
                continue
            if re.fullmatch(r"https?://\S+", c):         # bare link
                continue
            if re.fullmatch(r"<[@#:][^>]*>", c):         # bare mention/custom emoji
                continue
            out.append(c)
    return out


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def distill_persona(messages, name, sample_size=480, chunk=80):
    """Iteratively fold a sample of messages into a style guide via Ollama."""
    # Even spread across the whole history so we don't overfit to one era/channel.
    step = max(1, len(messages) // sample_size)
    sample = messages[::step][:sample_size]
    guide = ""
    total = (len(sample) + chunk - 1) // chunk
    for i, batch in enumerate(_chunks(sample, chunk), 1):
        joined = "\n".join(f"- {m}" for m in batch)
        prompt = (
            f"Person: {name}\n\n"
            f"Current style guide:\n{guide or '(nothing yet)'}\n\n"
            f"New batch of their messages:\n{joined}\n\n"
            "Produce the updated style guide."
        )
        resp = client.chat.completions.create(
            model=OLLAMA_MODEL, max_tokens=400,
            messages=[{"role": "system", "content": STYLE_SYSTEM},
                      {"role": "user", "content": prompt}],
        )
        guide = (resp.choices[0].message.content or "").strip()
        print(f"  distilled batch {i}/{total} ({len(batch)} msgs)")
    return guide


def pick_examples(messages, k=30):
    """Sample real messages that best show voice: short-to-medium, deduped, spread."""
    seen, pool = set(), []
    for m in messages:
        key = m.lower()
        if key in seen:
            continue
        seen.add(key)
        if 5 <= len(m) <= 120:           # substantive but still texting-length
            pool.append(m)
    if not pool:
        return []
    step = max(1, len(pool) // k)
    return pool[::step][:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export_dir", help="path to the extracted Discord package")
    ap.add_argument("--name", default="Jongsun", help="the persona's display name")
    ap.add_argument("--year", default=None, help="keep only messages from this year, e.g. 2026")
    args = ap.parse_args()

    print(f"[ingest] reading {args.export_dir}" + (f" (year {args.year} only)" if args.year else "") + " ...")
    messages = load_messages(args.export_dir, year=args.year)
    print(f"[ingest] {len(messages)} usable messages")
    if not messages:
        raise SystemExit("No usable messages found — check the export path.")

    print("[ingest] distilling style guide via Ollama (this takes a bit)...")
    persona = distill_persona(messages, args.name)
    examples = pick_examples(messages)

    with open(PERSONA_FILE, "w", encoding="utf-8") as f:
        json.dump({"name": args.name, "persona": persona,
                   "examples": examples, "messages": messages},
                  f, ensure_ascii=False, indent=2)
    print(f"[ingest] wrote {PERSONA_FILE}")
    print(f"[ingest] {len(examples)} curated examples + {len(messages)} total messages captured")
    print("\n=== style guide ===\n" + persona)


if __name__ == "__main__":
    main()
