#!/usr/bin/env python3
"""
watchlater_rag.py - turn a YouTube Watch Later list into a searchable, categorised,
summarised knowledge base using local models (Ollama) + ChromaDB.

Stages (each is resumable; re-running only processes what is still pending):

    list         Watch Later playlist (or Takeout CSV)  -> sqlite `videos`
    transcripts  captions via youtube-transcript-api    -> sqlite `transcripts`
    whisper      (optional) GPU speech-to-text for videos that have no captions
    summarize    per-video summary / key points / tags  (map-reduce for long videos)
    embed        transcript chunks + video summaries    -> ChromaDB
    categorize   cluster summary embeddings, LLM names each cluster
    catsummary   hierarchical summary per category
    export       markdown per category, CSV, optional NotebookLM-ready transcript files
    export-obsidian  one note per video + category hubs in an Obsidian vault (keeps your edits)
    chat         RAG chat over everything (optionally scoped to one category)
    compare      same random videos through several models -> out/compare_models.md
    status       progress counters
    run          list -> ... -> export in one go (chat stays separate)

Start small:  python watchlater_rag.py transcripts --limit 5
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import html
import json
import os
import random
import re
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # progress bars are optional
    def tqdm(it, **kw):  # type: ignore
        return it
    tqdm.write = print  # type: ignore


# --------------------------------------------------------------------------- config

@dataclass
class Cfg:
    db: str
    chroma: str
    out: str
    llm: str
    embed_model: str
    host: str | None
    num_ctx: int
    chat_ctx: int
    presence_penalty: float
    limit: int | None
    keep_alive: str = "30m"       # how long Ollama keeps a model in VRAM after its last request
    delay_min: float = 5.0        # seconds between requests to YouTube (random in [min, max])
    delay_max: float = 10.0
    batch_size: int = 50          # after this many videos, take a longer pause (0 = never)
    batch_pause: float = 600.0    # seconds


SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY, title TEXT, channel TEXT, duration INTEGER,
    upload_date TEXT, position INTEGER);
CREATE TABLE IF NOT EXISTS transcripts (
    video_id TEXT PRIMARY KEY, status TEXT NOT NULL, lang TEXT, source TEXT,
    text TEXT, segments TEXT, error TEXT, whisper_attempts INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS summaries (
    video_id TEXT PRIMARY KEY, data TEXT NOT NULL, model TEXT, fingerprint TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS categories (
    id INTEGER PRIMARY KEY, name TEXT, description TEXT, summary TEXT);
CREATE TABLE IF NOT EXISTS video_category (
    video_id TEXT PRIMARY KEY, category_id INTEGER);
CREATE TABLE IF NOT EXISTS chunks_done (video_id TEXT PRIMARY KEY, n_chunks INTEGER, model TEXT);
CREATE TABLE IF NOT EXISTS sumvec_done (video_id TEXT PRIMARY KEY, model TEXT);
"""

# Columns added after the first version: databases created earlier are upgraded in place.
_MIGRATIONS = [
    ("transcripts", "whisper_attempts", "INTEGER NOT NULL DEFAULT 0"),
    ("summaries", "fingerprint", "TEXT"),
    ("summaries", "created_at", "TEXT"),
    ("chunks_done", "model", "TEXT"),
    ("sumvec_done", "model", "TEXT"),
]

PROMPT_VERSION = "4"    # bump when SUMMARY_SYS, the summary prompt or its schema changes
CHUNKER_VERSION = "1"   # bump when make_chunks parameters change


# Models trained on short contexts: asking Ollama for more than this silently hurts quality.
MODEL_CTX_CAP = {"gemma2": 8192, "gemma:": 8192}


def ctx_for(cfg: Cfg) -> int:
    """Context window actually requested from Ollama for cfg.llm."""
    name = cfg.llm.lower()
    for prefix, cap in MODEL_CTX_CAP.items():
        if name.startswith(prefix):
            return min(cfg.num_ctx, cap)
    return cfg.num_ctx


class ContextOverflow(RuntimeError):
    """The prompt filled the context window, so Ollama silently truncated it."""


class EmptyTranscript(ValueError):
    """Captions or Whisper produced no usable text."""


def connect(cfg: Cfg) -> sqlite3.Connection:
    con = sqlite3.connect(cfg.db)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    for table, col, decl in _MIGRATIONS:
        if col not in {r[1] for r in con.execute(f"PRAGMA table_info({table})")}:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
    con.commit()
    return con


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def summary_fp(text: str) -> str:
    """Fingerprint of what a summary was made from: the transcript text + the prompt version."""
    return sha1(f"{PROMPT_VERSION}|{sha1(text)}")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def index_tag(cfg: Cfg) -> str:
    """Identifies a vector index: embedding model + chunker version (e.g. 'bge-m3-c1')."""
    return re.sub(r"[^A-Za-z0-9]+", "-", cfg.embed_model).strip("-") + f"-c{CHUNKER_VERSION}"


class Throttle:
    """Polite pacing for requests to YouTube: a random delay after every item, plus a longer pause after
    every `batch_size` items. Call wait() once per item; pass last=True for the final one (no pointless
    trailing sleep). `batches=False` keeps only the per-item delay (used for Whisper downloads, which
    are already spaced out by minutes of transcription)."""

    def __init__(self, cfg: Cfg, batches: bool = True, sleep=time.sleep, rng=random.uniform):
        self.lo, self.hi = cfg.delay_min, max(cfg.delay_max, cfg.delay_min)
        self.batch_size = cfg.batch_size if batches else 0
        self.pause = cfg.batch_pause
        self.sleep, self.rng, self.done = sleep, rng, 0

    def wait(self, last: bool = False) -> None:
        self.done += 1
        if last:
            return
        if self.batch_size and self.done % self.batch_size == 0:
            tqdm.write(f"{self.done} done; pausing {self.pause:.0f}s to stay under YouTube's rate limits ...")
            self.sleep(self.pause)
        else:
            self.sleep(self.rng(self.lo, self.hi))


def index_names(cfg: Cfg) -> tuple[str, str]:
    """(transcript-chunk collection, summary collection): versioned, so models never mix."""
    t = index_tag(cfg)
    return f"chunks-{t}", f"summaries-{t}"


# --------------------------------------------------------------------------- small helpers

def yt_url(vid: str, t: int | None = None) -> str:
    return f"https://youtu.be/{vid}" + (f"?t={int(t)}" if t else "")


def fmt_ts(sec: float) -> str:
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-")[:60] or "x"


def split_text(text: str, size: int) -> list[str]:
    parts, cur, n = [], [], 0
    for w in text.split():
        cur.append(w)
        n += len(w) + 1
        if n >= size:
            parts.append(" ".join(cur))
            cur, n = [], 0
    if cur:
        parts.append(" ".join(cur))
    return parts


def apply_cookies(opts: dict, cookies: str | None, browser: str | None) -> None:
    if cookies:
        opts["cookiefile"] = cookies
    elif browser:
        opts["cookiesfrombrowser"] = (browser,)


# --------------------------------------------------------------------------- Ollama helpers

def ollama_client(cfg: Cfg):
    import ollama
    return ollama.Client(host=cfg.host) if cfg.host else ollama.Client()


def keep_alive_value(cfg: Cfg):
    ka = str(cfg.keep_alive).strip()
    return int(ka) if ka.lstrip("-").isdigit() else ka


def _resp_get(resp, key):
    try:
        return resp.get(key)
    except Exception:
        try:
            return resp[key]
        except Exception:
            return None


def llm_chat(cfg: Cfg, messages: list[dict], json_mode: bool = False,
             temperature: float = 0.2, num_predict: int = 1500) -> str:
    client = ollama_client(cfg)
    msgs = [dict(m) for m in messages]
    kwargs = dict(
        model=cfg.llm,
        messages=msgs,
        keep_alive=keep_alive_value(cfg),
        options={"temperature": temperature, "num_ctx": ctx_for(cfg), "num_predict": num_predict,
                 # Qwen3.5 ships presence_penalty 1.5; on coding videos that punishes repeating the very
                 # terms (function names, libraries) a faithful summary has to repeat.
                 "presence_penalty": cfg.presence_penalty},
    )
    if json_mode:
        kwargs["format"] = "json"
    if "qwen3" in cfg.llm.lower():
        # Qwen3 / Qwen3.5 reason before answering by default: minutes wasted per video and it can
        # clash with JSON mode. Needs ollama python >= 0.5 and a recent Ollama server.
        kwargs["think"] = False
    last: Exception | None = None
    for attempt in range(3):
        try:
            resp = client.chat(**kwargs)
            used = _resp_get(resp, "prompt_eval_count")
            if isinstance(used, int) and used >= ctx_for(cfg) - 16:
                # the window was full: Ollama dropped part of the prompt without any error
                raise ContextOverflow(f"prompt used {used} of {ctx_for(cfg)} tokens")
            text = resp["message"]["content"] or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
        except ContextOverflow:
            raise
        except Exception as e:  # connection hiccup, model still loading, ...
            last = e
            if "think" in kwargs and "think" in str(e).lower():
                # this model/server rejects the flag: fall back to the /no_think soft switch
                kwargs.pop("think")
                if msgs and msgs[-1]["role"] == "user":
                    msgs[-1]["content"] += "\n/no_think"
                continue
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Ollama chat failed ({cfg.llm}): {last}")


def llm(cfg: Cfg, system: str, user: str, **kw) -> str:
    return llm_chat(cfg, [{"role": "system", "content": system},
                          {"role": "user", "content": user}], **kw)


def parse_json(s: str) -> dict:
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if m:
            return json.loads(m.group(0))
        raise


def llm_json(cfg: Cfg, system: str, user: str, validate=None, attempts: int = 3,
             num_predict: int = 1200) -> dict:
    last: Exception | None = None
    for i in range(attempts):
        try:
            raw = llm(cfg, system, user, json_mode=True,
                      temperature=0.2 + 0.2 * i, num_predict=num_predict)
            d = parse_json(raw)
            return validate(d) if validate else d
        except ContextOverflow:
            raise
        except Exception as e:
            last = e
    raise RuntimeError(f"Could not get valid JSON after {attempts} attempts: {last}")


def embed_texts(cfg: Cfg, texts: list[str], batch: int = 32) -> list[list[float]]:
    client = ollama_client(cfg)
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        resp = client.embed(model=cfg.embed_model, input=texts[i:i + batch],
                           keep_alive=keep_alive_value(cfg))
        out.extend(resp["embeddings"])
    return out


# --------------------------------------------------------------------------- stage: list

def read_takeout_csv(path: str) -> list[str]:
    ids = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if row and re.fullmatch(r"[\w-]{11}", row[0].strip()):
                ids.append(row[0].strip())
    return ids


def upsert_video(con, vid, title, channel, duration, upload_date, pos) -> None:
    con.execute(
        """INSERT INTO videos(video_id,title,channel,duration,upload_date,position)
           VALUES (?,?,?,?,?,?)
           ON CONFLICT(video_id) DO UPDATE SET
             title=COALESCE(excluded.title, title),
             channel=COALESCE(excluded.channel, channel),
             duration=COALESCE(excluded.duration, duration),
             upload_date=COALESCE(excluded.upload_date, upload_date),
             position=excluded.position""",
        (vid, title, channel, duration, upload_date, pos))


def fetch_meta(vid: str, cookies, browser) -> dict:
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}
    apply_cookies(opts, cookies, browser)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(yt_url(vid), download=False)
        return {"title": info.get("title"), "channel": info.get("channel") or info.get("uploader"),
                "duration": info.get("duration"), "upload_date": info.get("upload_date")}
    except Exception:
        return {"title": None, "channel": None, "duration": None, "upload_date": None}


def stage_list(cfg: Cfg, csv_path=None, cookies=None, browser=None, playlist="WL") -> None:
    import yt_dlp
    con = connect(cfg)
    if csv_path:
        ids = read_takeout_csv(csv_path)
        # a row with a NULL title is a failed earlier fetch: retry it instead of skipping it forever
        known = {r[0] for r in con.execute("SELECT video_id FROM videos WHERE title IS NOT NULL")}
        print(f"{len(ids)} ids in CSV, {len(known)} with metadata already. Fetching the rest (slow, resumable)...")
        todo = [(pos, vid) for pos, vid in enumerate(ids) if vid not in known]
        th = Throttle(cfg)
        for n, (pos, vid) in enumerate(tqdm(todo)):
            m = fetch_meta(vid, cookies, browser)
            upsert_video(con, vid, m["title"], m["channel"], m["duration"], m["upload_date"], pos)
            con.commit()
            th.wait(last=(n == len(todo) - 1))
        print("done.")
        return

    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist", "skip_download": True}
    apply_cookies(opts, cookies, browser)
    url = f"https://www.youtube.com/playlist?list={playlist}"
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    entries = [e for e in (info.get("entries") or []) if e and e.get("id")]
    if not entries:
        sys.exit("No entries returned. Watch Later is private: pass --cookies cookies.txt "
                 "(recommended on WSL) or --cookies-from-browser, or use --csv from Google Takeout.")
    for pos, e in enumerate(entries):
        upsert_video(con, e["id"], e.get("title"), e.get("channel") or e.get("uploader"),
                     e.get("duration"), None, pos)
    con.commit()
    print(f"Stored {len(entries)} videos.")


# --------------------------------------------------------------------------- stage: transcripts

def clean_segments(segs) -> list[list]:
    out = []
    for start, text in segs:
        t = html.unescape(str(text)).replace("\n", " ")
        t = re.sub(r"\[(?:music|applause|laughter|silence|inaudible)\]", "", t, flags=re.I)
        t = t.replace(">>", " ")
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            out.append([round(float(start), 1), t])
    return out


def commit_transcript(con, vid: str, lang, source: str, raw_segments) -> bool:
    """Store a transcript and drop everything derived from the previous one in ONE transaction, so a
    crash can never leave a new transcript next to old summaries/chunks (or the reverse).
    Returns False when the stored transcript is already identical. Raises EmptyTranscript when the
    cleaned segments are empty, so callers fall back to Whisper instead of recording a fake success."""
    segs = clean_segments(raw_segments)
    if not segs:
        raise EmptyTranscript("no usable text after cleaning")
    payload = json.dumps(segs, ensure_ascii=False, separators=(",", ":"))
    text = " ".join(s[1] for s in segs)
    con.commit()  # the transaction below must contain exactly this change
    con.execute("BEGIN IMMEDIATE")
    try:
        prev = con.execute(
            "SELECT status, lang, source, segments FROM transcripts WHERE video_id=?", (vid,)).fetchone()
        if prev and prev[0] == "ok" and prev[1] == lang and prev[2] == source and prev[3]:
            try:
                if json.loads(prev[3]) == segs:
                    con.commit()
                    return False
            except ValueError:
                pass
        con.execute(
            """INSERT INTO transcripts(video_id,status,lang,source,text,segments,error)
               VALUES (?,'ok',?,?,?,?,NULL)
               ON CONFLICT(video_id) DO UPDATE SET status='ok', lang=excluded.lang,
                 source=excluded.source, text=excluded.text, segments=excluded.segments, error=NULL""",
            (vid, lang, source, text, payload))
        for tbl in ("summaries", "chunks_done", "sumvec_done"):
            con.execute(f"DELETE FROM {tbl} WHERE video_id=?", (vid,))
        # approximate: the last caption's start. Real metadata overwrites it whenever it is known.
        con.execute("UPDATE videos SET duration=? WHERE video_id=? AND duration IS NULL",
                    (int(segs[-1][0]) + 5, vid))
        con.commit()
    except BaseException:
        con.rollback()
        raise
    return True


def fetch_captions(vid: str, langs: list[str]):
    """youtube-transcript-api >= 1.0. Returns (language_code, [[start, text], ...], 'manual'|'generated')."""
    from youtube_transcript_api import YouTubeTranscriptApi
    api = YouTubeTranscriptApi()
    try:
        fetched = api.fetch(vid, languages=langs)
    except Exception as e:
        if type(e).__name__ != "NoTranscriptFound":
            raise
        tl = api.list(vid)  # none of the preferred languages: take whatever exists
        first = next(iter(tl))  # StopIteration -> treated as no captions
        fetched = first.fetch()
    segs = [[s.start, s.text] for s in fetched]
    return fetched.language_code, segs, ("generated" if fetched.is_generated else "manual")


def classify(e: Exception) -> str:
    n = type(e).__name__
    if n in ("TranscriptsDisabled", "NoTranscriptFound", "StopIteration", "NotTranslatable",
             "EmptyTranscript"):
        return "no_captions"
    if n in ("VideoUnavailable", "VideoUnplayable", "AgeRestricted", "InvalidVideoId"):
        return "unavailable"
    if n in ("RequestBlocked", "IpBlocked", "TooManyRequests"):
        return "blocked"
    return "error"


def stage_transcripts(cfg: Cfg, langs: list[str], retry_errors: bool = False) -> None:
    con = connect(cfg)
    cond = "t.video_id IS NULL" + (" OR t.status='error'" if retry_errors else "")
    rows = con.execute(
        f"""SELECT v.video_id FROM videos v LEFT JOIN transcripts t ON t.video_id=v.video_id
            WHERE {cond} ORDER BY v.position""").fetchall()
    if cfg.limit:
        rows = rows[:cfg.limit]
    print(f"{len(rows)} videos to fetch captions for.")
    blocked = 0
    th = Throttle(cfg)
    for i, (vid,) in enumerate(tqdm(rows)):
        try:
            lang, segs, kind = fetch_captions(vid, langs)
            commit_transcript(con, vid, lang, f"captions-{kind}", segs)
            blocked = 0
        except Exception as e:
            kind = classify(e)
            if kind == "blocked":
                blocked += 1
                if blocked >= 4:
                    print("\nYouTube is blocking this IP. Stop, wait an hour (or change network), re-run: "
                          "it resumes where it left off.")
                    break
                wait = min(900, 60 * 2 ** blocked)
                tqdm.write(f"blocked, sleeping {wait}s ...")
                time.sleep(wait)
                continue  # left pending; retried on the next run
            con.execute(
                """INSERT INTO transcripts(video_id,status,error) VALUES (?,?,?)
                   ON CONFLICT(video_id) DO UPDATE SET status=excluded.status, error=excluded.error""",
                (vid, kind, f"{type(e).__name__}: {str(e)[:200]}"))
            con.commit()
        th.wait(last=(i == len(rows) - 1))
    stage_status(cfg)


WHISPER_PROMPT = ""  # neutral default: a technical hint can make Whisper hallucinate jargon in other videos
TECH_WHISPER_PROMPT = ("Technical talk about programming and machine learning. Terms: Python, PyTorch, "
                       "NumPy, pandas, scikit-learn, Docker, Kubernetes, API, GPU, CUDA, LLM, transformer, "
                       "RAG, embeddings, SQL, TypeScript, React, Git, GitHub.")


def _unload_one(client, name: str) -> bool:
    """Ask Ollama to drop one model from memory now (keep_alive=0). Chat models are unloaded through
    generate, embedding models through embed. Returns True if either call was accepted."""
    for call in (lambda: client.generate(model=name, prompt="", keep_alive=0),
                 lambda: client.embed(model=name, input="", keep_alive=0)):
        try:
            call()
            return True
        except Exception:
            continue
    return False


def loaded_models(client) -> list[str]:
    """Names of the models Ollama currently holds in memory (what `ollama ps` shows)."""
    try:
        ps = client.ps()
        models = ps.models if hasattr(ps, "models") else ps["models"]
        return [(m.model if hasattr(m, "model") else m["model"]) for m in models]
    except Exception:
        return []


def unload_ollama(cfg: Cfg, everything: bool = False) -> list[str]:
    """Evict models from VRAM so Whisper (or the next model) has the GPU to itself. By default our two
    models (LLM + embeddings); everything=True also evicts anything else Ollama has loaded.
    Returns the names that were unloaded."""
    try:
        client = ollama_client(cfg)
    except Exception:
        return []
    names = [cfg.llm, cfg.embed_model]
    if everything:
        names += loaded_models(client)
    return [n for n in dict.fromkeys(names) if _unload_one(client, n)]


def stage_unload(cfg: Cfg) -> None:
    """`unload` command: free the GPU. Everything Ollama has loaded is evicted. Whisper runs inside this
    script's own process, so it is released when a stage ends; nothing to unload there."""
    client = ollama_client(cfg)
    before = loaded_models(client)
    if not before:
        print("Ollama has no model loaded; the GPU is already free of it.")
        return
    print("Loaded now: " + ", ".join(before))
    unload_ollama(cfg, everything=True)
    time.sleep(1.5)  # eviction is asynchronous
    after = loaded_models(client)
    print("Still loaded: " + ", ".join(after) if after else "Unloaded. Check with `ollama ps` or `nvidia-smi`.")


def stage_whisper(cfg: Cfg, model_name, device, compute_type, max_minutes, cookies, browser,
                  prompt=WHISPER_PROMPT, include_generated=False, category=None, max_attempts=3) -> None:
    """GPU speech-to-text. Default: videos that have no captions (and earlier Whisper failures, up to
    max_attempts). include_generated: also redo YouTube's auto-captions (much better on technical terms).
    category: only this category id (use after categorize, so you only pay for the coding videos).
    A failed attempt never touches a good existing transcript."""
    import yt_dlp
    from faster_whisper import WhisperModel
    con = connect(cfg)
    where = "t.status IN ('no_captions','whisper_failed')"
    if include_generated:
        where += " OR (t.status='ok' AND t.source='captions-generated')"
    where = f"({where}) AND t.whisper_attempts < ?"
    params: list = [max_attempts]
    if category is not None:
        where += " AND v.video_id IN (SELECT video_id FROM video_category WHERE category_id=?)"
        params.append(category)
    rows = con.execute(
        f"""SELECT v.video_id, v.duration FROM videos v JOIN transcripts t ON t.video_id=v.video_id
            WHERE {where} ORDER BY v.position""", params).fetchall()
    if max_minutes:
        rows = [r for r in rows if not r[1] or r[1] <= max_minutes * 60]
    if cfg.limit:
        rows = rows[:cfg.limit]
    if not rows:
        print("Nothing to transcribe with Whisper.")
        return
    print(f"Whisper: {len(rows)} videos. Loading {model_name} on {device} ...")
    unload_ollama(cfg)  # the LLM and Whisper should not share a 12 GB card
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    th = Throttle(cfg, batches=False)
    for i, (vid, _) in enumerate(tqdm(rows)):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                opts = {"format": "bestaudio/best", "quiet": True, "no_warnings": True,
                        "noplaylist": True, "outtmpl": os.path.join(tmp, "%(id)s.%(ext)s")}
                apply_cookies(opts, cookies, browser)
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(yt_url(vid), download=True)
                    path = ydl.prepare_filename(info)
                segments, winfo = model.transcribe(
                    path, vad_filter=True, beam_size=5, initial_prompt=prompt or None,
                    condition_on_previous_text=False)  # False: avoids hallucination loops on long audio
                segs = [[s.start, s.text] for s in segments if s.text.strip()]
                commit_transcript(con, vid, winfo.language, "whisper", segs)
            except Exception as e:
                con.rollback()
                con.execute(
                    """UPDATE transcripts SET whisper_attempts = whisper_attempts + 1, error = ?,
                         status = CASE WHEN status IN ('no_captions','whisper_failed')
                                       THEN 'whisper_failed' ELSE status END
                       WHERE video_id = ?""",
                    (f"whisper: {type(e).__name__}: {str(e)[:250]}", vid))
                con.commit()
        th.wait(last=(i == len(rows) - 1))
    del model
    gc.collect()


# --------------------------------------------------------------------------- stage: summarize

SUMMARY_SYS = (
    "You analyse transcripts of YouTube videos for a personal knowledge base. Stay faithful to the "
    "transcript and never invent facts. Auto-captions have no punctuation and contain recognition "
    "errors: infer sensible wording but do not guess names or numbers you are unsure of. "
    "Respond with ONLY a JSON object."
)
PART_SYS = (
    "You take dense, faithful notes on part of a YouTube transcript. Auto-captions are noisy; "
    "fix obvious recognition errors but do not invent anything. Output plain text only."
)


SUMMARY_TYPES = ("tutorial", "lecture", "talk", "interview", "podcast", "news", "review", "documentary",
                 "entertainment", "vlog", "other")
SUMMARY_LEVELS = ("beginner", "intermediate", "advanced", "n/a")


def normalize_summary(d: dict) -> dict:
    def as_list(x):
        if isinstance(x, str):
            return [x.strip()] if x.strip() else []
        return [str(i).strip() for i in (x or []) if str(i).strip()]

    tags: list[str] = []
    for t in as_list(d.get("tags")):
        t = t.lower().strip("# ").strip()
        if t and t not in tags:
            tags.append(t)
    summary = str(d.get("summary", "")).strip()
    if not summary:
        raise ValueError("empty summary")
    kind = str(d.get("type", "other")).strip().lower()
    level = str(d.get("level", "n/a")).strip().lower()
    return {"summary": summary, "key_points": as_list(d.get("key_points"))[:10], "tags": tags[:10],
            "type": kind if kind in SUMMARY_TYPES else "other",  # the prompt asks for an enum; enforce it
            "level": level if level in SUMMARY_LEVELS else "n/a"}


def condense_text(cfg: Cfg, title: str, text: str, limit: int) -> tuple[str, str]:
    """Map step, applied recursively: condense part by part until the text fits `limit` characters.
    Returns (body, label)."""
    body, label, rounds = text, "Transcript", 0
    while len(body) > limit and rounds < 4:
        parts = split_text(body, limit)
        notes = []
        for i, p in enumerate(parts, 1):
            n = llm(cfg, PART_SYS,
                    f'Video title: {title}\nThis is part {i} of {len(parts)} of the transcript.\n\n'
                    f'"""\n{p}\n"""\n\nWrite dense notes (150-250 words) covering the specific claims, '
                    f'steps, examples, numbers and conclusions in this part. No preamble.',
                    temperature=0.2, num_predict=500)
            notes.append(f"[Part {i}/{len(parts)}] {n}")
        body = "\n\n".join(notes)
        label = f"Condensed notes from {len(parts)} consecutive parts of the transcript"
        rounds += 1
    return body[:limit], label


def summarize_video(cfg: Cfg, title, channel, duration, text: str) -> dict:
    base = (ctx_for(cfg) - 2500) * 3  # ~3 chars/token: a first guess, verified by Ollama's own token count
    minutes = round(duration / 60) if duration else "unknown"
    last: Exception | None = None
    for shrink in (1.0, 0.7, 0.45):
        try:
            body, label = condense_text(cfg, title, text, int(base * shrink))
            user = (
                f"Video title: {title}\nChannel: {channel}\nDuration: {minutes} minutes\n\n"
                f'{label}:\n"""\n{body}\n"""\n\n'
                "Return JSON with exactly these keys:\n"
                '- "summary": 3-5 sentences on what the video covers and its main conclusion.\n'
                '- "key_points": list of 5-8 concrete takeaways (strings). For technical videos keep the exact '
                'tool, library, function and command names. For advice, self-improvement, opinion or '
                'interview videos state each takeaway as a specific claim or action: what to do and why the '
                'speaker says so, never a vague theme like "the importance of discipline".\n'
                '- "tags": list of 3-8 lowercase topical tags (1-3 words each).\n'
                '- "type": one of tutorial, lecture, talk, interview, podcast, news, review, documentary, '
                'entertainment, vlog, other.\n'
                '- "level": one of beginner, intermediate, advanced, n/a (use n/a unless it teaches a skill '
                'at a clear level).'
            )
            return llm_json(cfg, SUMMARY_SYS, user, validate=normalize_summary)
        except ContextOverflow as e:  # Ollama says the window was full: retry with smaller parts
            last = e
    raise RuntimeError(f"prompt still overflows the context window after shrinking: {last}")


def stage_summarize(cfg: Cfg, refresh_stale: bool = False) -> None:
    """Summarise videos that have none. A summary is *stale* when the transcript text, the prompt
    version or the model changed since it was written; stale ones are only redone with refresh_stale."""
    con = connect(cfg)
    rows = con.execute(
        """SELECT v.video_id, v.title, v.channel, v.duration, t.text, s.fingerprint, s.model, s.video_id
           FROM videos v JOIN transcripts t ON t.video_id=v.video_id
           LEFT JOIN summaries s ON s.video_id=v.video_id
           WHERE t.status='ok' ORDER BY v.position""").fetchall()
    todo, stale = [], 0
    for vid, title, channel, duration, text, fp, model, has in rows:
        if has is None:
            todo.append((vid, title, channel, duration, text))
        elif fp != summary_fp(text) or model != cfg.llm:
            stale += 1
            if refresh_stale:
                todo.append((vid, title, channel, duration, text))
    if stale and not refresh_stale:
        print(f"{stale} existing summaries are stale (transcript, prompt version or model changed). "
              f"Keep them, or redo with --refresh-stale.")
    if cfg.limit:
        todo = todo[:cfg.limit]
    print(f"{len(todo)} videos to summarise with {cfg.llm} (context {ctx_for(cfg)}, "
          f"presence_penalty {cfg.presence_penalty}).")
    for vid, title, channel, duration, text in tqdm(todo):
        title = title or vid
        try:
            if len(text) < 200:
                data = {"summary": f"Very little spoken content. Title: {title}", "key_points": [],
                        "tags": ["no-speech"], "type": "other", "level": "n/a"}
            else:
                data = summarize_video(cfg, title, channel, duration, text)
        except Exception as e:
            tqdm.write(f"skip {vid} ({title[:40]}): {e}")
            continue
        con.execute(
            "INSERT OR REPLACE INTO summaries(video_id,data,model,fingerprint,created_at) VALUES (?,?,?,?,?)",
            (vid, json.dumps(data, ensure_ascii=False), cfg.llm, summary_fp(text), now_iso()))
        con.execute("DELETE FROM sumvec_done WHERE video_id=?", (vid,))  # its vector is now stale
        con.commit()


# --------------------------------------------------------------------------- stage: embed

def make_chunks(segs: list[list], words_per_chunk: int = 300, stride: int = 250):
    """Sliding word windows; each chunk remembers the start time of its first word."""
    words, starts = [], []
    for start, text in segs:
        for w in text.split():
            words.append(w)
            starts.append(start)
    chunks, i = [], 0
    while i < len(words):
        chunks.append((" ".join(words[i:i + words_per_chunk]), starts[i]))
        if i + words_per_chunk >= len(words):
            break
        i += stride
    return chunks


def chroma_client(cfg: Cfg):
    import chromadb
    return chromadb.PersistentClient(path=cfg.chroma)


def _all_ids(col) -> list[str]:
    try:
        return list(col.get(include=[])["ids"])
    except Exception:
        return list(col.get(include=["metadatas"])["ids"])


def reconcile_index(con, chunks, vsum, tag: str) -> int:
    """SQLite says 'done' but is Chroma's folder still there? Forget markers whose vectors are missing
    (deleted/recreated Chroma directory), so the next embed rebuilds them. Returns how many were dropped."""
    have_chunks = {i.rsplit(":", 1)[0] for i in _all_ids(chunks)}
    have_sums = set(_all_ids(vsum))
    dropped = 0
    for vid, n in con.execute("SELECT video_id, n_chunks FROM chunks_done WHERE model=?", (tag,)).fetchall():
        if n and vid not in have_chunks:
            con.execute("DELETE FROM chunks_done WHERE video_id=?", (vid,))
            dropped += 1
    for (vid,) in con.execute("SELECT video_id FROM sumvec_done WHERE model=?", (tag,)).fetchall():
        if vid not in have_sums:
            con.execute("DELETE FROM sumvec_done WHERE video_id=?", (vid,))
            dropped += 1
    con.commit()
    return dropped


def stage_embed(cfg: Cfg) -> None:
    """Collections are named after the embedding model + chunker version (e.g. chunks-bge-m3-c1), so a
    model change can never mix incompatible vectors or hit a dimension error: it builds a fresh index."""
    con = connect(cfg)
    client = chroma_client(cfg)
    chunk_name, sum_name = index_names(cfg)
    tag = index_tag(cfg)
    chunks = client.get_or_create_collection(chunk_name, metadata={"hnsw:space": "cosine"})
    vsum = client.get_or_create_collection(sum_name, metadata={"hnsw:space": "cosine"})
    dropped = reconcile_index(con, chunks, vsum, tag)
    if dropped:
        print(f"{dropped} 'done' markers had no vectors in Chroma; they will be rebuilt.")

    rows = con.execute(
        """SELECT v.video_id, v.title, v.channel, t.segments FROM videos v
           JOIN transcripts t ON t.video_id=v.video_id
           LEFT JOIN chunks_done c ON c.video_id=v.video_id
           WHERE t.status='ok' AND c.model IS NOT ? ORDER BY v.position""", (tag,)).fetchall()
    if cfg.limit:
        rows = rows[:cfg.limit]
    for vid, title, channel, seg_json in tqdm(rows, desc="transcript chunks"):
        title, channel = title or vid, channel or ""
        pieces = make_chunks(json.loads(seg_json))
        embs = []
        if pieces:
            docs = [p[0] for p in pieces]
            # the title/channel header is embedded but not stored: big retrieval win for vague queries
            embs = embed_texts(cfg, [f"{title} ({channel})\n{d}" for d in docs])
        chunks.delete(where={"video_id": vid})  # after embedding succeeded: drop stale chunks, then replace
        if pieces:
            chunks.upsert(
                ids=[f"{vid}:{i}" for i in range(len(docs))],
                embeddings=embs, documents=docs,
                metadatas=[{"video_id": vid, "title": title, "channel": channel,
                            "start": int(p[1]), "chunk": i} for i, p in enumerate(pieces)])
        con.execute("INSERT OR REPLACE INTO chunks_done(video_id,n_chunks,model) VALUES (?,?,?)",
                    (vid, len(pieces), tag))
        con.commit()

    srows = con.execute(
        """SELECT v.video_id, v.title, v.channel, s.data FROM videos v
           JOIN summaries s ON s.video_id=v.video_id
           LEFT JOIN sumvec_done d ON d.video_id=v.video_id
           WHERE d.model IS NOT ? ORDER BY v.position""", (tag,)).fetchall()
    if cfg.limit:
        srows = srows[:cfg.limit]
    B = 16
    for i in tqdm(range(0, len(srows), B), desc="summary vectors"):
        batch = srows[i:i + B]
        docs, metas, ids = [], [], []
        for vid, title, channel, data in batch:
            d = json.loads(data)
            docs.append(f"{title or vid}\n{d['summary']}\nTags: {', '.join(d['tags'])}\n"
                        + "\n".join(d["key_points"]))
            metas.append({"video_id": vid, "title": title or vid, "channel": channel or ""})
            ids.append(vid)
        vsum.upsert(ids=ids, embeddings=embed_texts(cfg, docs), documents=docs, metadatas=metas)
        con.executemany("INSERT OR REPLACE INTO sumvec_done(video_id,model) VALUES (?,?)",
                        [(x, tag) for x in ids])
        con.commit()


def stage_anchor(cfg: Cfg, max_distance: float = 0.6) -> None:
    """Give every key point a timestamp: the start of the transcript chunk (same video) nearest to it.
    No LLM involved, so it can't invent timestamps; a point with no close-enough chunk stays unlinked.
    max_distance is a cosine distance and is NOT calibrated: spot-check a few notes and tune it."""
    con = connect(cfg)
    tag = index_tag(cfg)
    chunks = chroma_client(cfg).get_collection(index_names(cfg)[0])
    rows = con.execute(
        """SELECT s.video_id, s.data FROM summaries s JOIN chunks_done c ON c.video_id=s.video_id
           WHERE c.model=? AND c.n_chunks>0""", (tag,)).fetchall()
    todo = []
    for vid, data in rows:
        d = json.loads(data)
        if d.get("key_points") and d.get("anchors_index") != tag:
            todo.append((vid, d))
    if cfg.limit:
        todo = todo[:cfg.limit]
    print(f"{len(todo)} videos to anchor.")
    for vid, d in tqdm(todo):
        anchors = []
        for emb in embed_texts(cfg, d["key_points"]):
            r = chunks.query(query_embeddings=[emb], n_results=1, where={"video_id": vid})
            ok = r["ids"] and r["ids"][0] and r["distances"][0][0] <= max_distance
            anchors.append(int(r["metadatas"][0][0]["start"]) if ok else None)
        d["anchors"], d["anchors_index"] = anchors, tag
        con.execute("UPDATE summaries SET data=? WHERE video_id=?", (json.dumps(d, ensure_ascii=False), vid))
        con.commit()


# --------------------------------------------------------------------------- stage: categorize

def stage_categorize(cfg: Cfg, k: int | None = None, k_min: int = 10, k_max: int = 30) -> None:
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    con = connect(cfg)
    vsum = chroma_client(cfg).get_collection(index_names(cfg)[1])
    res = vsum.get(include=["embeddings"])
    # only vectors SQLite marks as current: skips leftovers of replaced transcripts/summaries
    active = {r[0] for r in con.execute("SELECT video_id FROM sumvec_done WHERE model=?", (index_tag(cfg),))}
    keep = [i for i, v in enumerate(res["ids"]) if v in active]
    ids = [res["ids"][i] for i in keep]
    n = len(ids)
    if n < 6:
        print("Too few summarised videos to cluster. Run summarize + embed first.")
        return
    X = np.asarray(res["embeddings"], dtype="float32")[keep]
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    if not k:
        hi = min(k_max, n - 1)
        lo = min(k_min, hi)
        best, best_s = lo, -1.0
        for kk in range(lo, hi + 1, 2):
            km = KMeans(n_clusters=kk, n_init=5, random_state=0).fit(X)
            s = silhouette_score(X, km.labels_, metric="cosine")
            print(f"  k={kk:>2}  silhouette={s:.3f}")
            if s > best_s:
                best, best_s = kk, s
        k = best
        print(f"Chosen k={k} (override with --k).")
    km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(X)
    labels = km.labels_
    dist = np.linalg.norm(X - km.cluster_centers_[labels], axis=1)

    order = np.argsort(-np.bincount(labels, minlength=k))  # biggest category gets id 1
    remap = {int(old): new + 1 for new, old in enumerate(order)}

    info = {}
    for vid, title, data in con.execute(
            "SELECT v.video_id, v.title, s.data FROM videos v JOIN summaries s ON s.video_id=v.video_id"):
        info[vid] = (title or vid, json.loads(data)["tags"])

    con.execute("DELETE FROM categories")
    con.execute("DELETE FROM video_category")
    used: list[str] = []
    for old in order:
        old = int(old)
        members = [i for i in range(n) if labels[i] == old]
        members.sort(key=lambda i: dist[i])
        lines = []
        for i in members[:20]:
            title, tags = info.get(ids[i], (ids[i], []))
            lines.append(f"- {title} [{', '.join(tags[:5])}]")
        user = (
            "These videos form one cluster from a personal YouTube Watch Later list.\n\n"
            + "\n".join(lines)
            + "\n\nGive the cluster a short, specific category name (2-5 words, Title Case) and a "
              "one-sentence description of what unites the videos. Avoid vague names such as "
              "'Miscellaneous', 'Videos' or 'General'."
              + (f" These names are already taken, pick something distinct: {'; '.join(used)}." if used else "")
              + ' Return JSON with keys "name" and "description".'
        )
        try:
            d = llm_json(cfg, "You name and describe topic clusters. Respond with ONLY JSON.", user,
                         validate=lambda x: {"name": str(x["name"]).strip(),
                                             "description": str(x.get("description", "")).strip()},
                         num_predict=200)
        except Exception:
            d = {"name": f"Cluster {remap[old]}", "description": ""}
        name = d["name"] or f"Cluster {remap[old]}"
        if name in used:
            name = f"{name} ({remap[old]})"
        used.append(name)
        con.execute("INSERT INTO categories(id,name,description) VALUES (?,?,?)",
                    (remap[old], name, d["description"]))
        con.executemany("INSERT INTO video_category VALUES (?,?)",
                        [(ids[i], remap[old]) for i in members])
        con.commit()
    print_categories(con)


def print_categories(con) -> None:
    print("\nCategories")
    for cid, name, desc, cnt in con.execute(
            """SELECT c.id, c.name, c.description, COUNT(vc.video_id) FROM categories c
               LEFT JOIN video_category vc ON vc.category_id=c.id GROUP BY c.id ORDER BY c.id"""):
        print(f"  {cid:>2}. {name} ({cnt})  {desc}")


# --------------------------------------------------------------------------- stage: category summaries

CAT_SYS = ("You write study guides for a personal collection of YouTube videos. Use only the information "
           "given, and refer to videos by their exact titles.")


def batch_items(items: list[str], budget: int) -> list[list[str]]:
    batches, cur, n = [], [], 0
    for it in items:
        if cur and n + len(it) > budget:
            batches.append(cur)
            cur, n = [], 0
        cur.append(it)
        n += len(it)
    if cur:
        batches.append(cur)
    return batches


def stage_catsummary(cfg: Cfg, redo: bool = False) -> None:
    con = connect(cfg)
    cats = con.execute("SELECT id, name, description FROM categories"
                       + ("" if redo else " WHERE summary IS NULL") + " ORDER BY id").fetchall()
    budget = min((ctx_for(cfg) - 3000) * 3, 40_000)  # long inputs degrade a 9B model; batch instead
    for cid, name, desc in tqdm(cats, desc="category summaries"):
        items = []
        for title, data in con.execute(
                """SELECT v.title, s.data FROM video_category vc
                   JOIN videos v ON v.video_id=vc.video_id JOIN summaries s ON s.video_id=vc.video_id
                   WHERE vc.category_id=? ORDER BY v.position""", (cid,)):
            d = json.loads(data)
            items.append(f"- {title}: {d['summary']} (tags: {', '.join(d['tags'][:5])})")
        if not items:
            continue
        if sum(len(i) for i in items) > budget:  # hierarchical: notes per batch, then final guide
            notes = []
            for b in batch_items(items, budget):
                notes.append(llm(cfg, CAT_SYS,
                                 "Condense these video summaries into themed bullet notes. Keep every "
                                 "exact video title next to the theme it supports.\n\n" + "\n".join(b),
                                 num_predict=1200))
            material = "\n\n".join(notes)
        else:
            material = "\n".join(items)
        user = (
            f"Category: {name}. {desc}\nNumber of videos: {len(items)}\n\n{material}\n\n"
            "Write Markdown with exactly these sections:\n"
            "## Overview\nOne paragraph on what this collection covers.\n"
            "## Main themes\n4-7 themes. For each: a bold name, 1-2 sentences, and the exact titles of "
            "the videos that belong to it.\n"
            "## Start here\n3-5 videos to watch first, one line each on why.\n"
            "## Overlap\nVideos that largely repeat each other, if any (omit the section if none)."
        )
        summary = llm(cfg, CAT_SYS, user, temperature=0.3, num_predict=1500)
        con.execute("UPDATE categories SET summary=? WHERE id=?", (summary, cid))
        con.commit()


# --------------------------------------------------------------------------- stage: export

def stage_export(cfg: Cfg, transcripts: bool = False) -> None:
    con = connect(cfg)
    out = Path(cfg.out)
    (out / "categories").mkdir(parents=True, exist_ok=True)
    cats = con.execute("SELECT id, name, description, summary FROM categories ORDER BY id").fetchall()
    if not cats:
        sys.exit("No categories yet. Run categorize first.")

    index = ["# Watch Later index\n"]
    csv_rows = []
    for cid, name, desc, summary in cats:
        vids = con.execute(
            """SELECT v.video_id, v.title, v.channel, v.duration, s.data FROM video_category vc
               JOIN videos v ON v.video_id=vc.video_id JOIN summaries s ON s.video_id=vc.video_id
               WHERE vc.category_id=? ORDER BY v.position""", (cid,)).fetchall()
        fname = f"{cid:02d}-{slugify(name)}.md"
        lines = [f"# {name}\n", f"{desc}\n", f"{len(vids)} videos.\n", summary or "", "\n## Videos\n"]
        for vid, title, channel, dur, data in vids:
            d = json.loads(data)
            mins = f"{round(dur / 60)} min" if dur else "? min"
            lines += [f"### {title}", f"{yt_url(vid)} | {channel or ''} | {mins} | {d['type']} | {d['level']}",
                      f"Tags: {', '.join(d['tags'])}\n", d["summary"] + "\n"]
            lines += [f"- {kp}" for kp in d["key_points"]] + [""]
            csv_rows.append([vid, yt_url(vid), title, channel, mins, name, "; ".join(d["tags"]), d["summary"]])
        (out / "categories" / fname).write_text("\n".join(lines), encoding="utf-8")
        index.append(f"- [{name}](categories/{fname}) ({len(vids)}): {desc}")
    (out / "index.md").write_text("\n".join(index), encoding="utf-8")
    with open(out / "all_videos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "url", "title", "channel", "duration", "category", "tags", "summary"])
        w.writerows(csv_rows)
    print(f"Wrote {out}/index.md, {len(cats)} category files, all_videos.csv")

    if transcripts:  # raw transcripts bundled for NotebookLM (limit: 500k words per source)
        nb = out / "notebooklm"
        nb.mkdir(exist_ok=True)
        cap = 350_000
        for cid, name, _, _ in cats:
            part, words, buf = 1, 0, []

            def flush():
                nonlocal part, words, buf
                if buf:
                    (nb / f"{cid:02d}-{slugify(name)}-transcripts-{part}.txt").write_text(
                        "\n\n".join(buf), encoding="utf-8")
                    part += 1
                    words, buf = 0, []

            for vid, title, text in con.execute(
                    """SELECT v.video_id, v.title, t.text FROM video_category vc
                       JOIN videos v ON v.video_id=vc.video_id JOIN transcripts t ON t.video_id=vc.video_id
                       WHERE vc.category_id=? AND t.status='ok' ORDER BY v.position""", (cid,)):
                n = len(text.split())
                if buf and words + n > cap:
                    flush()
                buf.append(f"=== {title} | {yt_url(vid)} ===\n{text}")
                words += n
            flush()
        print(f"Wrote NotebookLM transcript bundles to {nb}/")


# --------------------------------------------------------------------------- export: Obsidian vault

USER_MARK = "<!-- user-notes: everything below this line is kept on re-export -->"
MANAGED_KEYS = {"title", "video_id", "url", "channel", "duration_min", "type", "level",
                "category", "tags", "watched", "rating", "generated_by", "date_published",
                "date_processed", "status", "transcript_language", "transcript_source",
                "schema_version"}
_BAD_FILENAME = re.compile(r'[\\/:*?"<>|#^\[\]]+')

DASHBOARD = """# Watch Later Dashboard

Needs the **Dataview** community plugin (Settings > Community plugins). This note is created once and
never overwritten, so edit the queries freely. Tick `watched` in a video's properties to move it between lists.

## Unwatched, shortest first
```dataview
TABLE category, channel, duration_min AS "min", level
FROM #watchlater
WHERE !watched
SORT duration_min ASC
LIMIT 50
```

## Unwatched beginner material
```dataview
TABLE category, channel, duration_min AS "min"
FROM #watchlater
WHERE !watched AND level = "beginner"
SORT duration_min ASC
```

## Watched, best rated first
```dataview
TABLE category, rating
FROM #watchlater
WHERE watched
SORT rating DESC
```
"""


def note_name(title: str) -> str:
    """Filename-safe, wikilink-safe note name (Obsidian forbids \\ / : * ? " < > | # ^ [ ] in links)."""
    s = _BAD_FILENAME.sub(" ", title or "")
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s[:80].rstrip(" .") or "untitled"


def obs_tag(t: str) -> str:
    t = re.sub(r"[^\w/\-]+", "-", t.strip().lower(), flags=re.U).strip("-")
    return "" if (not t or t.isdigit()) else t


def yq(s) -> str:
    """YAML double-quoted scalar (a JSON string is valid YAML)."""
    return json.dumps("" if s is None else str(s), ensure_ascii=False)


def extra_props(fm_txt: str) -> list[str]:
    """Frontmatter properties the user added themselves (everything we don't manage)."""
    lines = fm_txt.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        m = re.match(r"([\w-]+):", lines[i])
        j = i + 1
        while j < len(lines) and lines[j].startswith((" ", "\t", "- ")):
            j += 1
        if m and m.group(1) not in MANAGED_KEYS:
            out.extend(lines[i:j])
        i = j
    return out


GENERATED_FLAG = "generated_by: watchlater-rag"
DEFAULT_TAIL = "## My notes\n\n"
SCHEMA_VERSION = 2


class NoteConflict(Exception):
    """An existing note can't be regenerated without risking the user's content."""


def atomic_write(path: Path, text: str) -> bool:
    """Write via a temp file in the same folder + os.replace, so a crash or a full disk can never leave a
    truncated note at `path`. Returns False (and writes nothing) when the content is unchanged."""
    data = text.encode("utf-8")
    try:
        if path.read_bytes() == data:
            return False
    except FileNotFoundError:
        pass
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".wl-", suffix=".tmp",
                                         delete=False) as out:
            tmp = Path(out.name)
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        tmp = None
        return True
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _load_frontmatter(fm_txt: str, name: str) -> dict:
    """Parse frontmatter with a real YAML parser; reject malformed YAML and duplicate keys."""
    try:
        import yaml
    except ImportError:  # chromadb depends on PyYAML, so this is only a safety net
        out: dict = {}
        w = re.search(r"^watched:[ \t]*(\S+)", fm_txt, flags=re.M)
        r = re.search(r"^rating:[ \t]*(\d+(?:\.\d+)?)", fm_txt, flags=re.M)
        if w:
            out["watched"] = w.group(1).strip("\"'").lower() == "true"
        if r:
            out["rating"] = float(r.group(1))
        return out

    class UniqueLoader(yaml.SafeLoader):
        pass

    def no_dupes(loader, node, deep=False):
        keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
        dup = sorted({str(k) for k in keys if keys.count(k) > 1})
        if dup:
            raise yaml.constructor.ConstructorError(None, None, f"duplicate keys {dup}", node.start_mark)
        return yaml.SafeLoader.construct_mapping(loader, node, deep)

    UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, no_dupes)
    try:
        d = yaml.load(fm_txt, Loader=UniqueLoader)
    except yaml.YAMLError as e:
        raise NoteConflict(f"{name}: frontmatter is not valid YAML ({str(e).splitlines()[0]})")
    if not isinstance(d, dict):
        raise NoteConflict(f"{name}: frontmatter is not a mapping")
    return d


def parse_note(path: Path):
    """None if the note doesn't exist, else (watched 'true'|'false', rating str, extra frontmatter lines,
    text after the user-notes marker). Raises NoteConflict when regenerating could lose user content."""
    try:
        txt = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError as e:
        raise NoteConflict(f"{path.name}: not valid UTF-8 ({e})")
    m = re.match(r"---\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", txt, flags=re.S)
    if not m or GENERATED_FLAG not in m.group(1):
        raise NoteConflict(f"{path.name}: exists but was not generated by this tool")
    props = _load_frontmatter(m.group(1), path.name)
    lines = txt.splitlines(keepends=True)
    pos = [i for i, ln in enumerate(lines) if ln.rstrip("\r\n") == USER_MARK]
    if len(pos) != 1:
        raise NoteConflict(f"{path.name}: expected exactly one user-notes marker line, found {len(pos)}")
    w = props.get("watched")
    watched = "true" if (w is True or str(w).strip().lower() in ("true", "yes")) else "false"
    r = props.get("rating")
    rating = str(r) if isinstance(r, (int, float)) and not isinstance(r, bool) else ""
    return watched, rating, extra_props(m.group(1)), "".join(lines[pos[0] + 1:])


def publish_note(path: Path, generated: str, tail: str) -> bool:
    return atomic_write(path, f"{generated.rstrip()}\n\n{USER_MARK}\n{tail}")


def write_generated(path: Path, text: str) -> bool:
    """Fully generated notes (hubs, index, evidence): never overwrite a note we didn't create."""
    if path.exists():
        head = path.read_text(encoding="utf-8", errors="replace")[:600]
        if GENERATED_FLAG not in head:
            raise NoteConflict(f"{path.name}: exists but was not generated by this tool")
    return atomic_write(path, text)


def iso_date(u) -> str:
    u = (u or "").strip()
    return f"{u[:4]}-{u[4:6]}-{u[6:8]}" if len(u) == 8 and u.isdigit() else ""


def evidence_blocks(segs, max_seconds: int = 180, max_words: int = 350):
    """Group timed caption segments into readable sections -> [(start, end, text)]."""
    blocks, cur, words, start = [], [], 0, None
    for s_start, text in segs:
        if start is None:
            start = s_start
        cur.append(text)
        words += len(text.split())
        if s_start - start >= max_seconds or words >= max_words:
            blocks.append((start, s_start, " ".join(cur)))
            cur, words, start = [], 0, None
    if cur:
        blocks.append((start, segs[-1][0], " ".join(cur)))
    return blocks


def render_video_note(vid, title, channel, mins, d, cat_stem, published, processed, lang, tsrc,
                      status, watched, rating, extras) -> str:
    tags = list(dict.fromkeys(["watchlater"] + [t for t in (obs_tag(x) for x in d["tags"]) if t]))
    fm = ["---",
          f"title: {yq(title)}",
          f"video_id: {yq(vid)}",
          f"url: {yq(yt_url(vid))}",
          f"channel: {yq(channel)}",
          f"duration_min: {mins}",
          f"date_published: {published}".rstrip(),
          f"date_processed: {processed}".rstrip(),
          f"status: {yq(status)}",
          f"transcript_language: {yq(lang)}",
          f"transcript_source: {yq(tsrc)}",
          f"type: {yq(d['type'])}",
          f"level: {yq(d['level'])}",
          f"category: {yq('[[' + cat_stem + ']]')}",
          "tags:"]
    fm += [f"  - {yq(t)}" for t in tags]
    fm += [f"watched: {watched}", f"rating: {rating}".rstrip(), f"schema_version: {SCHEMA_VERSION}",
           GENERATED_FLAG]
    fm += extras
    fm += ["---", ""]
    anchors = d.get("anchors") or []
    kps = []
    for i, kp in enumerate(d["key_points"]):
        ts = anchors[i] if i < len(anchors) else None
        kps.append(f"- {kp}" + (f" [▶ {fmt_ts(ts)}]({yt_url(vid, ts)})" if ts is not None else ""))
    body = [f"# {title}", "",
            f"[Watch on YouTube]({yt_url(vid)}) · {channel or 'unknown channel'} · "
            f"{mins} min · {d['type']} · {d['level']}",
            "", "## Summary", d["summary"], "", "## Key points"] + (kps or ["- (none)"])
    return "\n".join(fm + body)


def render_evidence(vid, title, stem, segs, lang, tsrc) -> str:
    alias = re.sub(r"[\[\]|]", " ", title).strip()
    fm = ["---", "type: evidence", f"video_id: {yq(vid)}", f"source_note: {yq('[[' + stem + ']]')}",
          f"transcript_language: {yq(lang)}", f"transcript_source: {yq(tsrc)}",
          f"schema_version: {SCHEMA_VERSION}", GENERATED_FLAG, "---", ""]
    body = [f"# Transcript: {title}", "",
            f"Source note: [[{stem}|{alias}]] · [Watch on YouTube]({yt_url(vid)})", ""]
    for start, end, text in evidence_blocks(segs):
        body += [f"## {fmt_ts(start)}–{fmt_ts(end)}", f"[▶ {fmt_ts(start)}]({yt_url(vid, start)})", "", text, ""]
    return "\n".join(fm + body)


def stage_export_obsidian(cfg: Cfg, vault: str, evidence: bool = False) -> int:
    """One-way export SQLite -> Markdown. Safe to re-run:
    - every file is written atomically and untouched when its content is unchanged;
    - a video note keeps `watched`, `rating`, your own properties and everything below the user-notes
      marker; an ambiguous note (marker missing/duplicated, bad YAML, not ours) is SKIPPED and reported,
      never overwritten;
    - every summarised video is exported; ones not in a category land in the Inbox hub.
    Returns the number of conflicts (0 = clean)."""
    con = connect(cfg)
    root = Path(vault)
    cat_dir, vid_dir, ev_dir = root / "Categories", root / "Videos", root / "Evidence"
    for d in [cat_dir, vid_dir, root / "My notes"] + ([ev_dir] if evidence else []):
        d.mkdir(parents=True, exist_ok=True)

    cats = con.execute("SELECT id, name, description, summary FROM categories ORDER BY id").fetchall()
    rows = con.execute(
        """SELECT v.video_id, v.title, v.channel, v.duration, v.upload_date, s.data, s.created_at,
                  t.lang, t.source, vc.category_id
           FROM summaries s JOIN videos v ON v.video_id=s.video_id
           LEFT JOIN transcripts t ON t.video_id=s.video_id
           LEFT JOIN video_category vc ON vc.video_id=s.video_id
           ORDER BY v.position""").fetchall()
    if not rows:
        sys.exit("No summarised videos yet. Run summarize first.")

    cat_info = {cid: (name, desc, summary) for cid, name, desc, summary in cats}
    by_cat: dict[int, list] = {}
    for r in rows:
        by_cat.setdefault(r[9] if r[9] in cat_info else 0, []).append(r)
    if 0 in by_cat:
        cat_info[0] = ("Inbox", "Summarised videos that are not in a category yet. Run categorize to place them.", "")
    order = [c for c in sorted(cat_info) if c != 0] + ([0] if 0 in by_cat else [])

    cat_file: dict[int, str] = {}  # link-safe hub names, unique even on a case-insensitive filesystem
    taken: set[str] = set()
    for cid in order:
        nm = note_name(cat_info[cid][0])
        if nm.lower() in taken:
            nm = f"{nm} {cid}"
        taken.add(nm.lower())
        cat_file[cid] = nm

    existing: dict[str, list[Path]] = {}  # keep existing filenames so links and your edits survive
    for p in vid_dir.glob("*.md"):
        m = re.search(r"\(([\w-]{11})\)\.md$", p.name)
        if m:
            existing.setdefault(m.group(1), []).append(p)

    conflicts: list[str] = []
    written = unchanged = 0
    counts: dict[int, int] = {}
    for cid in order:
        name, desc, summary = cat_info[cid]
        link_for: dict[str, str] = {}
        listing: list[str] = []
        for vid, title, channel, dur, upload, data, created, lang, tsrc, _c in by_cat.get(cid, []):
            title = title or vid
            d = json.loads(data)
            paths = existing.get(vid, [])
            skip = False
            state = None
            if len(paths) > 1:
                conflicts.append(f"{vid}: {len(paths)} notes claim this video ID: "
                                 + ", ".join(p.name for p in paths))
                skip = True
            path = paths[0] if paths else vid_dir / f"{note_name(title)} ({vid}).md"
            if not skip:
                try:
                    state = parse_note(path)
                except NoteConflict as e:
                    conflicts.append(str(e))
                    skip = True
            watched, rating, extras, tail = state if state else ("false", "", [], DEFAULT_TAIL)
            mins = round(dur / 60) if dur else 0
            alias = re.sub(r"[\[\]|]", " ", title).strip()
            link_for[title] = f"[[{path.stem}|{alias}]]"
            if not skip:
                generated = render_video_note(
                    vid, title, channel, mins, d, cat_file[cid], iso_date(upload), (created or "")[:10],
                    lang, tsrc, "inbox" if cid == 0 else "summarized", watched, rating, extras)
                if publish_note(path, generated, tail):
                    written += 1
                else:
                    unchanged += 1
                if evidence:
                    seg_row = con.execute("SELECT segments FROM transcripts WHERE video_id=? AND status='ok'",
                                          (vid,)).fetchone()
                    if seg_row and seg_row[0]:
                        try:
                            write_generated(ev_dir / f"{path.stem} - transcript.md",
                                            render_evidence(vid, title, path.stem, json.loads(seg_row[0]),
                                                            lang, tsrc))
                        except NoteConflict as e:
                            conflicts.append(str(e))
            listing.append(f"- [{'x' if watched == 'true' else ' '}] {link_for[title]} · {channel or ''} "
                           f"· {mins} min")
        counts[cid] = len(by_cat.get(cid, []))

        # hub note: the LLM guide, with exact video titles turned into wikilinks
        text = summary or ""
        stash: list[str] = []
        for t in sorted(link_for, key=len, reverse=True):
            if len(t) >= 12 and t in text:
                text = text.replace(t, f"\x00{len(stash)}\x00")
                stash.append(link_for[t])
        text = re.sub(r"\x00(\d+)\x00", lambda m: stash[int(m.group(1))], text)
        hub = ["---", "type: category", f"video_count: {counts[cid]}", GENERATED_FLAG, "---",
               f"# {name}", "", f"> {desc}", "", text, "", "## All videos", ""] + listing
        try:
            write_generated(cat_dir / f"{cat_file[cid]}.md", "\n".join(hub) + "\n")
        except NoteConflict as e:
            conflicts.append(str(e))

    # hubs from an earlier clustering that no longer exist: move aside, never delete
    keep = {f"{n}.md" for n in cat_file.values()}
    for p in cat_dir.glob("*.md"):
        if p.name not in keep and GENERATED_FLAG in p.read_text(encoding="utf-8", errors="replace")[:600]:
            (cat_dir / "_stale").mkdir(exist_ok=True)
            p.replace(cat_dir / "_stale" / p.name)

    idx = ["---", GENERATED_FLAG, "---", "# Watch Later", "",
           f"{sum(counts.values())} videos in {len(order)} categories. Queries: [[Watch Later Dashboard]].", ""]
    idx += [f"- [[{cat_file[cid]}]] ({counts[cid]}): {cat_info[cid][1]}" for cid in order]
    try:
        write_generated(root / "Watch Later Index.md", "\n".join(idx) + "\n")
    except NoteConflict as e:
        conflicts.append(str(e))
    dash = root / "Watch Later Dashboard.md"
    if not dash.exists():
        atomic_write(dash, DASHBOARD)

    total = con.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
    print(f"Video notes: {written} written, {unchanged} unchanged, "
          f"{len(by_cat.get(0, []))} in Inbox. Hubs in {cat_dir}/")
    if total > sum(counts.values()):
        print(f"{total - sum(counts.values())} videos have no summary yet (see `status`).")
    if conflicts:
        print(f"\n{len(conflicts)} CONFLICT(S): these files were NOT modified:")
        for c in conflicts[:25]:
            print("  -", c)
        print("Fix each (restore the marker line / rename the stray file / repair the YAML), then re-run.")
    return len(conflicts)


# --------------------------------------------------------------------------- chat (RAG)

_RERANKER = None


def rerank_scores(query: str, docs: list[str]) -> list[float]:
    global _RERANKER
    if _RERANKER is None:
        from sentence_transformers import CrossEncoder
        _RERANKER = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=1024)
    return [float(s) for s in _RERANKER.predict([(query, d) for d in docs])]


CHAT_SYS = (
    "You answer questions about the user's personal YouTube Watch Later collection using ONLY the "
    "context provided.\n"
    "- Cite evidence inline with the labels given, e.g. [T3] or [S1]. [S#] are video-level summaries "
    "(good for broad questions and recommendations); [T#] are transcript excerpts with timestamps "
    "(good for specifics).\n"
    "- If the context does not contain the answer, say so plainly and suggest how to rephrase. "
    "Never invent videos, quotes or timestamps.\n"
    "- When recommending videos, name them by title. Be concise and concrete."
)


def retrieve(cfg, con, chunks, vsum, query, cat_id, use_rerank, top, n_sums=5, n_chunks=30, per_video=3):
    qe = embed_texts(cfg, [query])[0]
    # only serve vectors SQLite marks as current: a replaced transcript's old chunks never reach the answer
    tag = index_tag(cfg)
    act_chunks = {r[0] for r in con.execute(
        "SELECT video_id FROM chunks_done WHERE model=? AND n_chunks>0", (tag,))}
    act_sums = {r[0] for r in con.execute("SELECT video_id FROM sumvec_done WHERE model=?", (tag,))}
    if cat_id is not None:
        in_cat = {r[0] for r in con.execute(
            "SELECT video_id FROM video_category WHERE category_id=?", (cat_id,))}
        act_chunks &= in_cat
        act_sums &= in_cat
    if not act_chunks and not act_sums:
        return "", {}
    empty = {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    sres = (vsum.query(query_embeddings=[qe], n_results=n_sums,
                       where={"video_id": {"$in": sorted(act_sums)}}) if act_sums else empty)
    cres = (chunks.query(query_embeddings=[qe], n_results=n_chunks,
                         where={"video_id": {"$in": sorted(act_chunks)}}) if act_chunks else empty)

    cands = [{"text": d, "meta": m, "score": 1 - dist}
             for d, m, dist in zip(cres["documents"][0], cres["metadatas"][0], cres["distances"][0])]
    if use_rerank and cands:
        for c, s in zip(cands, rerank_scores(query, [c["text"] for c in cands])):
            c["score"] = s
    cands.sort(key=lambda c: -c["score"])
    picked, seen = [], {}
    for c in cands:  # stop one long video from flooding the context
        v = c["meta"]["video_id"]
        if seen.get(v, 0) >= per_video:
            continue
        seen[v] = seen.get(v, 0) + 1
        picked.append(c)
        if len(picked) >= top:
            break

    sources: dict[str, tuple[str, str]] = {}
    parts = ["VIDEO SUMMARIES:"]
    for i, (doc, m) in enumerate(zip(sres["documents"][0], sres["metadatas"][0]), 1):
        sources[f"S{i}"] = (m["title"], yt_url(m["video_id"]))
        parts.append(f"[S{i}] {doc}")
    parts.append("\nTRANSCRIPT EXCERPTS:")
    for i, c in enumerate(picked, 1):
        m = c["meta"]
        sources[f"T{i}"] = (f"{m['title']} @ {fmt_ts(m['start'])}", yt_url(m["video_id"], m["start"]))
        parts.append(f"[T{i}] {m['title']} (@{fmt_ts(m['start'])}): {c['text']}")
    return "\n".join(parts), sources


def condense(cfg: Cfg, history: list[tuple[str, str]], q: str) -> str:
    if not history:
        return q
    convo = "\n".join(f"User: {u}\nAssistant: {a[:500]}" for u, a in history[-3:])
    out = llm(cfg, "Rewrite the user's latest message as a standalone search query that includes any "
                   "context needed from the conversation. Output only the query.",
              f"Conversation:\n{convo}\n\nLatest message: {q}", temperature=0.0, num_predict=80)
    return out.strip().strip('"') or q


def cmd_chat(cfg: Cfg, use_rerank: bool, top: int) -> None:
    cfg = replace(cfg, num_ctx=cfg.chat_ctx)  # chat prompts are ~8k tokens; no need for the big window
    con = connect(cfg)
    client = chroma_client(cfg)
    chunk_name, sum_name = index_names(cfg)
    chunks = client.get_collection(chunk_name)
    vsum = client.get_collection(sum_name)
    cat_id = None
    history: list[tuple[str, str]] = []
    print("Commands: /cats  /cat <id|all>  /summary <id>  /clear  /quit")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/clear":
            history = []
            continue
        if q == "/cats":
            print_categories(con)
            continue
        if q.startswith("/cat"):
            arg = q.split()[1:] or ["all"]
            cat_id = None if arg[0] == "all" else int(arg[0])
            print("scope:", "all videos" if cat_id is None else f"category {cat_id}")
            continue
        if q.startswith("/summary"):
            row = con.execute("SELECT name, summary FROM categories WHERE id=?",
                              (int(q.split()[1]),)).fetchone()
            print(f"# {row[0]}\n{row[1]}" if row else "no such category")
            continue

        standalone = condense(cfg, history, q)
        context, sources = retrieve(cfg, con, chunks, vsum, standalone, cat_id, use_rerank, top)
        if not context:
            print("nothing indexed for that scope")
            continue
        messages = [{"role": "system", "content": CHAT_SYS}]
        for u, a in history[-3:]:
            messages += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        messages.append({"role": "user", "content": f"CONTEXT\n{context}\n\nQUESTION: {q}"})
        answer = llm_chat(cfg, messages, temperature=0.3, num_predict=900)
        print("\n" + answer)
        used = sorted(set(re.findall(r"\[((?:S|T)\d+)\]", answer)))
        if used:
            print("\nSources:")
            for lab in used:
                if lab in sources:
                    print(f"  [{lab}] {sources[lab][0]}  {sources[lab][1]}")
        history.append((q, answer))


# --------------------------------------------------------------------------- status

def pipeline_pending(con, cfg: Cfg) -> dict[str, int]:
    """What a fully successful run would have finished. Anything non-zero means the run is INCOMPLETE."""
    tag = index_tag(cfg)

    def q(sql, *a):
        return con.execute(sql, a).fetchone()[0]

    return {
        "videos with no transcript attempt":
            q("SELECT COUNT(*) FROM videos v LEFT JOIN transcripts t ON t.video_id=v.video_id "
              "WHERE t.video_id IS NULL"),
        "transcripts without a summary":
            q("SELECT COUNT(*) FROM transcripts t LEFT JOIN summaries s ON s.video_id=t.video_id "
              "WHERE t.status='ok' AND s.video_id IS NULL"),
        "transcripts not embedded":
            q("SELECT COUNT(*) FROM transcripts t LEFT JOIN chunks_done c ON c.video_id=t.video_id "
              "WHERE t.status='ok' AND c.model IS NOT ?", tag),
        "summaries not embedded":
            q("SELECT COUNT(*) FROM summaries s LEFT JOIN sumvec_done d ON d.video_id=s.video_id "
              "WHERE d.model IS NOT ?", tag),
    }


def stage_status(cfg: Cfg) -> None:
    con = connect(cfg)

    def one(sql, *a):
        return con.execute(sql, a).fetchone()[0]

    print(f"videos:            {one('SELECT COUNT(*) FROM videos')}")
    for status, n in con.execute("SELECT status, COUNT(*) FROM transcripts GROUP BY status"):
        print(f"  transcripts {status:<15} {n}")
    gave_up = one("SELECT COUNT(*) FROM transcripts WHERE status IN ('no_captions','whisper_failed') "
                  "AND whisper_attempts >= 3")
    if gave_up:
        print(f"  ({gave_up} have used up their Whisper attempts; see `whisper --max-attempts`)")
    print(f"summaries:         {one('SELECT COUNT(*) FROM summaries')}")
    stale = sum(1 for fp, model, text in con.execute(
        "SELECT s.fingerprint, s.model, t.text FROM summaries s JOIN transcripts t ON t.video_id=s.video_id")
        if fp != summary_fp(text or "") or model != cfg.llm)
    if stale:
        print(f"  {stale} stale (transcript, prompt version or model changed): `summarize --refresh-stale`")
    tag = index_tag(cfg)
    print(f"chunks embedded:   {one('SELECT COUNT(*) FROM chunks_done WHERE model=?', tag)}   (index {tag})")
    print(f"summary vectors:   {one('SELECT COUNT(*) FROM sumvec_done WHERE model=?', tag)}")
    print(f"categories:        {one('SELECT COUNT(*) FROM categories')}")
    uncat = one("SELECT COUNT(*) FROM summaries s LEFT JOIN video_category vc ON vc.video_id=s.video_id "
                "WHERE vc.video_id IS NULL")
    if uncat:
        print(f"  {uncat} summarised videos are not in a category (they export to the Inbox hub)")
    pend = {k: v for k, v in pipeline_pending(con, cfg).items() if v}
    if pend:
        print("pending work:      " + "; ".join(f"{v} {k}" for k, v in pend.items()))


# --------------------------------------------------------------------------- compare models

STOPWORDS = set("""
about actually after again always another because before being between could different doing example
every getting going gonna however little looking making maybe never other people question really right
second should something still thing things think those through wanted would where which while there their
these thanks thank welcome basically probably everything anything understand important number called
started whatever okay yeah first
""".split())


def top_terms(text: str, k: int = 20) -> list[str]:
    """Most frequent content words in a transcript: a rough stand-in for 'the terms this video is about'."""
    counts: dict[str, int] = {}
    for w in re.findall(r"[A-Za-z][A-Za-z0-9_+#.-]{4,}", text.lower()):
        w = w.strip(".-")
        if len(w) >= 5 and w not in STOPWORDS:
            counts[w] = counts.get(w, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    return [w for w, c in ranked[:k] if c >= 3]


def term_recall(terms: list[str], d: dict) -> float | None:
    if not terms:
        return None
    blob = " ".join([d["summary"], *d["key_points"], *d["tags"]]).lower()
    return sum(1 for t in terms if t in blob) / len(terms)


def stage_compare(cfg: Cfg, models: list[str], n: int, seed: int) -> None:
    """Same prompts, same random videos, several models -> out/compare_models.md (side by side).
    Nothing is written to the database."""
    con = connect(cfg)
    rows = con.execute(
        """SELECT v.video_id, v.title, v.channel, v.duration, t.text FROM videos v
           JOIN transcripts t ON t.video_id=v.video_id
           WHERE t.status='ok' AND LENGTH(t.text) > 3000""").fetchall()
    if not rows:
        sys.exit("No usable transcripts yet. Run transcripts first.")
    random.Random(seed).shuffle(rows)
    rows = rows[:n]
    terms = [top_terms(r[4]) for r in rows]

    results: dict[str, list[dict]] = {}
    for m in models:
        mcfg = replace(cfg, llm=m)
        limit = (ctx_for(mcfg) - 2500) * 3
        print(f"\n== {m} (context {ctx_for(mcfg)}) ==")
        results[m] = []
        for i, (vid, title, channel, dur, text) in enumerate(rows, 1):
            t0 = time.time()
            try:
                d, err = summarize_video(mcfg, title or vid, channel, dur, text), None
            except Exception as e:
                d, err = None, str(e)[:200]
            results[m].append({"secs": time.time() - t0, "d": d, "err": err,
                               "parts": 1 if len(text) <= limit else -(-len(text) // limit),
                               "recall": term_recall(terms[i - 1], d) if d else None})
            print(f"  {i}/{len(rows)}  {results[m][-1]['secs']:.0f}s" + ("" if d else "  FAILED"))
        unload_ollama(mcfg)  # free VRAM before the next model loads

    def avg(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    def fmt(x, pct=False):
        if x is None:
            return "-"
        return f"{x * 100:.0f}%" if pct else f"{x:.1f}"

    lines = ["# Model comparison", "",
             f"{len(rows)} random videos (seed {seed}), identical prompts, temperature 0.2, "
             f"presence_penalty {cfg.presence_penalty}. The first video per model includes model load time.", "",
             "Term recall = share of each transcript's 20 most frequent content words that appear in the "
             "summary, key points or tags. A rough proxy for 'does the model keep the technical terms'.", "",
             "| model | context | avg s/video | failures | map-reduce videos | avg key points | avg tags | term recall |",
             "|---|---|---|---|---|---|---|---|"]
    for m in models:
        rs = results[m]
        ok = [r for r in rs if r["d"]]
        lines.append(
            f"| {m} | {ctx_for(replace(cfg, llm=m))} | {fmt(avg([r['secs'] for r in rs]))} | "
            f"{len(rs) - len(ok)} | {sum(1 for r in rs if r['parts'] > 1)} | "
            f"{fmt(avg([len(r['d']['key_points']) for r in ok]))} | "
            f"{fmt(avg([len(r['d']['tags']) for r in ok]))} | "
            f"{fmt(avg([r['recall'] for r in ok]), pct=True)} |")

    for i, (vid, title, channel, dur, text) in enumerate(rows):
        lines += ["", f"## {i + 1}. {title or vid}", "",
                  f"{yt_url(vid)} · {len(text.split())} words · key terms: {', '.join(terms[i][:10]) or 'n/a'}"]
        for m in models:
            r = results[m][i]
            head = f"{r['secs']:.0f}s · {r['parts']} part(s)"
            if r["recall"] is not None:
                head += f" · term recall {fmt(r['recall'], pct=True)}"
            lines += ["", f"### {m}", head]
            if r["d"]:
                d = r["d"]
                lines += ["", d["summary"], ""] + [f"- {kp}" for kp in d["key_points"]]
                lines += ["", f"Tags: {', '.join(d['tags'])}"]
            else:
                lines += ["", f"FAILED: {r['err']}"]

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare_models.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[6:8 + len(models)]))
    print(f"\nWrote {out}/compare_models.md")


# --------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default="wl.sqlite")
    common.add_argument("--chroma", default="chroma_db")
    common.add_argument("--out", default="out")
    common.add_argument("--llm", default=os.getenv("WL_LLM", "qwen3.5:9b"))
    common.add_argument("--embed-model", default=os.getenv("WL_EMBED", "bge-m3"))
    common.add_argument("--host", default=None, help="Ollama host (default: local / OLLAMA_HOST)")
    common.add_argument("--num-ctx", type=int, default=int(os.getenv("WL_CTX", "32768")),
                        help="context for summarize/categorize/catsummary (capped for short-context models)")
    common.add_argument("--chat-ctx", type=int, default=16384, help="context for the chat command")
    common.add_argument("--presence-penalty", type=float, default=float(os.getenv("WL_PRESENCE", "0.0")),
                        help="0.0 keeps names/terms repeatable; Qwen3.5's own default is 1.5")
    common.add_argument("--delay-min", type=float, default=float(os.getenv("WL_DELAY_MIN", "5")),
                        help="min seconds between requests to YouTube (default 5)")
    common.add_argument("--delay-max", type=float, default=float(os.getenv("WL_DELAY_MAX", "10")),
                        help="max seconds between requests to YouTube (default 10)")
    common.add_argument("--batch-size", type=int, default=int(os.getenv("WL_BATCH_SIZE", "50")),
                        help="videos per batch before a longer pause; 0 = no batch pauses (default 50)")
    common.add_argument("--batch-pause", type=float, default=float(os.getenv("WL_BATCH_PAUSE", "600")),
                        help="seconds to pause between batches (default 600)")
    common.add_argument("--keep-alive", default=os.getenv("WL_KEEP_ALIVE", "30m"),
                        help="how long Ollama keeps a model in VRAM after its last request: '5m', '0' = "
                             "unload right after every request (default 30m)")
    common.add_argument("--limit", type=int, default=None, help="process at most N pending items (test with 5)")

    src = argparse.ArgumentParser(add_help=False)
    src.add_argument("--csv", help="Google Takeout 'Watch later videos.csv'")
    src.add_argument("--cookies", help="Netscape cookies.txt exported from your browser")
    src.add_argument("--cookies-from-browser", help="chrome|firefox|edge... (does not work from WSL for Windows browsers)")
    src.add_argument("--playlist", default="WL")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", parents=[common, src])
    p = sub.add_parser("transcripts", parents=[common])
    p.add_argument("--langs", default="en,en-US,en-GB,en-IN,hi")
    p.add_argument("--retry-errors", action="store_true")
    p = sub.add_parser("whisper", parents=[common])
    p.add_argument("--whisper-model", default="large-v3-turbo",
                   help="large-v3-turbo (fast, multilingual) | large-v3 (slower, a bit more accurate)")
    p.add_argument("--include-generated", action="store_true",
                   help="also re-transcribe videos whose captions are YouTube auto-captions")
    p.add_argument("--category", type=int, help="only videos in this category id (after categorize)")
    p.add_argument("--whisper-prompt", default=WHISPER_PROMPT,
                   help="custom vocabulary hint (default: none)")
    p.add_argument("--whisper-tech", action="store_true",
                   help="use the programming/ML vocabulary hint; only for technical videos "
                        "(e.g. with --category N)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--max-minutes", type=int, default=150)
    p.add_argument("--max-attempts", type=int, default=3,
                   help="give up on a video after this many failed Whisper attempts")
    p.add_argument("--cookies")
    p.add_argument("--cookies-from-browser")
    p = sub.add_parser("summarize", parents=[common])
    p.add_argument("--refresh-stale", action="store_true",
                   help="also redo summaries whose transcript, prompt version or model changed")
    sub.add_parser("embed", parents=[common])
    p = sub.add_parser("anchor", parents=[common])
    p.add_argument("--max-distance", type=float, default=0.6,
                   help="cosine distance limit for linking a key point to a transcript chunk (uncalibrated)")
    p = sub.add_parser("categorize", parents=[common])
    p.add_argument("--k", type=int)
    p.add_argument("--k-min", type=int, default=10)
    p.add_argument("--k-max", type=int, default=30)
    p = sub.add_parser("catsummary", parents=[common])
    p.add_argument("--redo", action="store_true")
    p = sub.add_parser("export", parents=[common])
    p.add_argument("--transcripts", action="store_true", help="also write NotebookLM-ready transcript bundles")
    p = sub.add_parser("compare", parents=[common])
    p.add_argument("--models", help="comma-separated Ollama tags (default: <--llm>,gemma2:9b)")
    p.add_argument("--n", type=int, default=5, help="number of random videos")
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("export-obsidian", parents=[common])
    p.add_argument("--vault", default="vault/Watch Later",
                   help="target folder inside your Obsidian vault (created if missing)")
    p.add_argument("--evidence", action="store_true",
                   help="also write one timestamped transcript note per video under Evidence/ "
                        "(large; exclude that folder from Obsidian search if it gets noisy)")
    p = sub.add_parser("chat", parents=[common])
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--top", type=int, default=8)
    sub.add_parser("status", parents=[common])
    sub.add_parser("unload", parents=[common])
    p = sub.add_parser("run", parents=[common, src])
    p.add_argument("--langs", default="en,en-US,en-GB,en-IN,hi")
    p.add_argument("--no-whisper", action="store_true", help="skip the Whisper stage")
    p.add_argument("--whisper-include-generated", action="store_true",
                   help="also redo auto-captions with Whisper (slow: only worth it for technical videos)")
    p.add_argument("--whisper-model", default="large-v3-turbo")
    p.add_argument("--whisper-prompt", default=WHISPER_PROMPT)
    p.add_argument("--whisper-tech", action="store_true",
                   help="use the programming/ML vocabulary hint (only if the whole list is technical)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--compute-type", default="float16")
    p.add_argument("--max-minutes", type=int, default=150)
    p.add_argument("--k", type=int)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    cfg = Cfg(db=args.db, chroma=args.chroma, out=args.out, llm=args.llm, embed_model=args.embed_model,
              host=args.host, num_ctx=args.num_ctx, chat_ctx=args.chat_ctx,
              presence_penalty=args.presence_penalty, limit=args.limit, keep_alive=args.keep_alive,
              delay_min=args.delay_min, delay_max=args.delay_max, batch_size=args.batch_size,
              batch_pause=args.batch_pause)
    if ctx_for(cfg) != cfg.num_ctx:
        print(f"note: {cfg.llm} is capped at {ctx_for(cfg)} tokens of context (requested {cfg.num_ctx}).")
    c = args.cmd
    if c == "list":
        stage_list(cfg, args.csv, args.cookies, args.cookies_from_browser, args.playlist)
    elif c == "transcripts":
        stage_transcripts(cfg, args.langs.split(","), args.retry_errors)
    elif c == "whisper":
        stage_whisper(cfg, args.whisper_model, args.device, args.compute_type, args.max_minutes,
                      args.cookies, args.cookies_from_browser,
                      args.whisper_prompt or (TECH_WHISPER_PROMPT if args.whisper_tech else ""),
                      args.include_generated, args.category, args.max_attempts)
    elif c == "summarize":
        stage_summarize(cfg, args.refresh_stale)
    elif c == "embed":
        stage_embed(cfg)
    elif c == "anchor":
        stage_anchor(cfg, args.max_distance)
    elif c == "categorize":
        stage_categorize(cfg, args.k, args.k_min, args.k_max)
    elif c == "catsummary":
        stage_catsummary(cfg, args.redo)
    elif c == "export":
        stage_export(cfg, args.transcripts)
    elif c == "compare":
        models = [m.strip() for m in args.models.split(",")] if args.models else [cfg.llm, "gemma2:9b"]
        stage_compare(cfg, list(dict.fromkeys(models)), args.n, args.seed)
    elif c == "export-obsidian":
        if stage_export_obsidian(cfg, args.vault, args.evidence):
            sys.exit(3)  # some notes were skipped to protect your content; see the list above
    elif c == "chat":
        try:
            cmd_chat(cfg, args.rerank, args.top)
        finally:
            unload_ollama(cfg)  # free the GPU when you quit chat (it reloads in seconds next time)
    elif c == "status":
        stage_status(cfg)
    elif c == "unload":
        stage_unload(cfg)
    elif c == "run":
        stage_list(cfg, args.csv, args.cookies, args.cookies_from_browser, args.playlist)
        stage_transcripts(cfg, args.langs.split(","))
        if not args.no_whisper:  # before summarize, so Whisper has the GPU to itself
            stage_whisper(cfg, args.whisper_model, args.device, args.compute_type, args.max_minutes,
                          args.cookies, args.cookies_from_browser,
                          args.whisper_prompt or (TECH_WHISPER_PROMPT if args.whisper_tech else ""),
                          args.whisper_include_generated)
        stage_summarize(cfg)
        stage_embed(cfg)
        stage_anchor(cfg)
        stage_categorize(cfg, args.k)
        stage_catsummary(cfg)
        stage_export(cfg)
        unload_ollama(cfg, everything=True)  # an overnight run should not leave models sitting in VRAM
        pending = {k: v for k, v in pipeline_pending(connect(cfg), cfg).items() if v}
        if pending:  # an interrupted or blocked run must not look like a finished one
            print("\nINCOMPLETE: " + "; ".join(f"{v} {k}" for k, v in pending.items())
                  + ".\nRe-run the same command to resume (see `status`).")
            sys.exit(2)
        print("\nDone. Next: export-obsidian, then chat:  python watchlater_rag.py chat")


if __name__ == "__main__":
    main()
