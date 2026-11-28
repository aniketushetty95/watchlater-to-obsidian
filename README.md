# Watch Later RAG

Turns a ~800 video YouTube Watch Later list into a categorised, summarised, chat-able knowledge base, fully local (Ollama + ChromaDB + SQLite + faster-whisper). Built for WSL (Ubuntu) with an RTX 3060 12 GB.

> **Status:** the integrity logic (export safety, transactional transcript commits, stale detection, index reconciliation, Whisper retries) has 24 offline unit tests that pass (`python -m unittest -v`, no network needed). The parts that talk to YouTube, Ollama, Chroma and a GPU have **not** been run end to end by me. Run the 5-video smoke test below before the overnight run and expect small fixes (library versions move fast).

## Pipeline

```
list ─► transcripts ─► whisper ─► summarize ─► embed ─► categorize ─► catsummary ─► export / export-obsidian
                                                │
                                                └────────────► chat
```

| Stage | What it does | Output |
|---|---|---|
| `list` | Reads Watch Later via yt-dlp (needs cookies) or a Google Takeout CSV | `videos` table |
| `transcripts` | Captions via `youtube-transcript-api`, throttled, backs off if blocked | `transcripts` table (with timestamps) |
| `whisper` | GPU speech-to-text for videos with no captions; optionally redoes auto-captions (better on technical terms) | same table, `source='whisper'` |
| `summarize` | Per-video JSON: summary, key points, tags, type, level. Map-reduce only if the transcript exceeds the context window | `summaries` table |
| `embed` | ~300-word overlapping transcript chunks + one vector per video summary, in collections named after the embedding model (`chunks-bge-m3-c1`) | ChromaDB |
| `anchor` | Links each key point to the nearest transcript chunk of the same video (no LLM, so no invented timestamps) | `[▶ 12:34]` links in notes |
| `categorize` | KMeans over summary vectors (k by silhouette), LLM names each cluster | `categories`, `video_category` |
| `catsummary` | Overview / themes / "start here" guide per category | `categories.summary` |
| `export` | Markdown per category, `all_videos.csv`, optional NotebookLM bundles | `out/` |
| `export-obsidian` | One note per video + category hubs in an Obsidian vault | your vault |
| `compare` | Same random videos through several models, side by side | `out/compare_models.md` |
| `unload` | Evicts all Ollama models from VRAM and verifies | GPU memory freed |
| `chat` | RAG chat, optionally scoped to a category, timestamped links | terminal |

Every stage is resumable: re-running only touches pending items. Ctrl+C is safe.

## Setup (WSL Ubuntu)

```bash
# 1. Ollama inside WSL (simplest; avoids Windows<->WSL networking). Re-run the script to update.
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.5:9b        # default LLM, about 6.6 GB
ollama pull bge-m3            # embeddings (multilingual, 8k context)
ollama pull gemma2:9b         # only needed for `compare`

# 2. Python env
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Qwen3.5 notes.** Pull the official tag; do not import Hugging Face GGUFs into Ollama (split text/vision files have failed to load for people). The model reasons before answering by default, so the script sends `think=False` for any `qwen3*` model (needs `ollama>=0.5`) and falls back to the `/no_think` soft switch if the flag is rejected. If summarising is suddenly several times slower than expected, thinking is probably still on. Keep `bge-m3` for embeddings whatever the chat model is.

**Whisper on WSL.** faster-whisper needs CUDA 12 and cuDNN 9 libraries. If the model fails to load: `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` and add their `lib` dirs to `LD_LIBRARY_PATH`, or fall back to `--device cpu --compute-type int8 --whisper-model medium`.

### Getting your Watch Later list

Watch Later is private, so yt-dlp needs your login. `--cookies-from-browser` **cannot read a Windows browser from inside WSL**, so use one of:

1. **cookies.txt (recommended):** export from your browser with a "Get cookies.txt LOCALLY"-type extension while on youtube.com, save as `cookies.txt`. Treat it like a password and delete it afterwards.
2. **Google Takeout:** export *YouTube and YouTube Music → playlists*, take `Watch later videos.csv`, pass `--csv`. Slower (metadata fetched per video) but needs no cookies.

## Run it

```bash
# smoke test on 5 videos
python watchlater_rag.py list --cookies cookies.txt
python watchlater_rag.py transcripts --limit 5
python watchlater_rag.py whisper --limit 2          # only does something if some have no captions
python watchlater_rag.py summarize --limit 5
python watchlater_rag.py embed --limit 5
python watchlater_rag.py status

# full run (overnight). Whisper runs by default, before summarize; --no-whisper skips it
python watchlater_rag.py run --cookies cookies.txt

# then
python watchlater_rag.py chat
```

Categorising needs enough videos, so test `categorize` only after the full summarise + embed. Re-run it freely with a different `--k`; run `catsummary --redo` afterwards.

## Whisper

Three ways to use it, cheapest first:

| Command | Transcribes | Use when |
|---|---|---|
| `whisper` (also part of `run`) | only videos with **no captions** | always; these would otherwise be unusable |
| `whisper --include-generated --category 7 --whisper-tech` | auto-captioned videos in **one category** | coding/technical categories, where auto-captions turn "PyTorch" into "pie torch" and "NumPy" into "num pie" |
| `whisper --include-generated` | **every** auto-captioned video | only if you can afford it: roughly 400 hours of audio for 800 half-hour videos |

Suggested workflow for a coding-heavy list: run everything once on captions, look at `/cats`, then re-transcribe just the technical categories with `--include-generated --category N`, then re-run `summarize` and `embed`. (Replacing a transcript automatically deletes its old summary and chunks so they are rebuilt; category assignment stays until you re-run `categorize`.)

Details:
- **Default model `large-v3-turbo`**: much faster than `large-v3`, multilingual, slightly less accurate. Use `--whisper-model large-v3` if accuracy matters more than hours. I have not measured speed on a 3060: run `whisper --limit 3` and extrapolate before committing to a category.
- **Vocabulary hint:** off by default, because a programming hint can make Whisper hallucinate jargon in self-improvement, interview or non-English audio. Add `--whisper-tech` (the Python/PyTorch/CUDA/... list) only when transcribing technical videos, e.g. `whisper --include-generated --category 7 --whisper-tech`. `--whisper-prompt "..."` sets your own.
- **VRAM:** the script unloads Ollama's models before loading Whisper and frees Whisper afterwards, so the two never share the card. Don't run `chat` at the same time.
- `--max-minutes 150` skips very long videos (they are slow and rarely worth it); `--limit N` caps the batch.
- `condition_on_previous_text=False` and VAD filtering are on to avoid the hallucination loops Whisper can fall into on long audio.

## Mixed content: technical and everything else

Nothing in the pipeline assumes technical videos. Categories come from clustering, so self-improvement, interviews and documentaries form their own groups. What is adapted:
- **Summaries:** the prompt tells the model to keep exact tool/function names for technical videos and to write advice/self-improvement/opinion videos as specific claims or actions ("what to do and why the speaker says so") rather than vague themes. Types now include `podcast` and `documentary`; `level` is `n/a` unless a video teaches a skill at a clear level.
- **Whisper:** the vocabulary hint is opt-in (`--whisper-tech`), and re-transcribing auto-captions (`--include-generated`) is only worth it per technical category. Self-improvement videos are mostly clear speech, where YouTube's auto-captions are usually fine.
- **Presence penalty:** 0.0 suits both kinds. Raise it only if you see repeated sentences.

## Pacing, batches and rate limits

There is no need to split the playlist: every stage is resumable, so the script does the batching.

| Setting | Default | Meaning |
|---|---|---|
| `--delay-min` / `--delay-max` | 5 / 10 s | random wait after each request to YouTube |
| `--batch-size` | 50 | videos per batch |
| `--batch-pause` | 600 s | pause between batches |

This works out to about 180 videos per hour, so 800 videos take roughly 4 to 5 hours of caption fetching (overnight is fine).

Where the numbers come from: the yt-dlp project documents that guest sessions hit rate limits at about 300 videos/hour (~1000 page/player requests), accounts at about 2000 videos/hour, and recommends a 5-10 second delay between downloads. The caption library's own limit is **not documented**, so I applied the same budget with a safety margin. These are conservative defaults, not measured thresholds.

- **No blocks at all?** Speed up: `--delay-min 3 --delay-max 6 --batch-pause 180`.
- **Seeing `blocked`?** The run backs off, stops after repeated blocks and resumes next time. Wait an hour, switch network, and slow down: `--delay-min 8 --delay-max 15 --batch-size 30 --batch-pause 900`.
- **Prefer to work in sessions instead?** `transcripts --limit 200` per session; it continues where it left off.
- **Takeout CSV import** makes one full YouTube page request per video, so it is paced the same way (800 videos is hours). `list --cookies cookies.txt` returns title, channel and duration for the whole playlist in one request: prefer it.
- **Whisper** downloads get only the per-item delay (no batch pause): transcription already spaces them out.
- **Local requests need no waiting.** Ollama and Chroma run on your machine; only YouTube is rate limited.
- Using cookies raises YouTube's limit but puts that account at risk of a temporary or permanent ban (the yt-dlp docs warn about this). Use a throwaway account if you can.

## GPU memory: loading and unloading

```bash
python watchlater_rag.py unload      # evict every model Ollama has loaded, then verify
ollama ps                            # should list nothing afterwards
nvidia-smi                           # GPU memory view (works inside WSL)
```

- `unload` evicts the chat model, the embedding model and anything else Ollama holds. Whisper runs inside this script's own process, so it is released when a command ends.
- **Automatic:** `run` unloads everything when it finishes; `chat` unloads when you quit; `whisper` and `compare` free the GPU before loading their model.
- **`--keep-alive`** (env `WL_KEEP_ALIVE`, default `30m`) controls how long Ollama keeps a model after its last request. `--keep-alive 0` unloads after every request (frees VRAM immediately, but reloads the model each time, which is slow for batch work); `5m` is a good middle for interactive use.
- A model running for another app, a browser or a game on the same 12 GB card is the usual reason a stage becomes slow: check `nvidia-smi`.

## Context length: what to use

Defaults: **`--num-ctx 32768`** for summarize / categorize / catsummary, **`--chat-ctx 16384`** for chat.

How I got there (estimates, not measurements):

| Video length | ~Words | ~Tokens | Single pass at 8k | at 16k | at 32k |
|---|---|---|---|---|---|
| 20 min | 3k | 4-5k | yes | yes | yes |
| 30 min | 4.5k | 6-8k | no | yes | yes |
| 60 min | 9k | 12-16k | no | no | yes |
| 2 h | 18k | 25-32k | no | no | borderline |

The script's single-pass limit is `(context − 2500) × 3` characters: about 17k chars (~20 min of speech) at 8k, 42k chars (~50 min) at 16k, 91k chars (~100 min) at 32k. Anything longer is condensed part by part and then summarised from the notes (map-reduce), which is lossier and costs more model calls. Coding videos tokenise worse than prose (identifiers, symbols), which is why the script assumes a pessimistic 3 characters per token.

**Why 32k is affordable here:** Qwen3.5-9B is a hybrid model. Only 8 of its 32 layers use full attention (the rest are Gated DeltaNet), each with 4 KV heads of dimension 256. That works out to roughly 32 KiB of KV cache per token in fp16 (my arithmetic from the published config), so 32k tokens is about 1 GiB on top of ~6.6 GB of weights. A conventional 9B model costs ten times that. Check with `ollama ps` after the first summary: it should say 100% GPU. If it shows a CPU/GPU split, lower `--num-ctx`.

**Why not 64k or more:** memory would allow it, but prefill time grows with the prompt and a 9B model summarises long inputs less faithfully the longer they get, whatever the advertised window (the model supports 262k natively; Qwen's own tables put the 9B at 63.0 on AA-LCR and 55.2 on LongBench v2, which is decent but not perfect). Part-by-part notes for 2-hour-plus lectures are fine.

**Why not 16k:** it forces map-reduce for anything over about 50 minutes, which is a large share of tutorials and lectures.

**Chat** needs about 6-8k tokens (5 summaries ≈ 2k, 8 chunks ≈ 4k, history, answer), so 16k leaves headroom without paying for more.

Switching context sizes between runs makes Ollama reload the model (a few seconds). That is why stages share one value and chat is a separate process.

## Presence penalty

`--presence-penalty` (env `WL_PRESENCE`), default **0.0**, passed to Ollama on every call.

Qwen3.5's Modelfile ships `presence_penalty 1.5`. That penalises tokens that already appeared, which fights exactly what a faithful summary of a coding video must do: repeat `DataLoader`, `groupby`, `useEffect` and so on. With the default left in place, expect summaries that paraphrase away from the real names.

```bash
python watchlater_rag.py summarize --presence-penalty 0.0    # script default
python watchlater_rag.py summarize --presence-penalty 0.5    # if you see repetitive key points
python watchlater_rag.py summarize --presence-penalty 1.5    # Qwen's own default
```

Raise it only if you see repetition (the same sentence twice in key points, loops in long outputs). I have not verified how much this matters on your data; measure it with the `compare` report's term-recall column:

```bash
python watchlater_rag.py compare --models qwen3.5:9b --presence-penalty 0.0 --out out_p0
python watchlater_rag.py compare --models qwen3.5:9b --presence-penalty 1.5 --out out_p15
```

## Qwen3.5 9B vs Gemma 2 9B

`python watchlater_rag.py compare` runs the same random videos (default 5, `--n`) through `--llm` (Qwen3.5 9B) and `gemma2:9b` with identical prompts, then writes `out/compare_models.md`: a totals table (seconds per video, failures, how many videos needed map-reduce, key points, tags, term recall) and every summary side by side. Nothing is written to the database. Use `--models a,b,c` for other tags.

What to expect, from the specs rather than from testing:

| | Qwen3.5 9B | Gemma 2 9B |
|---|---|---|
| Context | 262k native | **8,192**; the script caps it automatically |
| Single-pass limit | ~100 min of speech at 32k | ~20 min of speech |
| KV cache per token (fp16) | ~32 KiB | up to ~336 KiB (42 layers × 8 KV heads × 256), i.e. 8k ≈ 2.7 GiB |
| Languages | 201 | trained on primarily English data |
| Released | much newer | June 2024 |
| Thinking mode | yes (script turns it off) | none |

Gemma 2's 8k window is the practical problem: most videos over 20 minutes go through map-reduce, which costs time and detail. It is also weaker if some of your videos are Hindi or Hinglish. Its likely strength is fluent prose, but treat that as a hypothesis, not a result; `compare` exists to check it. If you want a Gemma in the running, a newer Gemma generation is a better contender than Gemma 2 (I have not checked which is current).

Read the report for: failures (invalid JSON), whether key points name the real tools and functions, and tags that are specific rather than generic. Ignore small differences in term recall; it is a crude proxy (most frequent content words in the transcript that appear in the output).

## Rough time budget (RTX 3060)

| Stage | ~800 videos |
|---|---|
| captions | ~4-5 h with the default pacing (about 180 videos/hour; see Pacing) |
| whisper | unmeasured: run `whisper --limit 3` and extrapolate |
| summarize | several hours; measure with `--limit 5` and multiply (long videos take the map-reduce path at 32k only beyond ~100 min) |
| embed | ~10-20 min |
| categorize + catsummary | ~15-30 min |

## Safety and recovery (what is and isn't guaranteed)

"Resumable" means: **committed per-video work survives a crash.** It does not mean an in-flight Whisper file or a half-finished map-reduce summary resumes where it stopped, and it does not make SQLite, Chroma and your vault one atomic unit. What the script does guarantee:

| Risk | What happens now |
|---|---|
| Crash while replacing a transcript | Transcript + invalidation of its summary/chunk markers commit in **one SQLite transaction**. Either both happen or neither. |
| Old vectors after a transcript changed | Chat and `categorize` only use vectors whose "done" marker is current; stale ones are ignored until `embed` rebuilds them. |
| Chroma folder deleted/recreated | `embed` first reconciles: markers with no vectors are forgotten and rebuilt. |
| Embedding model or chunker change | Collections are named per model + chunker version, so incompatible vectors never mix and dimension errors can't occur. The old index stays on disk (delete `chroma_db` to reclaim space). |
| Prompt, model or transcript changed after summarising | Summaries carry a fingerprint. `status` reports stale ones; `summarize --refresh-stale` redoes them. Nothing is silently redone. |
| Empty captions after cleaning | Treated as "no captions", so Whisper picks them up, instead of being stored as a success. |
| Whisper failure | Counted per video (`--max-attempts`, default 3) and retried on later runs. A failed upgrade of auto-captions never touches the good transcript. |
| Prompt too long for the context window | Ollama silently truncates; the script reads Ollama's own token count, detects a full window and retries with smaller parts. The summary type/level are forced into their allowed values. |
| Vault export | Atomic file replacement; unchanged notes aren't rewritten; ambiguous notes are **skipped and reported** (see Obsidian section); `export-obsidian` exits with code 3 if anything was skipped. |
| Incomplete run | `run` prints what is unfinished and exits with code 2, so an interrupted or blocked run can't look like a finished one. |

Not done on purpose: a job broker, separate workers, adapter layers (a single-user script doesn't need them), windowed checkpoints inside one long audio file (a failed 2-hour file costs minutes, and anything over `--max-minutes` is skipped), a persistent retry cooldown for YouTube blocks (the run stops after repeated blocks and resumes next time), LLM-generated segment IDs for citations (a 9B model citing IDs is brittle; `anchor` finds timestamps by retrieval instead).

Pin versions once your first run works: `pip freeze > requirements.lock`.

## Why it is built this way

- **Summaries are map-reduce, not RAG.** Retrieval returns fragments, which is fine for questions and useless for "summarise this video". Only transcripts longer than the context window are condensed in parts first.
- **Categories come from clustering, not prompting.** Asking an LLM to invent a category per video gives 800 inconsistent labels. Clustering summary vectors gives stable groups; the LLM only names them.
- **Two indexes.** Video-summary vectors answer broad questions ("what should I watch"), transcript chunks answer specific ones. Chat retrieves from both and labels them `[S#]` / `[T#]`.
- **Title + channel are embedded with every chunk** (but not stored in it). Mid-transcript chunks rarely name the topic; the header fixes that.
- **`num_ctx` is set explicitly.** Ollama's default is small and silently truncates long transcripts, the most common cause of bad summaries.
- **Chunk start times** are stored, so answers link straight to `youtu.be/<id>?t=<seconds>`.

## Tuning

- **Categories too broad or fine:** `categorize --k 25`. Auto-selection tends to favour fewer, larger clusters.
- **Weak retrieval:** add `--rerank` to `chat` (needs `sentence-transformers`; downloads `bge-reranker-v2-m3`, ~1-2 GB VRAM) and/or raise `--top`.
- **Non-English videos:** `--langs` sets caption preference order; any other available language is used as a fallback.
- **Defaults via env:** `WL_LLM`, `WL_EMBED`, `WL_CTX`, `WL_PRESENCE`.

## NotebookLM hand-off

`export` writes one Markdown file per category (overview + every video's summary and key points). Each is a small, clean NotebookLM source, so ~20 categories sit inside even the free source limit. `export --transcripts` also writes raw-transcript bundles (≤350k words each) under `out/notebooklm/`, but retrieval over giant sources is blurrier and you lose per-video citations. Prefer the summary files.

## Obsidian vault

```bash
python watchlater_rag.py export-obsidian --vault "/mnt/c/Users/<you>/Documents/MyVault/Watch Later"
```

Point `--vault` at a folder *inside* your vault (WSL sees Windows drives under `/mnt/c/...`). It is created if missing.

```
Watch Later/
  Watch Later Index.md        generated: links to every category hub
  Watch Later Dashboard.md    created once, never overwritten: Dataview queries
  Categories/                 generated hubs: LLM guide with video titles turned into [[wikilinks]] + full video list
  Videos/                     one note per video: "<title> (<video_id>).md"
  My notes/                   yours; the script never touches it
```

**Video note frontmatter:** `title, video_id, url, channel, duration_min, date_published` (when known), `date_processed` (when the summary was made), `status` (`summarized` or `inbox`), `transcript_language`, `transcript_source`, `type, level, category` (a `[[link]]` to the hub), `tags` (always includes `watchlater`), `watched`, `rating`, `schema_version`.

**Every summarised video is exported.** Videos that aren't in a category yet (summarised after the last `categorize`, or too few videos to cluster) appear in an **Inbox** hub with `status: inbox`.

**Key-point timestamps.** After `anchor`, each key point ends with `[▶ 12:34]`, a link to the YouTube moment that best supports it. These links come from retrieval, not from the LLM, and the distance threshold (`anchor --max-distance`, default 0.6) is uncalibrated: spot-check a few and tune it.

**Re-running is safe.** On re-export, per video note:
- `watched` and `rating` are kept (tick `watched` in Obsidian's properties panel). They are read with a real YAML parser.
- Any other frontmatter properties you added yourself are kept.
- Everything **below** the `<!-- user-notes ... -->` line is kept verbatim. Write your thoughts there.
- Everything above that line (summary, key points, generated properties) is regenerated.
- Writes are atomic (temp file + replace) and a note whose content is unchanged is not touched at all.
- Existing filenames are never renamed, so links to a note survive a title change.
- Category hubs are fully generated: don't edit them. After re-clustering, hubs whose names no longer exist are moved to `Categories/_stale/`, not deleted.

**A note is skipped, not overwritten, and reported as a CONFLICT when:** the user-notes marker line is missing or appears more than once, the frontmatter is invalid YAML or has duplicate keys, the file isn't one this tool generated, or two notes claim the same video ID. Fix the file (restore the marker line, repair the YAML, rename the stray note) and re-run. The exit code is 3 when anything was skipped.

**Transcript evidence in the vault (optional).** `export-obsidian --evidence` also writes one timestamped transcript note per video under `Evidence/` (sections of about 3 minutes with `[▶ mm:ss]` links). It is off by default because it makes ~800 large notes that pollute Obsidian search and quick-switcher results; if you turn it on, add `Watch Later/Evidence` under Settings → Files and links → Excluded files. The `chat` command does not need it: it searches Chroma directly. Evidence notes have no `watchlater` tag, so dashboards ignore them.

**Dashboard:** needs the Dataview community plugin. It queries `#watchlater`, so it works wherever you put the folder. Without Dataview you still have the hub pages (each lists its videos with `[x]`/`[ ]` watched state as of the last export).

**Deliberately not in the vault:** transcripts (800 long notes wreck search and the graph) and the embeddings. Chat stays in `watchlater_rag.py chat`. Use the hubs and the dashboard to navigate rather than Graph view, which is noise at 800 nodes.

## Troubleshooting

- **`blocked` / IP banned during `transcripts`:** the script backs off and stops after repeated blocks. Wait, switch network, re-run; it resumes.
- **`No entries returned` on `list`:** cookies missing/expired, or you logged in with a different Google account than the one owning the playlist.
- **JSON failures in `summarize`:** retried 3 times automatically; persistent skips are printed. Re-run `summarize` later to retry them.
- **Slow or CPU-only Ollama:** `ollama ps` should show the model on GPU. Close other GPU apps; Whisper must not run at the same time.
- **Summaries oddly slow with Qwen3.5:** thinking is probably on; update `ollama` (python package and server).
- **Whisper download errors / age-restricted videos:** `pip install -U yt-dlp`; pass `--cookies` to `whisper` for restricted videos.
- **Private/deleted videos:** marked `unavailable` and skipped. `status` shows counts.
- Personal use only; respect YouTube's terms. No transcripts or cookies leave your machine in this pipeline.
