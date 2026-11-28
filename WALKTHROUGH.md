# Walkthrough: Watch Later → Obsidian (from zero)

End-to-end, assuming you have **not** installed Obsidian yet and run everything else in WSL (Ubuntu) on Windows with the RTX 3060. Companion to `README.md` (reference) and `watchlater_rag.py` (the pipeline).

## 0. Where things live

```
WSL (Linux filesystem, fast)                     Windows
~/watchlater-rag/                                C:\Users\<you>\Documents\WatchLaterVault\   <- Obsidian vault
  watchlater_rag.py                                └── Watch Later\            <- written by export-obsidian
  wl.sqlite        source of truth                      ├── Watch Later Index.md
  chroma_db/       vectors for chat                     ├── Watch Later Dashboard.md
  out/             markdown + CSV exports               ├── Categories\   (generated hubs)
                                                        ├── Videos\       (one note per video)
                                                        └── My notes\     (yours, never touched)
```

Rules of thumb:
- Keep the **project** in WSL's own filesystem (`~/watchlater-rag`), not under `/mnt/c`. SQLite and ChromaDB are much slower across the Windows boundary.
- Only the **vault** lives on the Windows side, so Obsidian (a Windows app) can open it. WSL reaches it at `/mnt/c/...`.
- The vault is a generated *view*. SQLite + ChromaDB stay the source of truth, and chat runs from the script, not Obsidian.

## 1. One-time setup

### 1a. Install Obsidian (Windows)

1. Go to **obsidian.md → Download** and run the Windows installer. (Or in PowerShell: `winget install Obsidian.Obsidian`.) It is free for personal use; the paid Sync/Publish add-ons are not needed.
2. Launch it. On the first screen choose **Create new vault**.
3. Name it `WatchLaterVault`, set the location to your **Documents** folder, click **Create**.
4. Leave Obsidian open, or close it; either is fine. It picks up files that other programs add.

Find the vault's WSL path (run in WSL; replace `<you>` with your Windows username):

```bash
wslpath 'C:\Users\<you>\Documents\WatchLaterVault'
# -> /mnt/c/Users/<you>/Documents/WatchLaterVault
```

Remember that output. Below it is called `$VAULT`.

### 1b. Install the pipeline's dependencies (WSL)

```bash
# Ollama inside WSL, then the models
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.5:9b          # default LLM, ~6.6 GB
ollama pull bge-m3              # embeddings
ollama pull gemma2:9b           # optional, only for `compare`

# project folder: copy watchlater_rag.py, requirements.txt, README.md, WALKTHROUGH.md in here
mkdir -p ~/watchlater-rag && cd ~/watchlater-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

If Whisper later fails to load on WSL, see "Whisper on WSL" in `README.md` (CUDA 12 + cuDNN 9 libraries, or run it on CPU).

### 1c. Export your Watch Later login (cookies)

Watch Later is private. In your Windows browser, on youtube.com, use a "Get cookies.txt LOCALLY"-type extension to export `cookies.txt`, then copy it into `~/watchlater-rag/`. Treat it like a password; delete it when done. (No cookies? Use the Google Takeout CSV with `--csv` instead; see `README.md`.)

## 2. Smoke test (about 15 minutes)

Use 12 videos so clustering has something to work with. With so few videos, set the number of categories by hand (`--k 3`).

```bash
cd ~/watchlater-rag && source .venv/bin/activate
export VAULT="/mnt/c/Users/<you>/Documents/WatchLaterVault"     # from step 1a

python watchlater_rag.py list --cookies cookies.txt
python watchlater_rag.py transcripts --limit 12
python watchlater_rag.py whisper --limit 2        # no-op unless some have no captions
python watchlater_rag.py summarize --limit 12
python watchlater_rag.py embed --limit 12
python watchlater_rag.py anchor --limit 12        # timestamp links for key points
python watchlater_rag.py categorize --k 3
python watchlater_rag.py catsummary
python watchlater_rag.py export-obsidian --vault "$VAULT/Watch Later"
python watchlater_rag.py status
```

Check, before committing to the full run:
- `ollama ps` shows qwen3.5:9b at **100% GPU** (if it shows a CPU/GPU split, lower `--num-ctx`).
- `summarize` takes seconds per video, not minutes (minutes means thinking mode is on; see `README.md`).
- The summaries in `out/` or in Obsidian name the real tools and functions. If they paraphrase them away, try `--presence-penalty 0.0` (already the default) or compare models: `python watchlater_rag.py compare --n 8`.

Always pass `--vault` with the full Windows-side path. Without it the notes land in `~/watchlater-rag/vault/Watch Later`, where Obsidian can't see them.

## 3. First look in Obsidian (about 5 minutes)

1. Open Obsidian. If it doesn't show your vault, use the vault switcher (bottom left) → **Open folder as vault** → `C:\Users\<you>\Documents\WatchLaterVault`.
2. In the file list, open **Watch Later / Watch Later Index**. Each line is a category hub; click one.
3. A hub shows the LLM-written guide (video titles are clickable links) and a checklist of every video. Click a video to open its note: summary, key points, YouTube link, and its **properties** (channel, duration, level, tags, category, `watched`, `rating`).
4. Tick `watched` in the properties panel when you've seen it. Write your own notes **below** the `user-notes` comment line at the bottom of the note: that part survives re-exports.

### Turn on Dataview (for the dashboard)

The dashboard note uses the Dataview community plugin.

1. Settings (gear, bottom left) → **Community plugins** → **Turn on community plugins**.
2. **Browse** → search **Dataview** → **Install** → **Enable**.
3. Open **Watch Later Dashboard**. You should see tables: unwatched shortest-first, unwatched beginner material, watched by rating. If you see raw code blocks instead of tables, the plugin isn't enabled yet.

### Optional settings worth changing

- **Settings → Files and links → Default location for new notes** → "In the folder specified below" → `Watch Later/My notes`, so your own notes don't mix with generated ones.
- Skip Graph view for browsing: with ~800 video nodes it's noise. Navigate through the hubs and the dashboard instead.
- Obsidian also has a built-in **Bases** core plugin (Settings → Core plugins) that can build filtered tables without Dataview. The generated dashboard doesn't use it; if you want a Bases version, filter on the tag `watchlater`, which every video note carries.

## 4. The full run

When the smoke test looks right:

```bash
# overnight (~4-5 h of paced caption fetching, then Whisper/summaries). Whisper runs by default,
# before summarize; add --no-whisper to skip it. Pacing defaults are conservative (see README: Pacing).
python watchlater_rag.py run --cookies cookies.txt
```

It is resumable: if it stops (network, a block from YouTube, Ctrl+C), run the same command again. Committed per-video work is kept; an in-flight Whisper file or half-finished summary restarts. `run` exits with **code 2 and a list of what's unfinished** if anything is left, so don't treat a silent finish as success without checking `status`.

`run` already does list, transcripts, Whisper, summarize, embed, categorize, catsummary and the plain Markdown export. It does **not** write the Obsidian vault, so do that last step yourself:

```bash
python watchlater_rag.py export-obsidian --vault "$VAULT/Watch Later"
```

Check the categories with `/cats` in `chat` (or read `out/index.md`). If they're too broad or too fine, re-cluster with `categorize --k 25`, then `catsummary --redo`, then `export-obsidian` again.

## 5. Coding videos: better transcripts (optional, recommended)

YouTube auto-captions mangle technical terms. After categorizing, list the categories, find the technical ones, and redo only those with Whisper:

```bash
python watchlater_rag.py chat        # type /cats to see ids, then /quit
python watchlater_rag.py whisper --include-generated --category 7 --whisper-tech --limit 3   # time 3 videos first
python watchlater_rag.py whisper --include-generated --category 7 --whisper-tech             # then the whole category
python watchlater_rag.py summarize
python watchlater_rag.py embed
python watchlater_rag.py catsummary --redo
python watchlater_rag.py export-obsidian --vault "$VAULT/Watch Later"
```

Replacing a transcript deletes its old summary and chunks automatically, so `summarize` and `embed` rebuild them. Category assignments stay until you run `categorize` again.

## 6. Day to day

| I want to... | Do this |
|---|---|
| Add newly saved videos | `list --cookies cookies.txt`, then `run --cookies cookies.txt`, then `export-obsidian` |
| Ask questions across everything | `python watchlater_rag.py chat` (`/cat 3` to scope to a category, `/summary 3` for the guide) |
| Re-cluster with different granularity | `categorize --k 25`, `catsummary --redo`, `export-obsidian` |
| Free the GPU right now | `python watchlater_rag.py unload` (then `ollama ps` should be empty) |
| See what's left (and stale summaries) | `python watchlater_rag.py status` |
| Redo summaries after changing model/prompt | `summarize --refresh-stale`, then `embed`, `anchor`, `export-obsidian` |
| Try another model | `compare --models qwen3.5:9b,gemma2:9b --n 8`, read `out/compare_models.md` |

Re-exporting is safe. Per video note it keeps `watched`, `rating`, any properties you added, and everything below the `user-notes` line; everything above that line is regenerated. Category hubs are fully generated (don't edit them); hubs from an old clustering move to `Categories/_stale/`.

## 7. Troubleshooting (Obsidian side)

- **Folder doesn't appear in Obsidian:** you exported to the wrong path (see the warning in step 2). Re-run with `--vault "$VAULT/Watch Later"`.
- **Dashboard shows code, not tables:** Dataview isn't installed/enabled (step 3), or Restricted mode is still on.
- **`watched` reset after export:** you typed it in a note that was deleted/renamed outside Obsidian, or edited the `watched:` line to something other than `true`/`false`. Keep it a checkbox.
- **Export feels slow:** writing ~800 small files across `/mnt/c` takes a minute or two. Normal. Keep the project itself off `/mnt/c`.
- **Notes look odd after you changed a title in YouTube:** filenames never change (so your links survive); only the content updates.
- **Want to start the vault over:** delete `Watch Later/Videos` and `Categories` in Obsidian's file list (your `My notes` folder is separate), then run `export-obsidian` again. You will lose `watched`/`rating`/notes in the deleted notes.

- **`CONFLICT(S): these files were NOT modified` (exit code 3):** the exporter refused to overwrite a note it couldn't safely regenerate: you deleted or duplicated the `user-notes` comment line, broke the frontmatter YAML, or a stray note shares a video ID. Fix the listed file (put the marker line back, repair the YAML, delete or rename the duplicate) and re-run. Nothing else is affected.
- **Videos missing from their category hub:** they are in the **Inbox** hub until the next `categorize`.

## Cheat sheet

```bash
cd ~/watchlater-rag && source .venv/bin/activate
export VAULT="/mnt/c/Users/<you>/Documents/WatchLaterVault"

python watchlater_rag.py run --cookies cookies.txt
python watchlater_rag.py export-obsidian --vault "$VAULT/Watch Later"
python watchlater_rag.py chat
```
