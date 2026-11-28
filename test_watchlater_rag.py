"""Offline tests for the integrity-critical parts of watchlater_rag.py.
No network, no Ollama, no Chroma: only SQLite and temp folders.   Run:  python -m unittest -v
"""
import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import watchlater_rag as wl

V1, V2 = "AAAAAAAAAAA", "BBBBBBBBBBB"
SEGS = [[0.0, "hello world"], [4.0, "this is a long enough transcript"], [9.0, "about python decorators"]]


def make_cfg(tmp: str, **kw) -> wl.Cfg:
    base = dict(db=str(Path(tmp) / "t.sqlite"), chroma=str(Path(tmp) / "chroma"), out=str(Path(tmp) / "out"),
                llm="m1", embed_model="bge-m3", host=None, num_ctx=32768, chat_ctx=16384,
                presence_penalty=0.0, limit=None, delay_min=0.0, delay_max=0.0, batch_size=0, batch_pause=0.0)
    base.update(kw)
    return wl.Cfg(**base)


def summary_json(**over) -> str:
    d = {"summary": "A summary.", "key_points": ["point one", "point two"], "tags": ["python", "c++"],
         "type": "tutorial", "level": "beginner"}
    d.update(over)
    return json.dumps(d)


def seed_video(con, vid=V1, title="A Long Enough Title", with_summary=True, category=1):
    con.execute("INSERT OR REPLACE INTO videos VALUES (?,?,?,?,?,?)",
                (vid, title, "Chan", 600, "20240501", 0 if vid == V1 else 1))
    text = "x" * 300
    con.execute("INSERT OR REPLACE INTO transcripts(video_id,status,lang,source,text,segments) "
                "VALUES (?,?,?,?,?,?)", (vid, "ok", "en", "captions-generated", text, json.dumps(SEGS)))
    if with_summary:
        con.execute("INSERT OR REPLACE INTO summaries(video_id,data,model,fingerprint,created_at) "
                    "VALUES (?,?,?,?,?)", (vid, summary_json(), "m1", wl.summary_fp(text), "2026-11-24T10:00:00"))
    if category:
        con.execute("INSERT OR REPLACE INTO categories(id,name,description,summary) VALUES (1,'Python Basics',"
                    "'Intro material','## Overview\nstuff')")
        con.execute("INSERT OR REPLACE INTO video_category VALUES (?,?)", (vid, category))
    con.commit()


def export(cfg, vault, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        n = wl.stage_export_obsidian(cfg, str(vault), **kw)
    return n, buf.getvalue()


class ExportSafety(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = self._td.name
        self.cfg = make_cfg(self.tmp)
        self.con = wl.connect(self.cfg)
        seed_video(self.con)
        self.vault = Path(self.tmp) / "vault"

    def tearDown(self):
        self.con.close()
        self._td.cleanup()

    def note(self) -> Path:
        return next((self.vault / "Videos").glob("*.md"))

    def test_user_content_and_state_survive_reexport(self):
        n, _ = export(self.cfg, self.vault)
        self.assertEqual(n, 0)
        p = self.note()
        txt = p.read_text(encoding="utf-8")
        self.assertIn("generated_by: watchlater-rag", txt)
        txt = txt.replace("watched: false", "watched: true").replace("rating:", "rating: 4")
        txt = txt.replace("generated_by: watchlater-rag", "generated_by: watchlater-rag\nmy_project: demo")
        p.write_text(txt + "MY OWN THOUGHT\n", encoding="utf-8")
        n, _ = export(self.cfg, self.vault)
        self.assertEqual(n, 0)
        again = p.read_text(encoding="utf-8")
        self.assertIn("watched: true", again)
        self.assertIn("rating: 4", again)
        self.assertIn("my_project: demo", again)
        self.assertIn("MY OWN THOUGHT", again)

    def test_unchanged_export_touches_nothing_and_leaves_no_temp_files(self):
        export(self.cfg, self.vault)
        before = {p: p.read_bytes() for p in self.vault.rglob("*.md")}
        _, out = export(self.cfg, self.vault)
        self.assertIn("0 written, 1 unchanged", out)
        self.assertEqual(before, {p: p.read_bytes() for p in self.vault.rglob("*.md")})
        self.assertEqual(list(self.vault.rglob(".wl-*")), [])

    def test_missing_marker_is_a_conflict_and_the_file_is_not_modified(self):
        export(self.cfg, self.vault)
        p = self.note()
        broken = p.read_text(encoding="utf-8").replace(wl.USER_MARK, "") + "\nPRECIOUS USER TEXT\n"
        p.write_text(broken, encoding="utf-8")
        n, out = export(self.cfg, self.vault)
        self.assertEqual(n, 1)
        self.assertIn("CONFLICT", out)
        self.assertEqual(p.read_text(encoding="utf-8"), broken)

    def test_duplicate_marker_and_bad_yaml_and_foreign_note_are_conflicts(self):
        export(self.cfg, self.vault)
        p = self.note()
        good = p.read_text(encoding="utf-8")
        for label, bad in [("dup marker", good + f"\n{wl.USER_MARK}\nmore\n"),
                           ("foreign", "# my own note with the same name\n")]:
            p.write_text(bad, encoding="utf-8")
            n, _ = export(self.cfg, self.vault)
            self.assertEqual(n, 1, label)
            self.assertEqual(p.read_text(encoding="utf-8"), bad, label)
        try:
            import yaml  # noqa: F401
        except ImportError:
            return
        p.write_text(good.replace("watched: false", "watched: false\nwatched: true"), encoding="utf-8")
        n, out = export(self.cfg, self.vault)
        self.assertEqual(n, 1)
        self.assertIn("duplicate keys", out)

    def test_two_notes_for_one_video_id_are_reported(self):
        export(self.cfg, self.vault)
        p = self.note()
        (self.vault / "Videos" / f"Copy of it ({V1}).md").write_text(p.read_text(encoding="utf-8"),
                                                                    encoding="utf-8")
        n, out = export(self.cfg, self.vault)
        self.assertEqual(n, 1)
        self.assertIn("2 notes claim this video ID", out)

    def test_uncategorised_video_goes_to_inbox(self):
        seed_video(self.con, V2, title="Another Title Here", category=None)
        n, _ = export(self.cfg, self.vault)
        self.assertEqual(n, 0)
        self.assertTrue((self.vault / "Categories" / "Inbox.md").exists())
        inbox_note = next((self.vault / "Videos").glob(f"*{V2}*.md")).read_text(encoding="utf-8")
        self.assertIn('status: "inbox"', inbox_note)
        self.assertIn('category: "[[Inbox]]"', inbox_note)

    def test_keypoint_anchor_links_and_new_properties(self):
        d = json.loads(summary_json())
        d["anchors"] = [125, None]
        self.con.execute("UPDATE summaries SET data=? WHERE video_id=?", (json.dumps(d), V1))
        self.con.commit()
        export(self.cfg, self.vault)
        txt = self.note().read_text(encoding="utf-8")
        self.assertIn(f"- point one [▶ 2:05](https://youtu.be/{V1}?t=125)", txt)
        self.assertIn("- point two\n", txt)
        for needle in ("date_published: 2024-05-01", "date_processed: 2026-11-24", "schema_version: 2",
                       'transcript_source: "captions-generated"'):
            self.assertIn(needle, txt)

    def test_evidence_notes_are_optional_and_timestamped(self):
        export(self.cfg, self.vault)
        self.assertFalse((self.vault / "Evidence").exists())
        export(self.cfg, self.vault, evidence=True)
        ev = next((self.vault / "Evidence").glob("*.md")).read_text(encoding="utf-8")
        self.assertIn("type: evidence", ev)
        self.assertIn(f"https://youtu.be/{V1}", ev)
        self.assertNotIn("watchlater\n", ev)  # evidence notes must not appear in #watchlater dashboards


class TranscriptIntegrity(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.cfg = make_cfg(self._td.name)
        self.con = wl.connect(self.cfg)
        seed_video(self.con)
        self.con.execute("INSERT INTO chunks_done(video_id,n_chunks,model) VALUES (?,?,?)", (V1, 3, "tag"))
        self.con.execute("INSERT INTO sumvec_done(video_id,model) VALUES (?,?)", (V1, "tag"))
        self.con.commit()

    def tearDown(self):
        self.con.close()
        self._td.cleanup()

    def count(self, table):
        return self.con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def test_new_transcript_invalidates_derived_rows_in_one_step(self):
        changed = wl.commit_transcript(self.con, V1, "en", "whisper", [[0, "completely new text"]])
        self.assertTrue(changed)
        self.assertEqual((self.count("summaries"), self.count("chunks_done"), self.count("sumvec_done")), (0, 0, 0))
        self.assertEqual(self.con.execute("SELECT source FROM transcripts").fetchone()[0], "whisper")

    def test_identical_transcript_is_a_noop(self):
        wl.commit_transcript(self.con, V1, "en", "captions-generated", SEGS)  # same content as the seed
        self.con.execute("INSERT OR REPLACE INTO summaries(video_id,data,model) VALUES (?,?,?)",
                         (V1, summary_json(), "m1"))
        self.con.commit()
        self.assertFalse(wl.commit_transcript(self.con, V1, "en", "captions-generated", SEGS))
        self.assertEqual(self.count("summaries"), 1)

    def test_empty_captions_are_rejected_not_stored_as_success(self):
        before = self.con.execute("SELECT text FROM transcripts").fetchone()[0]
        with self.assertRaises(wl.EmptyTranscript):
            wl.commit_transcript(self.con, V1, "en", "captions-manual", [[0, "[Music]"], [2, "  "]])
        self.assertEqual(self.con.execute("SELECT text FROM transcripts").fetchone()[0], before)
        self.assertEqual(wl.classify(wl.EmptyTranscript("x")), "no_captions")

    def test_failure_midway_rolls_everything_back(self):
        self.con.execute("CREATE TRIGGER boom BEFORE DELETE ON chunks_done "
                         "BEGIN SELECT RAISE(ABORT, 'boom'); END")
        self.con.commit()
        before = self.con.execute("SELECT text FROM transcripts").fetchone()[0]
        with self.assertRaises(sqlite3.DatabaseError):
            wl.commit_transcript(self.con, V1, "en", "whisper", [[0, "brand new words"]])
        self.assertEqual(self.con.execute("SELECT text FROM transcripts").fetchone()[0], before)
        self.assertEqual(self.count("summaries"), 1)  # the DELETE that ran before the failure was undone
        self.assertFalse(self.con.in_transaction)


class Migration(unittest.TestCase):
    def test_old_database_is_upgraded_in_place(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp)
            old = sqlite3.connect(cfg.db)
            old.executescript("""
                CREATE TABLE videos (video_id TEXT PRIMARY KEY, title TEXT, channel TEXT, duration INTEGER,
                                     upload_date TEXT, position INTEGER);
                CREATE TABLE transcripts (video_id TEXT PRIMARY KEY, status TEXT NOT NULL, lang TEXT,
                                          source TEXT, text TEXT, segments TEXT, error TEXT);
                CREATE TABLE summaries (video_id TEXT PRIMARY KEY, data TEXT NOT NULL, model TEXT);
                CREATE TABLE chunks_done (video_id TEXT PRIMARY KEY, n_chunks INTEGER);
                CREATE TABLE sumvec_done (video_id TEXT PRIMARY KEY);
                INSERT INTO summaries VALUES ('v', '{}', 'old-model');
            """)
            old.commit()
            old.close()
            con = wl.connect(cfg)
            cols = lambda t: {r[1] for r in con.execute(f"PRAGMA table_info({t})")}
            self.assertIn("whisper_attempts", cols("transcripts"))
            self.assertLessEqual({"fingerprint", "created_at"}, cols("summaries"))
            self.assertIn("model", cols("chunks_done"))
            self.assertIn("model", cols("sumvec_done"))
            self.assertEqual(con.execute("SELECT model FROM summaries").fetchone()[0], "old-model")
            con.close()


class StaleAndOverflow(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.cfg = make_cfg(self._td.name)
        self.con = wl.connect(self.cfg)
        seed_video(self.con)

    def tearDown(self):
        self.con.close()
        self._td.cleanup()

    def test_stale_summaries_are_kept_unless_refresh_is_requested(self):
        calls = []
        fake = lambda cfg, title, channel, dur, text: calls.append(title) or json.loads(summary_json())
        with mock.patch.object(wl, "summarize_video", fake), contextlib.redirect_stdout(io.StringIO()):
            wl.stage_summarize(self.cfg)                              # up to date: nothing to do
            self.assertEqual(calls, [])
            other = make_cfg(self._td.name, llm="m2")                 # a different model is "stale"
            wl.stage_summarize(other)
            self.assertEqual(calls, [])
            wl.stage_summarize(other, refresh_stale=True)
            self.assertEqual(len(calls), 1)
        row = self.con.execute("SELECT model, fingerprint FROM summaries").fetchone()
        self.assertEqual(row[0], "m2")
        self.assertEqual(row[1], wl.summary_fp("x" * 300))

    def test_summary_enums_are_enforced(self):
        d = wl.normalize_summary({"summary": "s", "type": "Banana", "level": "Expert", "tags": ["#A", "a"]})
        self.assertEqual((d["type"], d["level"], d["tags"]), ("other", "n/a", ["a"]))
        for ok in ("Podcast", "documentary", "tutorial"):
            self.assertEqual(wl.normalize_summary({"summary": "s", "type": ok})["type"], ok.lower())

    def test_overflow_shrinks_the_prompt_budget_and_retries(self):
        limits = []

        def fake_condense(cfg, title, text, limit):
            limits.append(limit)
            return "body", "Transcript"

        outcomes = [wl.ContextOverflow("full"), wl.ContextOverflow("full"), json.loads(summary_json())]

        def fake_llm_json(*a, **k):
            r = outcomes.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        with mock.patch.object(wl, "condense_text", fake_condense), mock.patch.object(wl, "llm_json", fake_llm_json):
            out = wl.summarize_video(self.cfg, "T", "C", 600, "y" * 1000)
        self.assertEqual(out["summary"], "A summary.")
        self.assertEqual(len(limits), 3)
        self.assertGreater(limits[0], limits[1])
        self.assertGreater(limits[1], limits[2])

    def test_llm_chat_flags_a_full_context_window(self):
        class FakeClient:
            def __init__(self, used):
                self.used = used

            def chat(self, **kw):
                return {"message": {"content": "ok"}, "prompt_eval_count": self.used}

        with mock.patch.object(wl, "ollama_client", lambda cfg: FakeClient(wl.ctx_for(self.cfg) - 4)):
            with self.assertRaises(wl.ContextOverflow):
                wl.llm_chat(self.cfg, [{"role": "user", "content": "hi"}])
        with mock.patch.object(wl, "ollama_client", lambda cfg: FakeClient(1000)):
            self.assertEqual(wl.llm_chat(self.cfg, [{"role": "user", "content": "hi"}]), "ok")


class IndexReconcile(unittest.TestCase):
    def test_done_markers_without_vectors_are_forgotten(self):
        class FakeCol:
            def __init__(self, ids):
                self.ids = ids

            def get(self, include=None):
                return {"ids": self.ids}

        with tempfile.TemporaryDirectory() as tmp:
            con = wl.connect(make_cfg(tmp))
            for v in (V1, V2):
                con.execute("INSERT INTO chunks_done(video_id,n_chunks,model) VALUES (?,?,?)", (v, 2, "tag"))
                con.execute("INSERT INTO sumvec_done(video_id,model) VALUES (?,?)", (v, "tag"))
            con.commit()
            dropped = wl.reconcile_index(con, FakeCol([f"{V1}:0", f"{V1}:1"]), FakeCol([V1]), "tag")
            self.assertEqual(dropped, 2)  # V2's chunks and V2's summary vector
            self.assertEqual([r[0] for r in con.execute("SELECT video_id FROM chunks_done")], [V1])
            self.assertEqual([r[0] for r in con.execute("SELECT video_id FROM sumvec_done")], [V1])
            con.close()

    def test_collections_are_named_after_the_embedding_model(self):
        a = wl.index_names(make_cfg("/tmp", embed_model="bge-m3"))
        b = wl.index_names(make_cfg("/tmp", embed_model="nomic-embed-text"))
        self.assertNotEqual(a, b)
        self.assertTrue(all(3 <= len(n) <= 63 and n[0].isalnum() and n[-1].isalnum() for n in a + b))


class WhisperStage(unittest.TestCase):
    """yt-dlp and faster-whisper are faked: this tests our selection, attempt counting and safety rules."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.cfg = make_cfg(self._td.name)
        self.con = wl.connect(self.cfg)
        seed_video(self.con, V1)  # good generated captions
        seed_video(self.con, V2, title="No Captions Video")
        self.con.execute("UPDATE transcripts SET status='no_captions', text=NULL, segments=NULL, source=NULL "
                         "WHERE video_id=?", (V2,))
        self.con.commit()

    def tearDown(self):
        self.con.close()
        self._td.cleanup()

    def run_whisper(self, ydl_cls, model_obj, **kw):
        import sys
        import types
        mods = {"yt_dlp": types.SimpleNamespace(YoutubeDL=ydl_cls),
                "faster_whisper": types.SimpleNamespace(WhisperModel=lambda *a, **k: model_obj)}
        args = dict(include_generated=False, category=None, max_attempts=3, prompt="")
        args.update(kw)
        with mock.patch.dict(sys.modules, mods), mock.patch.object(wl, "unload_ollama", lambda cfg: None), \
                contextlib.redirect_stdout(io.StringIO()):
            wl.stage_whisper(self.cfg, "m", "cpu", "int8", 150, None, None, **args)

    def row(self, vid):
        return self.con.execute("SELECT status, whisper_attempts, text FROM transcripts WHERE video_id=?",
                                (vid,)).fetchone()

    def test_failures_are_counted_retried_then_given_up_and_never_clobber_good_captions(self):
        class FailingYDL:
            def __init__(self, opts):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def extract_info(self, url, download):
                raise RuntimeError("HTTP 403")

        for expected in (1, 2, 3):
            self.run_whisper(FailingYDL, object(), include_generated=True)
            self.assertEqual(self.row(V2)[:2], ("whisper_failed", expected))
            self.assertEqual(self.row(V1)[:2], ("ok", expected))       # status untouched,
            self.assertEqual(self.row(V1)[2], "x" * 300)                # transcript untouched
        self.run_whisper(FailingYDL, object(), include_generated=True)  # attempts exhausted: nothing runs
        self.assertEqual(self.row(V2)[1], 3)

    def test_success_replaces_transcript_and_invalidates_the_summary(self):
        import types

        class OkYDL:
            def __init__(self, opts):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def extract_info(self, url, download):
                return {"id": "x"}

            def prepare_filename(self, info):
                return "/dev/null"

        class Model:
            def transcribe(self, path, **kw):
                return [types.SimpleNamespace(start=0.0, text="fresh whisper words")], types.SimpleNamespace(language="en")

        self.run_whisper(OkYDL, Model(), include_generated=True)
        self.assertEqual(self.row(V2)[0], "ok")
        self.assertEqual(self.con.execute("SELECT source FROM transcripts WHERE video_id=?", (V1,)).fetchone()[0],
                         "whisper")
        self.assertEqual(self.con.execute("SELECT COUNT(*) FROM summaries WHERE video_id=?", (V1,)).fetchone()[0], 0)


class Pacing(unittest.TestCase):
    def test_delay_after_each_item_longer_pause_after_each_batch_none_after_the_last(self):
        cfg = make_cfg("/tmp", delay_min=5, delay_max=10, batch_size=2, batch_pause=600)
        slept = []
        th = wl.Throttle(cfg, sleep=slept.append, rng=lambda a, b: 7.0)
        for i in range(5):
            th.wait(last=(i == 4))
        self.assertEqual(slept, [7.0, 600.0, 7.0, 600.0])

    def test_batches_can_be_switched_off(self):
        slept = []
        cfg = make_cfg("/tmp", delay_min=1, delay_max=2, batch_size=2, batch_pause=600)
        th = wl.Throttle(cfg, batches=False, sleep=slept.append, rng=lambda a, b: 1.5)
        for i in range(4):
            th.wait(last=(i == 3))
        self.assertEqual(slept, [1.5, 1.5, 1.5])
        slept.clear()
        th = wl.Throttle(make_cfg("/tmp", batch_size=0), sleep=slept.append, rng=lambda a, b: 0.0)
        for i in range(4):
            th.wait(last=(i == 3))
        self.assertNotIn(600.0, slept)

    def test_keep_alive_numbers_become_ints(self):
        self.assertEqual(wl.keep_alive_value(make_cfg("/tmp", keep_alive="0")), 0)
        self.assertEqual(wl.keep_alive_value(make_cfg("/tmp", keep_alive="5m")), "5m")


class FakeOllama:
    def __init__(self, loaded):
        self.loaded = set(loaded)

    def generate(self, model, prompt, keep_alive):
        if model == "bge-m3":
            raise RuntimeError("does not support generate")  # embedding models need the embed call
        self.loaded.discard(model)

    def embed(self, model, input, keep_alive):
        self.loaded.discard(model)

    def ps(self):
        return {"models": [{"model": m} for m in sorted(self.loaded)]}


class Unload(unittest.TestCase):
    def test_unloads_llm_and_embedding_models_but_leaves_others_unless_asked(self):
        cfg = make_cfg("/tmp")
        fake = FakeOllama({"m1", "bge-m3", "someone-elses-model"})
        with mock.patch.object(wl, "ollama_client", lambda c: fake):
            self.assertEqual(wl.unload_ollama(cfg), ["m1", "bge-m3"])
            self.assertEqual(fake.loaded, {"someone-elses-model"})
            wl.unload_ollama(cfg, everything=True)
        self.assertEqual(fake.loaded, set())

    def test_unload_command_reports_before_and_after(self):
        fake = FakeOllama({"m1", "bge-m3", "other"})
        buf = io.StringIO()
        with mock.patch.object(wl, "ollama_client", lambda c: fake), mock.patch.object(wl.time, "sleep"), \
                contextlib.redirect_stdout(buf):
            wl.stage_unload(make_cfg("/tmp"))
        out = buf.getvalue()
        self.assertIn("Loaded now: bge-m3, m1, other", out)
        self.assertIn("Unloaded.", out)
        self.assertEqual(fake.loaded, set())

    def test_whisper_vocabulary_hint_is_opt_in(self):
        self.assertEqual(wl.WHISPER_PROMPT, "")
        self.assertIn("PyTorch", wl.TECH_WHISPER_PROMPT)


class PendingWork(unittest.TestCase):
    def test_pending_counts_reflect_unfinished_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp)
            con = wl.connect(cfg)
            seed_video(con, V1, with_summary=False)
            con.execute("INSERT INTO videos VALUES (?,?,?,?,?,?)", (V2, "t", "c", 1, None, 2))
            con.commit()
            p = wl.pipeline_pending(con, cfg)
            self.assertEqual(p["videos with no transcript attempt"], 1)
            self.assertEqual(p["transcripts without a summary"], 1)
            self.assertEqual(p["transcripts not embedded"], 1)
            con.close()


class Helpers(unittest.TestCase):
    def test_evidence_blocks_group_by_time_and_words(self):
        segs = [[float(i * 10), "word " * 20] for i in range(30)]
        blocks = wl.evidence_blocks(segs, max_seconds=60, max_words=1000)
        self.assertGreater(len(blocks), 3)
        self.assertEqual(blocks[0][0], 0.0)
        self.assertTrue(all(b[1] >= b[0] for b in blocks))

    def test_iso_date_and_note_names(self):
        self.assertEqual(wl.iso_date("20240501"), "2024-05-01")
        self.assertEqual(wl.iso_date(None), "")
        self.assertNotRegex(wl.note_name('a/b:c*d?"e<f>g|h#i^j[k]l'), r'[\\/:*?"<>|#^\[\]]')


if __name__ == "__main__":
    unittest.main()
