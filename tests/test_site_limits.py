"""Tests of the per-site limits on the shared ScaDS.AI key and of read-only
(locked) folders, through the HTTP API with the run processes stubbed out."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app import server

SHARED_KEY_RUN = {
    "llm_url": "https://llm.scads.ai/v1", "api_key": "", "model": "m", "topic": "t", "seed_entity": "s",
}
OWN_KEY_RUN = {**SHARED_KEY_RUN, "llm_url": "https://api.openai.com/v1", "api_key": "sk-own"}


def hanging_run(*args):
    """A run process that never ends by itself (a request hanging until its timeout)."""
    time.sleep(600)


class FakeProcess:
    def __init__(self):
        self.alive = True

    def is_alive(self):
        return self.alive


class SiteTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        runs = Path(self.tmp.name)
        self.launched: list[tuple[server.RunController, dict]] = []

        def launch(ctrl, run_dir, config_data):
            ctrl.process = FakeProcess()
            self.launched.append((ctrl, config_data))

        patches = [
            mock.patch.object(server, "RUNS_DIR", runs),
            mock.patch.object(server, "FOLDERS_PATH", runs / "_folders.json"),
            mock.patch.object(server, "DEFAULT_SCADS_API_KEY", "shared"),
            mock.patch.object(server, "_check_endpoint", lambda url: None),
            mock.patch.object(server, "_launch_runner", launch),
            mock.patch.object(server, "progress_counts", lambda path: {"queued": 1, "pending": 0}),
            mock.patch.dict(server.controllers, clear=True),
            mock.patch.object(server.EndpointRateLimiter, "check", lambda self, key: None),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        self.runs = runs
        self.client = TestClient(server.app)

    def start(self, payload, expected=200):
        response = self.client.post("/api/run", json=payload)
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def make_run(self, run_id, folder_id=None):
        run_dir = self.runs / run_id
        run_dir.mkdir()
        (run_dir / "runConfig.json").write_text(json.dumps({**SHARED_KEY_RUN, "pipeline": "gptkb2", "folder_id": folder_id}))
        return run_dir


class SharedKeyLimitTest(SiteTestCase):
    def test_no_limits_by_default(self):
        with mock.patch.object(server, "SHARED_KEY_RUN_SECONDS", None), \
                mock.patch.object(server, "MAX_SHARED_KEY_RUNS", None):
            self.start(SHARED_KEY_RUN)
        self.assertIsNone(self.launched[0][1]["max_runtime_seconds"])

    def test_shared_key_runs_are_limited(self):
        with mock.patch.object(server, "SHARED_KEY_RUN_SECONDS", 600):
            self.start(SHARED_KEY_RUN)
            self.start({**SHARED_KEY_RUN, "max_runtime_seconds": 120})
            self.start({**SHARED_KEY_RUN, "max_runtime_seconds": 99999})
            self.start(OWN_KEY_RUN)
        self.assertEqual([config["max_runtime_seconds"] for _, config in self.launched], [600, 120, 600, None])

    def test_limit_counts_over_resumes(self):
        run_dir = self.make_run("r1")
        with mock.patch.object(server, "SHARED_KEY_RUN_SECONDS", 600):
            server._add_shared_key_seconds(run_dir, 450.4)
            self.assertEqual(self.client.post("/api/runs/r1/resume", json=SHARED_KEY_RUN).status_code, 200)
            self.assertEqual(self.launched[-1][1]["max_runtime_seconds"], 149)
            self.launched[-1][0].process.alive = False

            server._add_shared_key_seconds(run_dir, 150)
            response = self.client.post("/api/runs/r1/resume", json=SHARED_KEY_RUN)
            self.assertEqual(response.status_code, 409)
            self.assertIn("own API key", response.json()["detail"])
            # with the user's own key the run can go on
            self.assertEqual(self.client.post("/api/runs/r1/resume", json=OWN_KEY_RUN).status_code, 200)

    def test_cap_on_runs_at_the_same_time(self):
        with mock.patch.object(server, "MAX_SHARED_KEY_RUNS", 2):
            self.start(SHARED_KEY_RUN)
            self.start(SHARED_KEY_RUN)
            self.assertIn("busy", self.start(SHARED_KEY_RUN, expected=503)["detail"])
            self.start(OWN_KEY_RUN)  # own keys are not capped
            self.launched[0][0].process.alive = False
            self.start(SHARED_KEY_RUN)

    def test_site_settings(self):
        with mock.patch.object(server, "_shared_key_minutes", 10), mock.patch.object(server, "MAX_SHARED_KEY_RUNS", 20):
            self.assertEqual(self.client.get("/api/site").json(), {"shared_key_minutes": 10, "max_shared_key_runs": 20, "label": None, "custom_endpoints": False, "run_retention_days": None})


class PublicSiteTest(SiteTestCase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(server._shared_key_starts, clear=True)
        patch.start(); self.addCleanup(patch.stop)

    def start_from(self, address, payload, expected=200):
        client = TestClient(server.app, client=(address, 50000))
        response = client.post("/api/run", json=payload)
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def test_shared_key_runs_per_day_per_address(self):
        with mock.patch.object(server, "SHARED_KEY_RUNS_PER_DAY", 2):
            self.start_from("1.1.1.1", SHARED_KEY_RUN)
            self.start_from("1.1.1.1", SHARED_KEY_RUN)
            self.assertIn("2 runs a day", self.start_from("1.1.1.1", SHARED_KEY_RUN, expected=429)["detail"])
            self.start_from("1.1.1.1", OWN_KEY_RUN)  # own keys are not counted
            self.start_from("8.8.8.8", SHARED_KEY_RUN)  # other addresses have their own count
            # a day later the address may start again
            server._shared_key_starts["1.1.1.1"] = type(server._shared_key_starts["1.1.1.1"])(
                t - server.SHARED_KEY_DAY_SECONDS - 1 for t in server._shared_key_starts["1.1.1.1"])
            self.start_from("1.1.1.1", SHARED_KEY_RUN)

    def test_no_daily_limit_by_default(self):
        for _ in range(4):
            self.start_from("1.1.1.1", SHARED_KEY_RUN)

    def test_form_options_only(self):
        with mock.patch.object(server, "FORM_OPTIONS_ONLY", True):
            for extra in ({"pacing": False}, {"pipeline": "classic"}, {"facts_multiplier": 3.0}, {"facts_multiplier": 1.5}):
                with self.subTest(extra=extra):
                    self.assertIn("not available", self.start({**SHARED_KEY_RUN, **extra}, expected=400)["detail"])
            for facts in (0.5, 1, 2):
                self.start({**SHARED_KEY_RUN, "facts_multiplier": facts})
        self.start({**SHARED_KEY_RUN, "pacing": False})  # allowed where the setting is off


class RunSettingsTest(SiteTestCase):
    def test_settings_without_key_or_bookkeeping(self):
        run_dir = self.make_run("r1")
        config = json.loads((run_dir / "runConfig.json").read_text())
        config.update(api_key="***", started_at="2026-11-04T10:00:00", folder_id="f1")
        (run_dir / "runConfig.json").write_text(json.dumps(config))
        settings = self.client.get("/api/runs/r1/settings").json()
        self.assertEqual(settings["topic"], "t")
        self.assertEqual(settings["seed_entity"], "s")
        for field in ("api_key", "started_at", "folder_id"):
            self.assertNotIn(field, settings)
        self.assertEqual(self.client.get("/api/runs/nope/settings").status_code, 404)


class OpenRouterKeyTest(SiteTestCase):
    def models(self, key_check):
        with mock.patch.object(server.urllib.request, "urlopen", key_check), \
                mock.patch.object(server, "_openrouter_models", lambda url, key: {"data": [{"id": "m/1"}]}):
            return self.client.post("/api/models", json={"llm_url": "https://openrouter.ai/api/v1", "api_key": "sk-or-x"})

    def test_rejected_key_is_reported(self):
        def rejected(request, timeout):
            raise server.urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)
        response = self.models(rejected)
        self.assertEqual(response.status_code, 401)
        self.assertIn("Invalid OpenRouter API key", response.json()["detail"])

    def test_valid_key_or_failed_check_lists_models(self):
        class Ok:
            def __enter__(self): return self
            def __exit__(self, *args): return False
        self.assertEqual(self.models(lambda request, timeout: Ok()).json(), {"models": ["m/1"]})
        def offline(request, timeout):
            raise OSError("network down")
        self.assertEqual(self.models(offline).json(), {"models": ["m/1"]})

    def key_note(self, data):
        class Answer:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self, size=-1): return json.dumps({"data": data}).encode()
        response = self.models(lambda request, timeout: Answer()).json()
        self.assertEqual(response["models"], ["m/1"])
        return response.get("key_note")

    def test_credits_of_the_key_are_shown(self):
        note = self.key_note({"limit": 5, "limit_remaining": 3.2, "limit_reset": "monthly", "usage": 1.8})
        self.assertFalse(note["warning"])
        self.assertIn("Credits left on this key: $3.20 of its $5.00 limit, resets monthly.", note["text"])

    def test_key_without_credits_is_shown_in_red(self):
        note = self.key_note({"limit": 5, "limit_remaining": 0, "usage": 5})
        self.assertTrue(note["warning"])
        self.assertIn("no credits left (its limit of $5.00 is used up)", note["text"])
        # A budget that blocks first counts, even with a positive key limit.
        note = self.key_note({"limit": 5, "limit_remaining": 4,
                              "effective_budget": {"limit_usd": 10, "remaining_usd": 0, "reset_interval": None}})
        self.assertTrue(note["warning"])
        self.assertIn("its limit of $10.00 is used up", note["text"])

    def test_key_without_a_limit_of_its_own(self):
        note = self.key_note({"limit": None, "limit_remaining": None, "usage": 0.004})
        self.assertFalse(note["warning"])
        self.assertIn("no spending limit of its own", note["text"])
        self.assertIn("Used with this key so far: <$0.01.", note["text"])

    def test_free_tier_account(self):
        note = self.key_note({"limit": None, "limit_remaining": None, "usage": 0, "is_free_tier": True})
        self.assertTrue(note["warning"])
        self.assertIn("only free models", note["text"])

    def test_unreadable_key_info_shows_nothing(self):
        self.assertIsNone(self.key_note("not a dict"))

class RunConfigWriteTest(unittest.TestCase):
    def test_concurrent_updates_keep_the_settings(self):
        import threading
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "runConfig.json").write_text(json.dumps({"topic": "t", "model": "m"}))
            def hammer(n):
                for i in range(200):
                    server._update_run_config(run_dir, **{f"k{n}": i})
            threads = [threading.Thread(target=hammer, args=(n,)) for n in range(8)]
            for t in threads: t.start()
            for t in threads: t.join()
            config = json.loads((run_dir / "runConfig.json").read_text())
            self.assertEqual((config["topic"], config["model"]), ("t", "m"))
            self.assertEqual([config[f"k{n}"] for n in range(8)], [199] * 8)
            self.assertEqual([f.name for f in run_dir.iterdir()], ["runConfig.json"])  # no temporary files left

    def test_unreadable_config_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "runConfig.json").write_text('{"topic": "t", "mod')
            server._update_run_config(run_dir, cached_size_bytes=1)
            self.assertEqual((run_dir / "runConfig.json").read_text(), '{"topic": "t", "mod')


class HardStopTest(unittest.TestCase):
    def test_server_ends_a_run_past_its_time(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(server, "_run_process_entry", hanging_run), \
                mock.patch.object(server, "SHARED_KEY_TIME_SAVE_SECONDS", 0.5):
            run_dir = Path(tmp)
            ctrl = server.RunController("hang", run_dir)
            ctrl.shared_key = True
            ctrl.hard_stop_at = time.monotonic() + 1
            server._launch_runner(ctrl, run_dir, {})
            ctrl.listener_thread.join(timeout=15)
            self.assertFalse(ctrl.process.is_alive())
            self.assertEqual(ctrl.status, "stopped")
            self.assertGreaterEqual(server._shared_key_seconds_used(run_dir), 1)
            config = json.loads((run_dir / "runConfig.json").read_text())
            self.assertEqual((config["end_reason"], config["stopped_by_user"]), ("shared_key_time", True))


class LockedFolderTest(SiteTestCase):
    def setUp(self):
        super().setUp()
        (self.runs / "_folders.json").write_text(json.dumps({"folders": [
            {"id": "show", "name": "Showcase", "locked": True},
            {"id": "mine", "name": "Mine"},
        ]}))
        self.make_run("shown", folder_id="show")
        self.make_run("free")

    def assertForbidden(self, response):
        self.assertEqual(response.status_code, 403, response.text)

    def test_folder_cannot_be_changed(self):
        self.assertForbidden(self.client.patch("/api/folders/show", json={"name": "x"}))
        self.assertForbidden(self.client.delete("/api/folders/show"))
        self.assertEqual(self.client.patch("/api/folders/mine", json={"name": "Ours"}).status_code, 200)

    def test_runs_in_it_cannot_be_changed(self):
        self.assertForbidden(self.client.delete("/api/runs/shown"))
        self.assertForbidden(self.client.patch("/api/runs/shown", json={"folder_id": None}))
        self.assertForbidden(self.client.post("/api/runs/shown/resume", json=OWN_KEY_RUN))
        self.assertEqual(self.client.post("/api/runs/bulk-delete", json={"run_ids": ["shown"]}).json()["deleted"], [])
        moved = self.client.post("/api/runs/bulk-move", json={"run_ids": ["shown"], "folder_id": "mine"}).json()
        self.assertEqual(moved["moved"], [])
        self.assertTrue((self.runs / "shown").exists())

    def test_nothing_can_be_put_into_it(self):
        self.assertForbidden(self.client.patch("/api/runs/free", json={"folder_id": "show"}))
        self.assertForbidden(self.client.post("/api/runs/bulk-move", json={"run_ids": ["free"], "folder_id": "show"}))
        self.assertForbidden(self.client.post("/api/run", json={**SHARED_KEY_RUN, "folder_id": "show"}))

    def test_other_runs_stay_free(self):
        self.assertEqual(self.client.patch("/api/runs/free", json={"folder_id": "mine"}).status_code, 200)
        self.assertEqual(self.client.delete("/api/runs/free").status_code, 200)


if __name__ == "__main__":
    unittest.main()


class RunExpiryTest(SiteTestCase):
    NOW = datetime(2026, 12, 20, 12, 0, 0)

    def setUp(self):
        super().setUp()
        (self.runs / "_folders.json").write_text(json.dumps({"folders": [
            {"id": "showcase", "name": "Showcase", "locked": True, "created_at": "2026-01-01T00:00:00"},
            {"id": "oldempty", "name": "Old, empty", "created_at": "2026-11-01T00:00:00"},
            {"id": "oldused", "name": "Old, used", "created_at": "2026-11-01T00:00:00"},
            {"id": "newempty", "name": "New, empty", "created_at": "2026-12-19T00:00:00"},
        ]}))

    def make_started_run(self, run_id, started_at, folder_id=None):
        run_dir = self.make_run(run_id, folder_id)
        server._update_run_config(run_dir, started_at=started_at)
        return run_dir

    def expire(self, days=14):
        with mock.patch.object(server, "RUN_RETENTION_DAYS", days):
            return server._expire_runs(now=self.NOW.timestamp())

    def test_old_runs_are_deleted_showcase_and_recent_ones_kept(self):
        self.make_started_run("old", (self.NOW - timedelta(days=15)).isoformat())
        self.make_started_run("recent", (self.NOW - timedelta(days=13)).isoformat(), folder_id="oldused")
        self.make_started_run("show", "2026-01-01T00:00:00", folder_id="showcase")
        self.assertEqual(self.expire(), ["old"])
        self.assertEqual(sorted(p.name for p in self.runs.iterdir() if p.is_dir()), ["recent", "show"])
        folders = [f["id"] for f in json.loads((self.runs / "_folders.json").read_text())["folders"]]
        self.assertEqual(folders, ["showcase", "oldused", "newempty"])
        self.assertEqual([run["run_id"] for run in self.client.get("/api/runs").json()["runs"]].count("old"), 0)

    def test_active_runs_are_kept(self):
        self.make_started_run("busy", "2026-01-01T00:00:00")
        ctrl = server._prepare_controller("busy", self.runs / "busy")
        ctrl.process = FakeProcess()
        self.assertEqual(self.expire(), [])
        ctrl.process.alive = False
        self.assertEqual(self.expire(), ["busy"])

    def test_resumes_do_not_extend_a_run(self):
        self.make_started_run("resumed", (self.NOW - timedelta(days=20)).isoformat())
        server._update_run_config(self.runs / "resumed", resumed_at=self.NOW.isoformat())
        self.assertEqual(self.expire(), ["resumed"])

    def test_nothing_is_deleted_without_a_retention(self):
        self.make_started_run("old", "2026-01-01T00:00:00")
        self.assertEqual(self.expire(days=None), [])
        self.assertTrue((self.runs / "old").is_dir())

    def test_site_reports_the_retention(self):
        with mock.patch.object(server, "RUN_RETENTION_DAYS", 14):
            self.assertEqual(self.client.get("/api/site").json()["run_retention_days"], 14)


class StaticPagesTest(SiteTestCase):
    def test_about_and_legal_pages(self):
        for slug in ("about", "accessibility", "imprint", "privacy", "terms"):
            for path in (f"/{slug}/", f"/{slug}"):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200, path)
                self.assertIn('href="/about/"', response.text)
        self.assertIn("arxiv.org/abs/2611.36191", self.client.get("/about/").text)
        home = self.client.get("/").text
        self.assertIn("arxiv.org/abs/2611.36191", home)
        self.assertIn('class="rail-github" href="/about/"', home)


class ScadsChatModelsTest(SiteTestCase):
    LISTED = ["Qwen/Qwen3-Embedding-4B", "black-forest-labs/FLUX.2-dev", "meta-llama/Llama-3.3-70B-Instruct",
              "new/model-not-in-info", "openai/gpt-oss-120b", "tts-1-hd"]
    MODES = [
        {"model_group": "Qwen/Qwen3-Embedding-4B", "mode": "embedding"},
        {"model_group": "black-forest-labs/FLUX.2-dev", "mode": "image_generation"},
        {"model_group": "meta-llama/Llama-3.3-70B-Instruct", "mode": "chat"},
        {"model_group": "openai/gpt-oss-120b", "mode": "chat"},
        {"model_group": "tts-1-hd", "mode": "audio_speech"},
    ]

    def models(self, model_info):
        listed = self.LISTED

        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.models = self

            def list(self):
                return type("Page", (), {"data": [type("M", (), {"id": m})() for m in listed]})()

        with mock.patch.object(server, "OpenAI", FakeOpenAI), \
                mock.patch.object(server.urllib.request, "urlopen", model_info), \
                mock.patch.object(server, "_scads_model_modes", None):
            response = self.client.post("/api/models", json={"llm_url": "https://llm.scads.ai/v1", "api_key": ""})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["models"]

    def test_only_chat_models_are_offered(self):
        modes = self.MODES
        seen = []

        class Answer:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self, size=-1): return json.dumps({"data": modes}).encode()

        def info(request, timeout):
            seen.append(request.full_url)
            return Answer()

        self.assertEqual(self.models(info),
                         ["meta-llama/Llama-3.3-70B-Instruct", "new/model-not-in-info", "openai/gpt-oss-120b"])
        self.assertEqual(seen, ["https://llm.scads.ai/model_group/info"])

    def test_all_models_when_the_info_cannot_be_read(self):
        def offline(request, timeout):
            raise OSError("network down")
        self.assertEqual(self.models(offline), self.LISTED)


class HiddenModelsTest(SiteTestCase):
    def test_hidden_models_are_not_listed_and_runs_with_them_are_refused(self):
        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.models = self

            def list(self):
                return type("Page", (), {"data": [type("M", (), {"id": m})() for m in ("a/good", "b/looping")]})()

        with mock.patch.object(server, "HIDDEN_MODELS", frozenset({"b/looping"})), \
                mock.patch.object(server, "OpenAI", FakeOpenAI), \
                mock.patch.object(server, "_scads_chat_models", lambda models, key: models):
            listed = self.client.post("/api/models", json={"llm_url": "https://llm.scads.ai/v1", "api_key": ""})
            self.assertEqual(listed.json()["models"], ["a/good"])
            for field in ("model", "ner_model", "ned_model"):
                refused = self.start({**SHARED_KEY_RUN, "model": "a/good", field: "b/looping"}, expected=400)
                self.assertIn("not offered on this site", refused["detail"])
            self.start({**SHARED_KEY_RUN, "model": "a/good"})
