"""Offline tests of the GPTKB 2.0 disambiguation runner: a scripted fake LLM
and hashed character-trigram "embeddings" stand in for the real endpoints.

Run with:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from app.disambig import prompts as P
from app.disambig.embeddings import EMBEDDING_DIM, EmbeddingClient, VectorIndex, cluster_labels
from app.disambig.runner import DisambigConfig, DisambiguatedKBCRunner, LLMClient, StopRequested
from app.llm_errors import ContextWindowExceeded, EndpointUnusable

# No real model endpoint is ever called: reasoning-capability probing
# (app/reasoning.py, tested in test_reasoning.py) is switched off here.
_no_probing = mock.patch("app.reasoning.capability_for", lambda llm_url, api_key, model: None)


def setUpModule():
    _no_probing.start()


def tearDownModule():
    _no_probing.stop()

# What the fake model "knows": subject label -> facts. Two different Munichs:
# the film (object of notableWork) and the city (object of hasCity/livesIn).
WORLD = {
    ("Mathieu Amalric", None): [
        ("instanceOf", "actor"), ("notableWork", "Munich"), ("placeOfBirth", "Neuilly-sur-Seine"), ("birthYear", "1965"),
    ],
    ("Munich", "film"): [("instanceOf", "film"), ("director", "Steven Spielberg"), ("releaseYear", "2005")],
    ("Munich", "city"): [("instanceOf", "city"), ("country", "Federal Republic of Germany"), ("population", "1.5 million")],
    ("Steven Spielberg", None): [
        ("instanceOf", "human"), ("notableWork", "Munich"), ("directed", "Jaws"), ("born in", "Cincinnati"),
    ],
    ("Neuilly-sur-Seine", None): [("instanceOf", "commune"), ("country", "France"), ("nearCity", "Paris")],
    ("France", None): [("instanceOf", "country"), ("capital", "Paris"), ("neighbour", "Germany")],
    ("Germany", None): [("instanceOf", "country"), ("hasCity", "Munich"), ("capital", "Berlin")],
    ("Paris", None): [("instanceOf", "city"), ("country", "France")],
}
# Synonyms the fake NED accepts as the same entity.
SAME = {frozenset({"Germany", "Federal Republic of Germany"})}
CITY_PREDICATES = {"hasCity", "capital", "nearCity", "placeOfBirth", "born in"}
FILM_PREDICATES = {"notableWork", "directed"}


def kind_for(predicate: str) -> str:
    if predicate in FILM_PREDICATES:
        return "film"
    if predicate in CITY_PREDICATES:
        return "city"
    if predicate in {"country", "neighbour"}:
        return "country"
    return "thing"


def same_entity(a: str, b: str) -> bool:
    return a == b or frozenset({a, b}) in SAME


def options(user: str) -> list[tuple[str, str]]:
    return re.findall(r'^[A-J]\. \w+: "([^"]*)" \nDescription: (.*)$', user, flags=re.M)


def none_letter(user: str) -> str:
    return re.search(r"^([A-L])\. None of above\.", user, flags=re.M).group(1)


class FakeLLM:
    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        self.lock = threading.Lock()

    def count(self, kind: str) -> None:
        with self.lock:
            self.calls[kind] = self.calls.get(kind, 0) + 1

    def __call__(self, role: str, system: str, user: str, max_retries: int = 5) -> str:
        if not system:  # elicitation
            self.count("elicitation")
            label = re.search(r'Subject: "(.*)"', user).group(1)
            description = user.rsplit("Description of subject: ", 1)[1]
            kind = "film" if "film" in description else "city" if "city" in description else None
            facts = WORLD.get((label, kind)) or WORLD.get((label, None)) or []
            return json.dumps([{"s": label, "p": p, "o": o} for p, o in facts])
        if system == P.NER_SYSTEM:
            self.count("ner")
            phrase = re.search(r"Phrase: (.*) \| Statement", user).group(1)
            is_ne = phrase[:1].isupper() and not phrase[:1].isdigit()
            return json.dumps({"phrase": phrase, "is_ne": is_ne})
        if system == P.NED1_SYSTEM:
            self.count("ned1")
            target = re.search(r"Target entity: (.*)", user).group(1)
            predicate = re.search(r"Context triple: \[.*?, (.*?), ", user).group(1)
            for index, (label, description) in enumerate(options(user)):
                if same_entity(label, target) and (kind_for(predicate) in description or kind_for(predicate) == "thing"):
                    return chr(65 + index)
            return none_letter(user)
        if system.startswith(P.NEDG_SYSTEM):
            self.count("nedg")
            entity = re.search(r"Entity: (.*)", user).group(1)
            predicate = re.search(r"Triple: \[.*?, (.*?), ", user).group(1)
            return f"Description: {entity} is a {kind_for(predicate)}."
        if system == P.NED2_SYSTEM:
            self.count("ned2")
            target = re.search(r"Target entity: (.*)", user).group(1)
            target_description = re.search(r"Target entity description: (.*)", user).group(1)
            for index, (label, description) in enumerate(options(user)):
                if same_entity(label, target) and description.split(" is a ")[-1] == target_description.split(" is a ")[-1]:
                    return chr(65 + index)
            return none_letter(user)
        if system in (P.PD_SYSTEM, P.CD_SYSTEM):
            self.count("pd" if system == P.PD_SYSTEM else "cd")
            target = re.search(r"Target (?:predicate|class): (.*)", user).group(1)
            for index, (label, _) in enumerate(options(user)):
                if label.lower() == target.lower():
                    return chr(65 + index)
            return "F"
        if system.startswith(P.PDG_SYSTEM):
            self.count("pdg")
            return f"Indicates the relation {re.search(r'Predicate: (.*)', user).group(1)}."
        if system.startswith(P.CDG_SYSTEM):
            self.count("cdg")
            return f"Description: The class of all {re.search(r'Class: (.*)', user).group(1)}s."
        # Seed description (adapted NEDG prompt).
        self.count("seed")
        return "Description: Mathieu Amalric is a French actor and film director."


def fake_embeddings(texts: list[str]) -> list[np.ndarray]:
    out = []
    for text in texts:
        vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        padded = f"  {text.lower()}  "
        for i in range(len(padded) - 2):
            bucket = int(hashlib.md5(padded[i : i + 3].encode()).hexdigest()[:8], 16) % EMBEDDING_DIM
            vec[bucket] += 1.0
        out.append(vec / (np.linalg.norm(vec) or 1.0))
    return out


class RunnerTest(unittest.TestCase):
    def run_pipeline(self, **overrides):
        tmp = Path(tempfile.mkdtemp())
        run_dir = tmp / "run"
        run_dir.mkdir()
        (run_dir / "runConfig.json").write_text("{}")
        config = DisambigConfig(
            llm_url="http://fake/v1", api_key="x", model="fake", topic="French cinema",
            seed_entity="Mathieu Amalric", nthreads=4, **overrides,
        )
        events = []
        fake = FakeLLM()
        originals = (LLMClient.chat, EmbeddingClient._request)
        LLMClient.chat = lambda self, role, system, user, max_retries=5: fake(role, system, user)
        EmbeddingClient._request = lambda self, texts, max_retries=6: fake_embeddings(texts)
        try:
            runner = DisambiguatedKBCRunner(config, run_dir, events.append, threading.Event(), threading.Event())
            runner.run()
        finally:
            LLMClient.chat, EmbeddingClient._request = originals
        return run_dir, events, fake

    def test_homonyms_and_synonyms(self):
        run_dir, events, fake = self.run_pipeline()
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        statuses = [e["status"] for e in events if e["type"] == "status"]
        self.assertEqual(statuses[-1], "finished")

        munichs = db.execute("SELECT id, description FROM entities WHERE label = 'Munich'").fetchall()
        self.assertEqual(len(munichs), 2, munichs)
        self.assertEqual({"film" in d for _, d in munichs}, {True, False})

        film_id = next(i for i, d in munichs if "film" in d)
        city_id = next(i for i, d in munichs if "city" in d)
        work_objects = {r[0] for r in db.execute("SELECT object_id FROM triples WHERE predicate_label = 'notableWork'")}
        self.assertEqual(work_objects, {film_id})  # Amalric's and Spielberg's notableWork are the same film
        self.assertEqual(
            db.execute("SELECT object_id FROM triples WHERE predicate_label = 'hasCity'").fetchone()[0], city_id
        )

        # Germany and "Federal Republic of Germany" are one entity with an alias.
        germanies = db.execute("SELECT id FROM entities WHERE label LIKE '%Germany%'").fetchall()
        self.assertEqual(len(germanies), 1, germanies)
        aliases = {r[0] for r in db.execute("SELECT alias FROM entity_aliases WHERE entity_id = ?", germanies[0])}
        self.assertEqual(aliases, {"Federal Republic of Germany"})

        # One Paris, referenced from three subjects.
        self.assertEqual(db.execute("SELECT COUNT(*) FROM entities WHERE label = 'Paris'").fetchone()[0], 1)

        # Everything is resolved; literals stay literals; classes resolved.
        self.assertEqual(
            db.execute("SELECT COUNT(*) FROM triples WHERE object_status != 'finished' OR predicate_status != 'finished'").fetchone()[0],
            0,
        )
        self.assertEqual(db.execute("SELECT object_type FROM triples WHERE object_label = '1965'").fetchone()[0], "literal")
        self.assertEqual(db.execute("SELECT COUNT(*) FROM instance_triples WHERE status != 'finished'").fetchone()[0], 0)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM concepts WHERE label = 'city'").fetchone()[0], 1)
        # instanceOf is the seed predicate P0; there is no seed class, the
        # first class is created without asking the LLM about zero candidates.
        self.assertEqual(db.execute("SELECT COUNT(*) FROM concepts WHERE label = 'human'").fetchone()[0], 1)
        self.assertEqual(db.execute("SELECT label FROM concepts WHERE id = 'C0'").fetchone()[0], "actor")
        self.assertEqual(db.execute("SELECT predicate_id FROM triples WHERE predicate_label = 'instanceOf' LIMIT 1").fetchone()[0], "P0")
        # Every entity reachable in the toy world was explored, and depth is tracked.
        self.assertEqual(db.execute("SELECT COUNT(*) FROM entities WHERE status = 'unexplored'").fetchone()[0], 0)
        self.assertEqual(db.execute("SELECT depth FROM entities WHERE id = ?", (film_id,)).fetchone()[0], 1)

        html = run_dir / "html"
        self.assertTrue((html / "index.html").exists())
        self.assertTrue((html / f"{film_id}.html").exists())
        self.assertIn("Munich", (html / "index.html").read_text())
        self.assertTrue((run_dir / "triples.jsonl").exists())
        self.assertEqual(db.execute("SELECT status FROM run").fetchone()[0], "finished")

    def test_similarity_floor_blocks_dissimilar_merges(self):
        # "Federal Republic of Germany" is not similar enough to "Germany" to
        # be offered as a candidate at a floor of 0.99, so it becomes its own entity.
        run_dir, events, _ = self.run_pipeline(ned_similarity_floor=0.99)
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        labels = {r[0] for r in db.execute("SELECT label FROM entities")}
        self.assertIn("Federal Republic of Germany", labels)
        self.assertIn("Germany", labels)
        # Identical labels are still merged: one Paris, one France.
        self.assertEqual(db.execute("SELECT COUNT(*) FROM entities WHERE label = 'Paris'").fetchone()[0], 1)
        self.assertEqual([e["status"] for e in events if e["type"] == "status"][-1], "finished")

    def test_more_than_five_candidates(self):
        run_dir, _, _ = self.run_pipeline(ned_candidates=7)
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        self.assertEqual(db.execute("SELECT COUNT(*) FROM entities WHERE label = 'Munich'").fetchone()[0], 2)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM entities WHERE label LIKE '%Germany%'").fetchone()[0], 1)
        self.assertEqual(
            db.execute("SELECT COUNT(*) FROM triples WHERE object_status != 'finished'").fetchone()[0], 0
        )

    def test_entity_pages_say_why_there_are_no_facts(self):
        run_dir, _, _ = self.run_pipeline(max_bfs_depth=1)
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        eid = db.execute("SELECT id FROM entities WHERE status = 'unexplored' AND depth = 2 LIMIT 1").fetchone()[0]
        page = (run_dir / "html" / f"{eid}.html").read_text()
        self.assertIn("Waiting to be explored: beyond the BFS depth limit (1)", page)
        self.assertIn("No facts elicited for this entity.", page)
        self.assertNotIn("for this entity yet", page)

        run_dir, _, _ = self.run_pipeline(max_entities=3)
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        eid = db.execute("SELECT id FROM entities WHERE status = 'unexplored' LIMIT 1").fetchone()[0]
        page = (run_dir / "html" / f"{eid}.html").read_text()
        self.assertTrue("Waiting to be explored: the entity limit was reached" in page
                        or "Waiting to be explored: the run ended before reaching it" in page, page[:2000])

    def _stopped_run(self, **config_updates):
        """A finished run with one entity set back to unexplored, as if the run
        had ended before reaching it, and runConfig.json updated."""
        run_dir, _, _ = self.run_pipeline()
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        eid = db.execute("SELECT id FROM entities ORDER BY seq DESC LIMIT 1").fetchone()[0]
        db.execute("UPDATE entities SET status = 'unexplored' WHERE id = ?", (eid,))
        db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('end_reason', '')")
        db.commit(); db.close()
        config = {"topic": "French cinema", "seed_entity": "Mathieu Amalric", "llm_url": "http://fake/v1",
                  "api_key": "x", "model": "fake", "pipeline": "gptkb2", **config_updates}
        (run_dir / "runConfig.json").write_text(json.dumps(config))
        return run_dir, eid

    def _status_after_rewrite(self, run_dir, eid, log_lines=()):
        from app.disambig import rewrite
        (run_dir / "log.jsonl").write_text("".join(json.dumps({"message": m}) + "\n" for m in log_lines))
        originals = (LLMClient.chat, EmbeddingClient._request)
        EmbeddingClient._request = lambda self, texts, max_retries=6: fake_embeddings(texts)
        try:
            self.assertTrue(rewrite.rewrite(run_dir))
        finally:
            LLMClient.chat, EmbeddingClient._request = originals
        page = (run_dir / "html" / f"{eid}.html").read_text()
        return re.search(r"<span>Status</span><strong>([^<]*)</strong>", page).group(1)

    def test_entity_pages_say_how_the_run_ended(self):
        cases = [
            ({"end_reason": "stopped_by_user"}, (), "Waiting to be explored: the run was stopped by hand"),
            ({"end_reason": "shared_key_time", "shared_key_minutes": 10}, (),
             "Waiting to be explored: the run used up its 10 minutes on the free shared ScaDS.AI key"),
            ({"end_reason": "interrupted"}, (), "Waiting to be explored: the run was interrupted, e.g. by a server restart"),
            ({"end_reason": "crashed"}, (), "Waiting to be explored: the run ended with an error"),
            # older runs: inferred from their settings and log
            ({"stopped_by_user": True}, ("Run abc starting.",
                                         "This run uses the shared free ScaDS.AI key, so it stops after 10 minutes in total.",
                                         "Time limit on the shared ScaDS.AI key reached: run ended."),
             "Waiting to be explored: the run used up its 10 minutes on the free shared ScaDS.AI key"),
            ({"error": "Run process exited with code -15."}, (), "Waiting to be explored: the run was interrupted, e.g. by a server restart"),
            ({"max_cost": 30.0}, ("Run abc starting.", "Cost limit reached ($30.00 spent, limit $30.00)."),
             "Waiting to be explored: the run reached its cost limit ($30.00)"),
            ({"max_runtime_seconds": 3600}, ("Run abc resuming.", "Runtime limit reached."),
             "Waiting to be explored: the run reached its time limit (1h 0m 0s)"),
            ({}, (), "Waiting to be explored: the run ended before reaching it"),
        ]
        for config, log, expected in cases:
            with self.subTest(config=config):
                run_dir, eid = self._stopped_run(**config)
                self.assertEqual(self._status_after_rewrite(run_dir, eid, log), expected)

    def test_rewrite_is_offline_and_keeps_the_cost(self):
        from app.disambig import rewrite
        from app.disambig import runner as runner_module
        run_dir, eid = self._stopped_run(end_reason="stopped_by_user", llm_url="https://openrouter.ai/api/v1")
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('cost_usd', '12.5')")
        db.commit(); db.close()
        def no_network(*args, **kwargs):
            raise AssertionError("a rewrite must not contact a model endpoint")
        with mock.patch.object(runner_module, "get_reasoning_capability", no_network):
            self.assertTrue(rewrite.rewrite(run_dir))
        self.assertIn("Cost</span><strong>$12.50", (run_dir / "html" / "index.html").read_text())
        (run_dir / "knowledgeBase.db").unlink()
        self.assertTrue(rewrite.rewrite(run_dir))  # nothing to rewrite without a knowledge base
        run_dir, _ = self._stopped_run(end_reason="crashed")  # an endpoint that would be probed
        with mock.patch.object(runner_module, "get_reasoning_capability", no_network):
            self.assertTrue(rewrite.rewrite(run_dir))

    def test_rewrite_gives_up_when_told(self):
        run_dir, _ = self._stopped_run(end_reason="stopped_by_user")
        from app.disambig.report import ReportWriter
        from app.disambig import store as S
        config = DisambigConfig(llm_url="http://fake/v1", api_key="x", model="fake", topic="t", seed_entity="s")
        runner = DisambiguatedKBCRunner(config, run_dir, lambda e: None, threading.Event(), threading.Event())
        runner.db = S.connect(runner.db_path)
        self.assertFalse(ReportWriter(runner).write(full=True, final=True, keep_going=lambda: False))
        runner.db.close()

    def test_three_entity_indexes(self):
        run_dir, _, _ = self.run_pipeline(max_bfs_depth=1)
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        q = lambda c: db.execute(f"SELECT COUNT(*) FROM entities WHERE {c}").fetchone()[0]
        expected = {
            "Core entities": q("status = 'explored' AND num_triples > 0"),
            "Peripheral entities": q("status = 'explored' AND COALESCE(num_triples, 0) = 0"),
            "Unexplored entities": q("status IN ('unexplored', 'failed')"),
        }
        self.assertEqual(sum(expected.values()), q("1"))
        self.assertGreater(expected["Unexplored entities"], 0)
        index = (run_dir / "html" / "index.html").read_text()
        for title, count in expected.items():
            self.assertIn(f'{title} <span class="count-badge">{count}</span>', index)
        self.assertNotIn("Entity Index", index)

    def test_bfs_depth_limit(self):
        run_dir, _, _ = self.run_pipeline(max_bfs_depth=1)
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        explored_depths = {r[0] for r in db.execute("SELECT depth FROM entities WHERE status = 'explored'")}
        self.assertEqual(explored_depths, {0, 1})
        self.assertGreater(db.execute("SELECT COUNT(*) FROM entities WHERE depth = 2").fetchone()[0], 0)
        self.assertEqual(
            db.execute("SELECT COUNT(*) FROM triples WHERE object_status != 'finished'").fetchone()[0], 0
        )

    def run_with_elicitation(self, answer):
        """Runs the pipeline with every elicitation request answered by `answer(user)`."""
        fake = FakeLLM()
        calls = []

        def chat(self, role, system, user, max_retries=5):
            if role == "elicitation":
                calls.append(user)
                return answer(user, fake)
            return fake(role, system, user)

        tmp = Path(tempfile.mkdtemp())
        run_dir = tmp / "run"
        run_dir.mkdir()
        (run_dir / "runConfig.json").write_text("{}")
        config = DisambigConfig(llm_url="http://fake/v1", api_key="x", model="fake", topic="French cinema",
                                seed_entity="Mathieu Amalric", max_entities=3)
        events = []
        originals = (LLMClient.chat, EmbeddingClient._request)
        LLMClient.chat = chat
        EmbeddingClient._request = lambda self, texts, max_retries=6: fake_embeddings(texts)
        try:
            DisambiguatedKBCRunner(config, run_dir, events.append, threading.Event(), threading.Event()).run()
        finally:
            LLMClient.chat, EmbeddingClient._request = originals
        return sqlite3.connect(run_dir / "knowledgeBase.db"), events, calls

    def test_context_window_gives_up_at_once(self):
        def too_long(user, fake):
            raise ContextWindowExceeded("the prompt does not fit the context window of fake")
        db, events, calls = self.run_with_elicitation(too_long)
        self.assertEqual(len(calls), 1)  # neither the request nor the entity is tried again
        self.assertEqual(db.execute("SELECT stage FROM failures").fetchall(), [("context_window",)])
        logs = [e["message"] for e in events if e["type"] == "log"]
        self.assertTrue(any("larger context window" in m for m in logs))

    def test_key_without_credits_stops_the_run_resumable(self):
        fake = FakeLLM()

        def chat(self, role, system, user, max_retries=5):
            if role == "elicitation":  # what LLMClient.chat does on a 402
                self.unusable = EndpointUnusable("no_credits", "The OpenRouter API key has no credits left (...).")
                self.stop_event.set()
                raise StopRequested()
            return fake(role, system, user)

        tmp = Path(tempfile.mkdtemp())
        run_dir = tmp / "run"
        run_dir.mkdir()
        (run_dir / "runConfig.json").write_text("{}")
        config = DisambigConfig(llm_url="http://fake/v1", api_key="x", model="fake", topic="French cinema",
                                seed_entity="Mathieu Amalric")
        events = []
        originals = (LLMClient.chat, EmbeddingClient._request)
        LLMClient.chat = chat
        EmbeddingClient._request = lambda self, texts, max_retries=6: fake_embeddings(texts)
        try:
            DisambiguatedKBCRunner(config, run_dir, events.append, threading.Event(), threading.Event()).run()
        finally:
            LLMClient.chat, EmbeddingClient._request = originals
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        self.assertEqual(db.execute("SELECT value FROM meta WHERE key = 'end_reason'").fetchone()[0], "no_credits")
        self.assertEqual(db.execute("SELECT COUNT(*) FROM failures").fetchone()[0], 0)
        self.assertEqual(db.execute("SELECT status FROM entities WHERE id = 'E0'").fetchone()[0], "unexplored")
        errors = [e["message"] for e in events if e["type"] == "log" and e.get("level") == "error"]
        self.assertTrue(any("no credits left" in m for m in errors))
        statuses = [e for e in events if e["type"] == "status"]
        self.assertEqual(statuses[-1]["status"], "stopped")
        # The seed's page says why it was not explored.
        self.assertTrue(any("API key had no credits left" in page.read_text()
                            for page in (run_dir / "html").rglob("*.html")))

    def test_answer_that_breaks_off_keeps_its_complete_facts(self):
        def broken_off(user, fake):
            full = fake("elicitation", "", user)
            return full[: full.rindex("}") - 3]  # inside the last fact, "finished" as normal
        db, events, calls = self.run_with_elicitation(broken_off)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM failures").fetchone()[0], 0)
        self.assertGreater(db.execute("SELECT COUNT(*) FROM triples").fetchone()[0], 0)
        self.assertEqual(db.execute("SELECT status FROM entities WHERE id = 'E0'").fetchone()[0], "explored")
        warnings = [e["message"] for e in events if e["type"] == "log" and e.get("level") == "warning"]
        self.assertTrue(any(re.search(r"broke off in the middle; keeping its \d+ distinct complete facts", m)
                            for m in warnings))

    def test_list_cut_off_by_the_model_window_is_not_kept(self):
        def window_full(user, fake):
            full = fake("elicitation", "", user)
            raise ContextWindowExceeded("cut off at the model's window", text=full[: full.rindex("}") - 3])
        db, events, calls = self.run_with_elicitation(window_full)
        self.assertEqual(len(calls), 1)  # given up at once, as for any cut-off answer
        self.assertEqual(db.execute("SELECT COUNT(*) FROM triples").fetchone()[0], 0)
        self.assertEqual(db.execute("SELECT stage FROM failures").fetchall(), [("context_window",)])

    def at_limit(self, text):
        return ContextWindowExceeded("the answer reached GPTKB Studio's answer limit", text=text, at_answer_limit=True)

    def test_long_list_cut_off_by_the_answer_limit_is_kept(self):
        def long_list(user, fake):
            full = fake("elicitation", "", user)
            raise self.at_limit(full[: full.rindex("}") - 3])
        db, events, calls = self.run_with_elicitation(long_list)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM failures").fetchone()[0], 0)
        self.assertGreater(db.execute("SELECT COUNT(*) FROM triples").fetchone()[0], 0)
        warnings = [e["message"] for e in events if e["type"] == "log" and e.get("level") == "warning"]
        self.assertTrue(any("ran into the answer limit" in m and "repeated" not in m for m in warnings))

    def test_looping_list_is_kept_only_up_to_the_first_repeat(self):
        loop = ('[{"s": "Hammurabi", "p": "instanceOf", "o": "king"}, '
                '{"s": "Hammurabi", "p": "ruled", "o": "Babylon"}, '
                '{"s": "Hammurabi", "p": "war", "o": "Battle of the Land of the Hittites"}, '
                '{"s": "Hammurabi", "p": "ruled", "o": "Babylon"}, '
                '{"s": "Hammurabi", "p": "war", "o": "Battle of the Land of the Hittite ruler"}, '
                '{"s": "Hammurabi", "p": "war", "o": "Battle of the La')
        db, events, calls = self.run_with_elicitation(lambda user, fake: (_ for _ in ()).throw(self.at_limit(loop)))
        objects = [r[0] for r in db.execute("SELECT object_label FROM triples WHERE subject_id = 'E0' ORDER BY seq")]
        self.assertEqual(objects, ["king", "Babylon", "Battle of the Land of the Hittites"])
        warnings = [e["message"] for e in events if e["type"] == "log" and e.get("level") == "warning"]
        self.assertTrue(any("before the first repeated one (2 after it dropped" in m for m in warnings))

    def test_answer_limit_without_facts_gives_up_with_fitting_advice(self):
        db, events, calls = self.run_with_elicitation(
            lambda user, fake: (_ for _ in ()).throw(self.at_limit("Let me think about Hammurabi. First")))
        self.assertEqual(db.execute("SELECT stage FROM failures").fetchall(), [("context_window",)])
        errors = [e["message"] for e in events if e["type"] == "log" and e.get("level") == "error"]
        self.assertTrue(any("turning its thinking off" in m for m in errors))

    def test_cut_off_answer_that_parses_is_kept(self):
        def cut_off(user, fake):
            raise ContextWindowExceeded("cut off", text=fake("elicitation", "", user) + "\nAnd also")
        db, _, calls = self.run_with_elicitation(cut_off)
        self.assertEqual(db.execute("SELECT COUNT(*) FROM failures").fetchone()[0], 0)
        self.assertGreater(db.execute("SELECT COUNT(*) FROM triples").fetchone()[0], 0)

    def test_resume_is_idempotent(self):
        run_dir, _, _ = self.run_pipeline()
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        before = db.execute("SELECT COUNT(*) FROM triples").fetchone()[0]
        db.close()
        config = DisambigConfig(llm_url="http://fake/v1", api_key="x", model="fake", topic="French cinema",
                                seed_entity="Mathieu Amalric")
        fake = FakeLLM()
        originals = (LLMClient.chat, EmbeddingClient._request)
        LLMClient.chat = lambda self, role, system, user, max_retries=5: fake(role, system, user)
        EmbeddingClient._request = lambda self, texts, max_retries=6: fake_embeddings(texts)
        try:
            DisambiguatedKBCRunner(config, run_dir, lambda e: None, threading.Event(), threading.Event()).run()
        finally:
            LLMClient.chat, EmbeddingClient._request = originals
        self.assertEqual(fake.calls, {})  # nothing left to do, no LLM calls
        db = sqlite3.connect(run_dir / "knowledgeBase.db")
        self.assertEqual(db.execute("SELECT COUNT(*) FROM triples").fetchone()[0], before)


class UnitTest(unittest.TestCase):
    def test_parse_choice(self):
        self.assertEqual(P.parse_choice("B"), 2)
        self.assertEqual(P.parse_choice("B. Entity: Munich"), 2)
        self.assertIsNone(P.parse_choice("F"))
        self.assertIsNone(P.parse_choice("A or B"))  # ambiguous -> treated as none
        self.assertEqual(P.parse_choice("G", unsure=True), "unsure")
        self.assertEqual(P.parse_choice("G"), 7)  # out of range -> caller retries
        self.assertIsNone(P.parse_choice("G", "A-F"))
        self.assertEqual(P.parse_choice("<think>maybe A? or C</think>\nC"), 3)

    def test_parse_elicitation_keeps_the_complete_facts_of_a_cut_off_answer(self):
        cut_off = (
            '[\n  {"s": "Christmas Oratorio", "p": "composer", "o": "Johann Sebastian Bach"},\n'
            '  {"s": "Christmas Oratorio", "p": "catalogue number", "o": "BWV 248"},\n'
            '  {\n    "s": "Christmas Oratorio",\n    "p": "source text",\n    "o": "Isa'
        )
        for text in (cut_off, "```json\n" + cut_off,
                     '{"facts": [{"subject": "A", "predicate": "p", "object": "B"}, {"subject": "A", "predi'):
            facts = P.parse_elicitation(text)
            self.assertIsInstance(facts, P.SalvagedFacts, text)
            self.assertGreaterEqual(len(facts), 1)
        self.assertEqual([f["object"] for f in P.parse_elicitation(cut_off)], ["Johann Sebastian Bach", "BWV 248"])
        complete = P.parse_elicitation('[{"s": "A", "p": "p", "o": "B"}]')
        self.assertNotIsInstance(complete, P.SalvagedFacts)
        self.assertEqual(len(complete), 1)
        for garbage in ("I cannot help with that.", '[{"s": "A", "p"', "[1, 2, 3"):
            with self.assertRaises(P.ParsingError, msg=garbage):
                P.parse_elicitation(garbage)

    def test_parse_elicitation_formats(self):
        mini = P.parse_elicitation('```json\n[{"s": "X", "p": "a", "o": "Y"}]\n```')
        gptkb = P.parse_elicitation('{"facts": [{"subject": "X", "predicate": "a", "object": "Y"}]}')
        self.assertEqual(mini, gptkb)
        self.assertEqual(P.parse_elicitation("Sure! [] "), [])

    def test_parse_ner_and_description(self):
        self.assertTrue(P.parse_ner('{"phrase": "Paris", "is_ne": true}'))
        self.assertFalse(P.parse_ner('{"phrase": "1965", "is_ne": "false"}'))
        self.assertEqual(P.parse_description("Description: A city."), "A city.")

    def test_language_adaptations(self):
        self.assertIn("istanzaDi", P.instance_of_labels("it"))
        self.assertIn("english named entity", P.ner_system_prompt("en"))
        self.assertNotIn("english", P.ner_system_prompt("de"))
        self.assertNotIn("Latin script", P.ner_system_prompt("de"))

    def test_clustering_matches_threshold(self):
        vectors = np.stack(fake_embeddings(["Munich", "Munich ", "München", "Paris"]))
        labels = cluster_labels(vectors, 0.15)
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[3])

    def test_parse_choice_verbose_fallback(self):
        # GPTKB 2.0's rule sees "A" (the article) and "D": ambiguous; the stated answer decides.
        self.assertEqual(P.parse_choice("The target is a character in the show, so the answer is D."), 4)
        self.assertEqual(P.parse_choice("F. \n\nThe target is a character, not an actor."), None)
        self.assertIsNone(P.parse_choice("A city is not D."))
        self.assertEqual(P.parse_choice("Answer: C"), 3)

    def test_vector_index_dedupes_aliases(self):
        index = VectorIndex()
        index.add(["E0", "E1", "E0"], np.stack(fake_embeddings(["Germany", "Berlin", "Federal Republic of Germany"])))
        self.assertEqual(index.search(np.stack(fake_embeddings(["Germany"])), 2)[0], ["E0", "E1"])
        self.assertEqual(index.search(np.stack(fake_embeddings(["Federal Republic of Germany"])), 1)[0], ["E0"])

    def test_vector_index_similarity_floor(self):
        index = VectorIndex()
        index.add(["E0", "E1"], np.stack(fake_embeddings(["Paris", "Berlin"])))
        scored = index.search_scored(np.stack(fake_embeddings(["Paris"])), 2)[0]
        self.assertEqual(scored[0][0], "E0")
        self.assertAlmostEqual(scored[0][1], 1.0, places=5)
        self.assertEqual(index.search(np.stack(fake_embeddings(["Paris"])), 2, min_similarity=0.9), [["E0"]])

    def test_vector_index(self):
        index = VectorIndex()
        index.add(["E0", "E1", "E2"], np.stack(fake_embeddings(["Paris", "Berlin", "Parisian"])))
        self.assertEqual(index.search(np.stack(fake_embeddings(["Paris"])), 2)[0], ["E0", "E2"])
        self.assertEqual(len(index.search(np.stack(fake_embeddings(["x"])), 10)[0]), 3)


if __name__ == "__main__":
    unittest.main()


class EndpointRoutingTest(unittest.TestCase):
    """Each role's request goes to its own endpoint, with that endpoint's key."""

    def test_roles_use_their_endpoints(self):
        from types import SimpleNamespace

        config = DisambigConfig(
            llm_url="https://api.openai.com/v1", api_key="sk-user", model="gpt-5.4-mini", topic="t", seed_entity="s",
            ner_model="google/gemma-4-26B-A4B-it", ner_llm_url="https://llm.scads.ai/v1", ner_api_key="scads-shared",
            ned_model="Qwen/Qwen3.8-27B", ned_llm_url="https://llm.scads.ai/v1", ned_api_key="scads-shared",
        )
        client = LLMClient(config, threading.Event(), lambda message, level: None)
        self.assertEqual(len(client.endpoints), 2)
        calls = []

        def fake_endpoint(endpoint):
            def create(**request):
                calls.append((endpoint.url, endpoint.api_key, request["model"], "temperature" in request))
                response = SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="A"))],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1, total_tokens=11),
                )
                return SimpleNamespace(parse=lambda: response, headers={})
            completions = SimpleNamespace(with_raw_response=SimpleNamespace(create=create))
            return SimpleNamespace(chat=SimpleNamespace(completions=completions))

        for endpoint in client.endpoints.values():
            endpoint.client = fake_endpoint(endpoint)
        for role in ("elicitation", "ner", "ned"):
            client.chat(role, "system", "user")
        self.assertEqual(calls[0][:3], ("https://api.openai.com/v1", "sk-user", "gpt-5.4-mini"))
        self.assertFalse(calls[0][3])  # no temperature for OpenAI's GPT-5 models
        self.assertEqual(calls[1][:3], ("https://llm.scads.ai/v1", "scads-shared", "google/gemma-4-26B-A4B-it"))
        self.assertEqual(calls[2][:3], ("https://llm.scads.ai/v1", "scads-shared", "Qwen/Qwen3.8-27B"))
        self.assertTrue(calls[1][3])
        self.assertEqual(client.model_label("ned"), "Qwen/Qwen3.8-27B (llm.scads.ai)")
        self.assertTrue(client.cost_tracked())  # the OpenAI part is priced, ScaDS is free
        self.assertTrue(client.has_pricing())
