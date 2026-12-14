# GPTKB Studio

GPTKB Studio is a web application for building small, topic-specific knowledge
bases from what a large language model knows. You choose a topic, a seed
entity and a model; GPTKB Studio asks the model for facts about the seed as
subject–predicate–object triples, recognizes the named entities among the
objects, decides whether each one is an entity it already has or a new one,
and then asks about the new ones, round after round, until nothing new is left
or a budget runs out.

Entities, relations and classes are disambiguated during construction with the
pipeline of [GPTKB 2.0](https://github.com/Knowledge-aware-AI/GPTKB2_disambiguation_on_the_fly),
so the result has canonical identifiers rather than strings, and every merge
decision can be inspected.

A hosted instance runs at <https://gptkbstudio.scads.ai/>.

## Features

- **Any model, any OpenAI-compatible endpoint:** presets for ScaDS.AI, OpenAI
  and OpenRouter, or, with `MINIGPTKB_ALLOW_CUSTOM_ENDPOINTS=1`, a custom URL (e.g. a self-hosted vLLM server; on a local network only with `MINIGPTKB_ALLOW_PRIVATE_ENDPOINTS=1` as well). One model
  does all three tasks (fact elicitation, named entity recognition,
  disambiguation) unless NER and NED are given models of their own under
  *Advanced*.
- **Topic-scoped, multilingual elicitation:** 11 pre-packaged prompt languages, an editable
  prompt, open, example-driven or fixed-ontology schema.
- **Budgets:** caps on entities, BFS depth, cost (USD) and runtime. Entity and
  depth caps stop the exploration but let pending disambiguation finish.
- **Live view:** metrics, the current pipeline step and the log stream into
  the browser; runs can be paused, stopped and resumed, also after a server
  restart.
- **Controllable merging:** a slider trades fewer wrong merges for more
  duplicates by restricting which existing entities are offered as matches.
- **Results:** a browsable HTML report per run (statistics, an interactive
  graph, one page per entity with its disambiguation trace) and a SQLite
  database with entities, relations, classes, aliases, triples and every
  disambiguation decision.
- **Shared, rate-limited endpoints:** requests are paced per model below the
  limits the endpoint reports.

## How a run works

Each run is a separate worker process. In every round it runs the GPTKB 2.0
stages on whatever items are ready for them:

```
NEDG -> NED2 -> NED1 -> Elicitation -> PDG -> CDG -> PD -> CD -> NER
```

- **Elicitation** asks for the facts about unexplored entities.
- **NER** classifies each triple's object as a named entity or a literal.
- **NED1** matches an object against the most similar existing entities, using
  its triple as context; **NEDG** writes a description for objects without a
  match, and **NED2** matches again using that description, or creates a new
  entity.
- **PD/PDG** and **CD/CDG** do the same for relations and classes.

Candidates are retrieved by label embedding (Qwen3-Embedding-4B). The state of
a run lives in `runs/<run id>/knowledgeBase.db`, which is also its export and
what a resumed run continues from.

The original crawler, which identifies entities by their names as in the
miniGPTKB method it grew out of, is
kept in `app/runner.py`; runs made with it stay viewable and resumable, and new
ones can be started through the API with `"pipeline": "classic"`.

## Running it

Requirements: Python 3.11 or newer.

```bash
pip install -r requirements.txt
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000>.

> **Embeddings need a ScaDS.AI key.** Disambiguation retrieves its candidates
> with the embedding model Qwen3-Embedding-4B, which GPTKB Studio calls on the
> ScaDS.AI inference service with the key in `SCADS_API_KEY`, whatever endpoint
> the language models use. Without that key, runs with disambiguation fail. To
> run GPTKB Studio without one, point the embeddings to another OpenAI-compatible
> embeddings endpoint (e.g. Qwen3-Embedding-4B served locally with vLLM or
> Ollama): the endpoint and model are set in `app/disambig/runner.py`
> (`SCADS_EMBEDDING_URL`, `DEFAULT_EMBEDDING_MODEL`) and the key in
> `app/server.py`. With a different embedding model, the similarity thresholds
> of the entity-merging slider and of label clustering may need adjusting.

Environment variables (on/off settings take `1`/`true`/`yes`/`on` or `0`/`false`/`no`/`off`; any other value stops the server at start):

| Variable | Purpose |
|---|---|
| `SCADS_API_KEY` | Key for the ScaDS.AI inference service. Used for label embeddings, and for model calls on ScaDS.AI when the user leaves the API key field empty. |
| `MINIGPTKB_RUNS_DIR` | Where run folders are kept (default: `runs/`). |
| `MINIGPTKB_SHARED_KEY_MINUTES` | How many minutes one run may use the shared key, in total over all its sessions; the server ends it after that (default: no limit). |
| `MINIGPTKB_MAX_SHARED_KEY_RUNS` | How many runs may use the shared key at the same time (default: no limit). |
| `MINIGPTKB_SHARED_KEY_RUNS_PER_DAY` | How many runs one address may start or resume on the shared key within 24 hours (default: no limit). Counted in memory only, so no addresses are stored. |
| `MINIGPTKB_FORM_OPTIONS_ONLY` | Set to `1` on a public instance to refuse run settings the form does not offer (pacing off, the classic pipeline, other numbers of facts per entity). |
| `MINIGPTKB_ALLOW_CUSTOM_ENDPOINTS` | Set to `1` to allow model endpoints other than the ones the form offers (ScaDS.AI, OpenAI, OpenRouter), e.g. on an internal instance or for a self-hosted model. By default the form has no custom URL and the server refuses any other endpoint. |
| `MINIGPTKB_RUN_RETENTION_DAYS` | Delete runs this many days after they were started, checked hourly (default: runs are kept). Runs in read-only folders (see below) and active runs are never deleted; unlocked folders as old as that and without runs are removed too. The page then says so under the folder picker. |
| `MINIGPTKB_HIDDEN_MODELS` | Comma-separated model ids this site does not offer, e.g. models that give unusable answers: left out of the model lists, and runs naming them are refused (default: none). |
| `MINIGPTKB_SITE_LABEL` | A label shown in red under the app name, e.g. `Sandbox` on an internal test instance (default: none). |
| `MINIGPTKB_BLOCKED_ENDPOINT_NETWORKS` | Comma-separated address ranges that may not be used as model endpoints either, e.g. an institution's own networks whose services have public addresses but are meant for internal use only (default: none). |
| `MINIGPTKB_ALLOWED_ENDPOINT_URLS` | Comma-separated base URLs exempt from `MINIGPTKB_BLOCKED_ENDPOINT_NETWORKS`, e.g. the inference API the instance is meant to use (`https://llm.example.org/v1`): exactly that base URL and paths under it, nothing else on that host (default: none). |
| `MINIGPTKB_ALLOW_PRIVATE_ENDPOINTS` | Set to `1` to allow model endpoints on private, loopback or link-local addresses (e.g. a model served with vLLM or Ollama on the same machine). By default such endpoints are refused, so that users of a hosted instance cannot make the server call its own network. |

API keys that users enter in the form are passed to the run in memory only:
they are never written to disk, and they are sent only to the endpoint they
were entered for.

A custom endpoint must be a plain base URL (no `?`, `#`, `%`, `;`, `@`, `..` or
login details), and the server only requests its model API (paths ending in
`/models`, `/chat/completions` or `/embeddings`), checking the address again
when it connects. Error answers of endpoints other than ScaDS.AI, OpenAI and
OpenRouter are shown with their HTTP status only, not with their text.

`deploy/` contains an example systemd unit and environment file for a hosted
instance.

A folder can be made read-only, e.g. for showcase runs on a public instance,
by adding `"locked": true` to its entry in `<runs dir>/_folders.json` on the
server. Nobody can then rename or delete it, delete, move, resume or stop its
runs, or put other runs into it; its runs can still be explored, watched and
downloaded, and they are never deleted by `MINIGPTKB_RUN_RETENTION_DAYS`.

## Repository layout

| Path | Contents |
|---|---|
| `app/server.py` | FastAPI server: REST API, run processes, event stream, run list and folders, per-site limits, downloads |
| `app/disambig/` | The disambiguation pipeline: runner (`runner.py`), prompts and answer parsers (`prompts.py`, `prompts/`), SQLite schema (`store.py`), embeddings and candidate retrieval (`embeddings.py`), pacing below rate limits (`throttle.py`), HTML report (`report.py`, `assets/`) |
| `app/runner.py` | The original string-identity crawler, and shared prompt building and pricing |
| `app/endpoints.py` | Checks every model request, redirects included: plain base URLs only, model API paths only, no private, loopback or link-local addresses (checked again when connecting), and unknown endpoints' error text replaced by their HTTP status |
| `app/reasoning.py` | Finds out which reasoning controls (on/off, effort levels) a model has, by probing it |
| `app/heartbeat.py` | Status lines in the log while a run waits for model answers, and warnings about slow requests |
| `app/llm_errors.py` | Recognizes prompts or answers that exceed a model's context window |
| `app/redact.py` | Removes API keys from log lines and failure records |
| `app/usage.py` | Per-run counts of model calls and tokens (`usage.json`) |
| `app/static/` | The browser application (plain JavaScript, no build step), the about page and the legal pages |
| `app/vendor/` | vis-network, for the graph view |
| `deploy/` | Example systemd unit and environment file for a hosted instance |
| `tests/` | Unit tests: `python -m unittest discover -s tests` |

## Citation

TBA

## License

GPTKB Studio is released under the
[Creative Commons Attribution 4.0 International](LICENSE) license.

The prompts in `app/disambig/prompts/` are taken from the GPTKB 2.0 repository
and remain under the Apache License 2.0 (`app/disambig/prompts/LICENSE-GPTKB2`,
source commit in `app/disambig/prompts/SOURCE`). `app/vendor/vis-network.min.js`
is dual-licensed under the Apache License 2.0 and MIT.
