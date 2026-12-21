# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Upgraded laya from 0.4.7 to 0.6.0, and raised the minimum from `laya>=0.4.1` to
  `laya>=0.4.25`, the first release with the `vega` argument the server now passes (below).
  Answers are unchanged: `presets.py` is identical across these releases. In the modules that load
  checkpoints and run inference, `agent.py` now reads the option count from the sequence it built
  (the same `render_options` count as before), `common.py` gains a check on `ece_score`'s `bins`
  and treats a temperature too wide for a double as the neutral fallback instead of crashing the
  load, and 0.4.15 speeds up the confidence score and batch collation without changing any value
  the server reports. 0.4.30 adds CPU-only fast paths for the decision head and, from 512 tokens,
  for the encoder's sliding-window attention; the ONNX answer-parity check
  (`scripts/verify_parity.py`) still passes on CPU for `english`, `multilingual` and
  `typed-decisions`, including a 512-token state that takes the windowed path. The rest is
  documentation, long-document and batch prediction, and integrations this server does not use.
  0.4.31 to 0.4.34 leave `router.py`, `agent.py`, `common.py`, `presets.py` and `confidence.py`
  byte-identical; they change only temperature and binning fitting (`Agent.calibrate`), the
  opt-in option-stability hook, the vega lane the server turns off, and integrations.
  0.5.0 makes `laya.Agent()` and `laya.load()` load vegaml's engine instead of a classic
  checkpoint when the call names no checkpoint. The server is unaffected: laya's `Router` builds
  every agent with its checkpoint's repo and subfolder named, which keeps it on the classic
  encoder, and the ONNX scripts name theirs too. Through 0.5.2, `router.py`, `common.py`,
  `presets.py` and `confidence.py` stay byte-identical to 0.4.34, and `agent.py` changes only in
  that dispatch. 0.5.7 leaves all five byte-identical to 0.5.2; it changes only language
  detection (below), the vega and serving modules the server does not use, and drops 0.5.2's
  `laya.Learner` and `laya.Escalator`, which the server never used. 0.5.12 changes no answer,
  default or routing decision the server relies on: `agent.py` reads checkpoint and calibration
  JSON that starts with a UTF-8 BOM, keeps `warmup()` within `max_len`, and refuses `load()`
  options it used to drop; `router.py` reports vega's repo for an explicit `model="vega"` and
  stops retrying `Router.predict`/`predict_batch` on a `TypeError`, neither of which the server
  calls; `lang.py` changes only comments. 0.6.0 reverses 0.5.0: `laya.Agent()` and
  `laya.load()` with no checkpoint named load the English encoder again. `common.py`,
  `presets.py`, `confidence.py` and `lang.py` stay byte-identical to 0.5.12, and `agent.py`
  changes only in that dispatch. Its `router.py` changes only the vega lane, which the server
  turns off (below).
  laya now depends on `vegaml`, which adds it and `cryptography` (about 12 MB) to the install.
  `GET /v1/models` now reports a `release_date` of `2026-12-09`.
- The server turns off laya's new vega lane. Since 0.4.25, laya's `Router` defaults to
  `vega="auto"`, which is on whenever `vegaml` is installed, and laya now installs it. That lane
  routes any state past about 8192 estimated tokens to a separate vegaml model that is none of the
  checkpoints this server serves. Inherited, a long state that has always been a 422 ("state
  exceeds model budget") would instead have been routed to `vega`, and loading it downloads that
  model in the middle of the request and evicts a resident checkpoint. The server now builds its
  `Router` with `vega=False`, so routing and the 422 behave as they did on 0.4.21. laya 0.6.0
  widens the lane: questions worded like the fitted heads it ships for its tool-calling,
  model-routing and ai-ops-triage workflows go to `vega`, and a new `vega_default` (also read from
  a `LAYA_VEGA_DEFAULT` environment variable) can send all text there. With the lane off, neither
  applies, and setting `LAYA_VEGA_DEFAULT` on the server changes no routing.
- Routing for `jev-*` models recognizes more English. laya 0.4.14 grew its English word list from
  34 to 116 words ("how", "could", "they", "never", ...), so short English states it used to call
  undecided are now identified as English. With the default `LAYA_SERVER_DEFAULT_CHECKPOINT` of
  `english` they reach the same checkpoint as before; a server that sets it to `multilingual` now
  sends them to `english` instead.
- Routing for `jev-*` models recognizes more Vietnamese. laya's non-English letter set gained the
  Vietnamese tone-marked letters (`ả`, `ạ`, `ề`, `ơ`, `ư`, ...). A state whose only diacritics are
  those letters, such as "Cảm ơn bạn nhiều", used to be undecided and now goes to `multilingual`;
  with the default `LAYA_SERVER_DEFAULT_CHECKPOINT` of `english` it used to reach `english`.
  English text stays on `english` only while at most one word carries such a letter, so "a great
  phở at the café", whose `phở` did not count before, moves from `english` to `multilingual`
  whichever default is set. With a single such word it still reaches `english`.
- Routing for `jev-*` models recognizes more Spanish and Portuguese. laya 0.5.7 adds their
  unaccented spellings and more everyday words to its stopword lists ("puedo", "estoy",
  "todavia", "hola" in Spanish; "faco", "eles", "amanha" in Portuguese), for ticket pipelines
  that strip accents. Short states such as "puedo cambiar mi contrasena?" or "eles nao
  responderam ate amanha" used to be undecided and now go to `multilingual`; with the default
  `LAYA_SERVER_DEFAULT_CHECKPOINT` of `english` they used to reach `english`. English text with a
  stray Spanish phrase ("the deploy failed again desde ayer") still reaches `english`.
- On CUDA, a `LAYA_CUDA_AMP` value laya cannot parse now fails the checkpoint load; laya used to
  ignore it and use the checkpoint's own precision. `fp32` and `float32` are newly accepted and
  turn autocast off.

## [0.2.1] - 2026-10-21

### Changed

- Upgraded laya from 0.4.1 to 0.4.7; the minimum stays `laya>=0.4.1`. Answers are unchanged:
  `presets.py` is identical across these releases, and the changes to the modules that load
  checkpoints and run inference (`agent.py`, `common.py`) are confined to diagnostics and
  documentation. The rest touch batch prediction, confidence gating and other options this server
  does not use. `GET /v1/models` now reports a `release_date` of `2026-10-14`.

### Fixed

- A zstd-compressed request body returned `500`. `typesafe-sdk` 0.7.5 and later compress bodies of
  1024 bytes or more that way by default, on Python 3.14 or with the SDK's `zstd` extra. Bodies
  sent with `Content-Encoding: zstd` are now decompressed, and `LAYA_SERVER_MAX_BODY_BYTES` also
  bounds their decompressed size. Any other encoding is a `422`. On Python 3.12 and 3.13 this
  adds a dependency on `backports-zstd`.
- A request body that is not valid JSON, including one that is not UTF-8 or nests too deeply,
  returned `500`. It is now a `422`.

## [0.2.0] - 2026-10-08

### Changed

- Upgraded laya from 0.3.4 to 0.4.1; the minimum is now `laya>=0.4.1`. Answers on english and
  typed-decisions choice questions with 11 or more options are noticeably less confident, because
  laya now clamps the checkpoints' `choice:11+` temperature from 0.1006 to 0.5. Questions with
  fewer options score exactly as before on `cpu` and `cuda`. On `mps`, laya now runs requests with
  five or more questions in fp16, so their probabilities can differ in the last digits.
- Questions laya 0.4 refuses are now rejected with `422` before inference, with laya's message:
  blank `instructions`, noul `criteria` keys other than `true`/`false` (matched
  case-insensitively), null score levels, and list-form choice labels that are null, non-scalar or
  duplicated.
- Question fields other than `type`, `instructions` and `criteria` are ignored. laya 0.4 would
  otherwise act on its own `labels` and `option_order` fields, which Jev does not have.
- `LAYA_SERVER_PRELOAD` set to only commas or spaces now preloads all three checkpoints, as an
  empty value already did.

### Added

- `LAYA_SERVER_DEFAULT_CHECKPOINT` (default `english`): where a `jev-*` request goes when language
  detection cannot identify the state's language. laya 0.4 changed its own fallback to
  `multilingual`; the server keeps `english`, so the upgrade does not reroute such requests.

### Fixed

- A list-form choice with an unhashable label (`[["a"], "b"]`) returned `500`; it is now a `422`.
- Kept laya 0.4's new response fields off the wire: `answer_confidence` on every answer, and
  `state_tokens`, `truncated` and related diagnostics in `usage`, which now carries only
  `input_tokens` and `output_tokens`.
- Score levels written as objects or arrays are echoed in `legend` as written, not as the JSON
  text laya 0.4 renders them to.
- The budget check now tokenizes under laya's tokenizer lock. laya 0.4 mutates the shared
  tokenizer while encoding options, so an unlocked call could fail concurrent requests.
- Language detection runs off the event loop. laya 0.4 scans every field of a structured state,
  where 0.3.4 stopped after 4000 characters.

## [0.1.0] - 2026-09-20

### Added

- `POST /v1/systemone`, wire-compatible with [TypeSafe's Jev API](https://docs.typesafe.ai/api),
  backed by local [Laya](https://github.com/NandhaKishorM/laya) checkpoints. Pointing
  `TYPESAFE_BASE_URL` at this server is the only change a TypeSafe client needs.
- A validation layer that rejects malformed questions with `422` instead of the raw
  `KeyError`/`AttributeError`/numpy errors Laya raises, and rejects oversized state rather than
  letting Laya silently truncate it.
- Single-owner concurrency around Laya's `Router`, which has no internal locking: every
  checkpoint is preloaded, `max_loaded` covers all of them so eviction never runs mid-request,
  and each checkpoint has its own lock.
- Optional Bearer auth, enforced only when `LAYA_SERVER_API_KEY` is set.
- A CPU-only Docker image (~1.6GB) running as a non-root user, with checkpoints downloaded at
  runtime into a mounted cache volume.
- Compatibility tests that parse responses with TypeSafe's own `SystemOneResponse` model.
- `GET /v1/models`, matching Jev's endpoint of the same name. Lists the three Jev aliases plus
  Laya's own checkpoint names, since all six are accepted by the `model` field.
- `GET /health` (liveness) and `GET /ready` (readiness, reporting resident checkpoints and the
  device actually in use). Both skip auth and take no inference lock; the container
  `HEALTHCHECK` uses `/ready`.

### Fixed

- A question with many options and an empty state returned 500 instead of 422: Laya's
  `head_max_len` limit is tighter than Jev's documented 255-option ceiling, and was not checked.
  Laya errors during inference are now reported as 422 rather than reaching the client as a 500.
- `LAYA_SERVER_LOG_LEVEL` was parsed and documented but applied to no logger.
- The API key was compared with `!=`; it now uses `secrets.compare_digest`.
- Request bodies are now capped by `LAYA_SERVER_MAX_BODY_BYTES`, and budget validation runs off
  the event loop, so a large request no longer stalls the health probes.
- `GET /ready` no longer reorders the router's LRU list as a side effect of being probed.
- Backpressure is tracked per checkpoint, so a queue on one no longer returns 529 for an idle one.
- `GET /ready` reports a device per checkpoint rather than letting one stand in for the server,
  and withholds the inventory when an API key is configured.
- A readiness probe failure returns 503 rather than a 500 traceback.
- `GET /v1/models` derives its catalog and its `release_date` from the installed laya, so neither
  can silently drift.
- A non-numeric `LAYA_SERVER_MAX_QUEUE` or `LAYA_SERVER_MAX_BODY_BYTES` now fails with a message
  naming the variable and the value instead of a bare traceback.

### Known divergences from Jev

See [the README](README.md#known-divergences-from-jev): a much smaller context window,
non-comparable `usage.input_tokens`, silent option-text truncation, and answers that come from
Laya rather than Jev.

[Unreleased]: https://github.com/pambrose/laya-server/compare/0.2.1...HEAD
[0.2.1]: https://github.com/pambrose/laya-server/compare/0.2.0...0.2.1
[0.2.0]: https://github.com/pambrose/laya-server/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/pambrose/laya-server/releases/tag/0.1.0
