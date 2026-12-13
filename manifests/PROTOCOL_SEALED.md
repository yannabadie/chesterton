# Chesterton — Pre-Registered Sealed Benchmark Protocol

**Sealed before any pilot or full benchmark API run (zero benchmark scores observed).**

## 1. Sealed Protocol Text (Verbatim — Astra Elite Pass #1 §4)

> Exclure les essais à blanc du score. Avant lecture des résultats, figer les 60 identifiants et les rangs RRF initiaux de l’extraction, distincts des rangs recalculés après nettoyage. La strate difficile comprend les 15 rangs supérieurs à 10. Les cinq rangs supérieurs à 50 restent descriptifs. Au rang 1, égalité stricte d’identifiant. G2 exige A ≥ 21/60 et (A − C ≥ 6 succès sur 60 ou A − C ≥ 3 sur 15), soit 10 ou 20 points respectivement. Publier les scores de A, B, C, A′, les gains et pertes appariés, les 12 pilotes et les 48 autres séparément. Les pilotes comptent une seule fois. Tout réglage après pilote rend l’ensemble exploratoire. Jumeaux hors score. L’analyse des cas manqués par les bras courts sera exploratoire. Les seuils sont éditoriaux. Trois victoires sans défaite donnent encore p = 0,25 au test exact bilatéral de McNemar.

## 2. Manifest Integrity & Provenance

- **Manifest file:** `manifests/pairs_manifest.json`
- **Manifest SHA-256:** `e6a7ccf0e2c629a5adbfa638cb8166e3c01905abdd4b6f955ba58d5fd9803359`
- **Extraction audit file:** `manifests/extraction_audit.json`
- **Extraction audit SHA-256:** `58e2f3f7fa9c899bbeed692030a39670aafb878909e3edded3f939c1de50a4fa`
- **Base extraction commit (frozen IDs & initial RRF ranks):** `15692b4`
- **Token estimation constant:** `CHARS_PER_TOKEN = 3.55` (unified across extraction, corpus loaders, and context builders)
- **Total token ceiling:** `MAX_TOTAL_TOKENS = 3,750,000` (observed max across all 60 pairs: `3,749,773` on `curl-008`, zero silent snapshot drops)
- **Report provenance:** `description available at extraction (initial revision unverified)`
- **Window selection note:** `localization within preselected window; prospective usage starts from last known good release`
- **Hard-stratum CLI flag:** `replay --hard-threshold 10` (evaluated strictly on frozen `initial_rrf_rank > 10`, distinct from `cleaned_rrf_rank`)

## 3. Exact Snapshot Inclusion & Exclusion Rules

- **`curl/curl` included pathspecs:** `lib/`, `src/`, `include/` (all other paths excluded, including `tests/`, `docs/`, `scripts/`, CI, build artifacts)
- **`django/django` included pathspecs:** `django/` (all other paths excluded, including `tests/`, `docs/`, `extras/`, `scripts/`)
- **Global snapshot blob exclusions (`load_snapshot_at_ref`):**
  - Non-blob Git entries and binary files containing NUL (`\x00`) bytes
  - Files exceeding `max_file_bytes = 350,000`
  - Suffixes in `DEFAULT_SKIP_SUFFIXES`: `.lock`, `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.ico`, `.pdf`, `.zip`, `.tar`, `.gz`, `.whl`, `.so`, `.dylib`, `.pyc`, `.min.js`, `.map`
  - Locale catalogs: paths containing `/locale/` or ending with `.po` / `.mo`
- **Clean-room hygiene:**
  - `snapshot_ref == fix_sha~1` and `rev_range == <window_start_ref>..<snapshot_ref>` for 60/60 pairs
  - Anonymized chronological commit IDs (`c00001..cNNNNN`), scrubbed commit subjects (`doc.title`) and messages, scrubbed CVE/GHSA/regression backrefs inside snapshot and commit diff comments (`scrub_comments=True`, `scrub_messages=True`)
  - `build_blind_bug_report` strips CVEs/GHSAs, commit SHAs, URLs, real emails (preserving `python@3.11`), tickets, causal attributions, conjectures, proposed solutions/patches, reporter/AI disclosures, release dates, OS boilerplate, and unified diff headers/paths/context lines while preserving symptoms, observed versions, reproduction scenarios, assertions, and runtime tracebacks

## 4. Frozen 60 `pair_id`s (44 `django/django` + 16 `curl/curl`)

### `django/django` (44)

`django-001`, `django-002`, `django-003`, `django-004`, `django-005`, `django-006`, `django-007`, `django-008`, `django-009`, `django-010`, `django-011`, `django-012`, `django-013`, `django-014`, `django-015`, `django-016`, `django-017`, `django-018`, `django-019`, `django-020`, `django-021`, `django-022`, `django-023`, `django-024`, `django-025`, `django-026`, `django-027`, `django-028`, `django-029`, `django-030`, `django-031`, `django-032`, `django-033`, `django-034`, `django-035`, `django-036`, `django-037`, `django-038`, `django-039`, `django-040`, `django-041`, `django-042`, `django-043`, `django-044`

### `curl/curl` (16)

`curl-001`, `curl-002`, `curl-003`, `curl-004`, `curl-005`, `curl-006`, `curl-007`, `curl-008`, `curl-009`, `curl-010`, `curl-011`, `curl-012`, `curl-013`, `curl-014`, `curl-015`, `curl-016`

## 5. Frozen `pilot_g1` Subset (12 pairs: 8 Django + 4 curl, 6 in Hard Stratum)

`curl-001`, `curl-002`, `curl-003`, `curl-011`, `django-001`, `django-002`, `django-003`, `django-004`, `django-005`, `django-006`, `django-007`, `django-011`

## 6. Frozen Hard Stratum (`initial_rrf_rank > 10` — 15 pairs: 9 Django + 6 curl, 6 in `pilot_g1`)

- **Django (9):** `django-003` *(pilot)*, `django-004` *(pilot)*, `django-006` *(pilot)*, `django-009`, `django-011` *(pilot)*, `django-025`, `django-030`, `django-039`, `django-040`
- **curl (6):** `curl-002` *(pilot)*, `curl-008`, `curl-010`, `curl-011` *(pilot)*, `curl-012`, `curl-013`

## 7. Descriptive `> 50` Subset (`initial_rrf_rank > 50` — 5 pairs, descriptive only)

`django-003` *(pilot)*, `django-011` *(pilot)*, `django-040`, `curl-002` *(pilot)*, `curl-011` *(pilot)*
