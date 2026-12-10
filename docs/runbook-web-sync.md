# Web sync: the happy flow

Changed help pages → local → hosted. This page is for the run where nothing goes wrong. If
a line does not look as described, stop and open [maintainer-runbook.md](maintainer-runbook.md).

## Before you start

```bash
make docker-up          # local Weaviate and the pinned Ollama
make sync-preflight     # no FAIL; latest backup under 7 days old
```

## A. Refresh local

| # | Command | Good result | You decide |
|---|---|---|---|
| 1 | `make sync-inventory` | A list of modified, new and removed pages | Nothing listed: you are done |
| 2 | `make sync-plan` | `failures 0`, `policy: within` | Which removal candidates to delete |
| 3 | The `next:` line from step 2 | `status: applied`, every gate `OK` | Answer `y` after reading the summary |
| 4 | `make sync-inventory` | `modified 0, new 0, removed 0` (except pages you kept) | |

**Removals (step 3).** Nothing is deleted unless you name it:

```bash
make sync-apply RUN=runs/<id> CONFIRM_REMOVALS='<url> <url>'
```

| Candidate shows | Meaning | Name it? |
|---|---|---|
| `gone 404` | deleted | yes |
| `redirect` | moved or renamed | yes |
| `still-served` | the page still exists | no, it is refused |

Deleting a page also deletes its screenshot descriptions. The sync does not recreate them
for a renamed page.

## B. Check the questions

Search `config/golden_questions.yaml` for each removed URL and point it to the new page.
Re-check the facts of questions about changed pages.

## C. Promote to hosted

| # | Command | Good result |
|---|---|---|
| 5 | `make promote-plan` | Adds, replaces and deletes you can explain, `policy: within` |
| 6 | The `next:` line **plus** `CANARY_ONLY=1` | `status: canary-ok`, one object written |
| 7 | `make promote-plan` | A **new** plan, one change fewer |
| 8 | The `next:` line, without `CANARY_ONLY` | `status: promoted`, every gate `OK` |
| 9 | `make promote-plan` | `0` everywhere: `next: nothing to promote` |

Every write to hosted makes older plans stale. Never reuse a `RUN=` after step 6.

## D. Close

1. Ask the questions in `config/canaries.yaml` in the live app.
2. Add a row to "Content promotions" in `CHANGELOG.md`: date, change, hosted chunk count,
   `promote-after` backup.
3. Commit the golden questions and the changelog on a branch, and merge.

## Noise you can ignore

Pydantic and Weaviate-client deprecation warnings, `Truncating text from N to 400 words`,
and `ResourceWarning` lines about sockets.

## When to leave this page

| Signal | Go to |
|---|---|
| Any `FAIL` in the preflight | runbook section 2 |
| `policy: needs_review` (exit 10) | runbook section 3, step 2 |
| `Refused, nothing was written` | read the reason; a stale plan means plan again |
| `Failed:` or `gate-failed` | runbook section 5, before running anything else |
| The code changed since the last promotion, or a long gap | rehearse first: runbook section 4, step 2 |
