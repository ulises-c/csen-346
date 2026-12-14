# Plan: reconcile the 5090 runs with the journal reruns, and redo the sample-size write-up

Written 2026-12-14 on cachy. **Run it on the MacBook (M5 Max)**: the new runs' dialogue tarballs
are in `~/csen346-archive/` there. Branch: `docs/mele-partner-data-reconcile` (based on
`feat/journal-phase1-side-items` at `66b2b48`).

**Goal:** put the partner's 5090 runs (`slawguy/MELE-experiments`) and the journal reruns
(`r1b`…`r9`, `r6clean`) into one comparable record: paired intervals where the same 681
dialogues were scored by both, a corrected sample-size section, and a dataset release that
includes the runs added since it was staged.

**Rules carried over from `docs/JOURNAL_SUBMISSION_PLAN.md`:** old (5090, May) and new (R9700 /
A6000, November) numbers do not share a table; paired comparisons across the two are reported
as cross-campaign checks, not as results. No paid API calls. No Hugging Face upload without the
owner saying so at the time.

---

## 0. What is already done (cachy, 2026-12-14)

- README, `JOURNAL_SUBMISSION_PLAN.md` §4 and `docs/handoffs/HANDOFF_JOURNAL_RERUNS.md` updated
  for the partner's release (commit on this branch). HF: stage 2b card updated, partner repos added
  to the `kele-v2` collection.
- **Scoring check:** state accuracy and ROUGE-1 recomputed with today's `src/project/metrics.py`
  on 10 of the partner's runs equal each run's `metrics_summary.json` exactly. Old and new runs
  use the same scorer; no rescoring is needed.
- **Sample-size analysis (with replacement, B=2,000)** on those 10 runs. Output on cachy only, at
  `~/.hermes/cache/scratch/mele/convergence/aggregate.json` (rerun in step 2, it takes 15 s).

  | 10 runs, state accuracy | 400 dialogues | 681 dialogues |
  |---|---|---|
  | Standard error of one run | 0.74–1.17 | 0.55–0.90 |
  | Difference two independent runs can detect (95%, 80% power) | 2.9–4.6 | 2.2–3.6 |

  ROUGE-1, two runs at 400: 1.0–1.7. The old "n=400 is canonical" decision does not hold for
  state accuracy.
- **Paired state accuracy within the 5090 runs** (`state_accuracy_bootstrap.py --paired`,
  10,000 resamples, 681 shared dialogues):

  | A minus B | Diff. | 95% interval |
  |---|---|---|
  | `t4-bert-gemma-fewshot10-n681` − `baseline` (GPT-4o + SocratTeachLLM) | +29.44 | 27.48 to 31.33 |
  | `t4-bert-socratteachllm-fewshot10-n681-fixed` − `baseline` | +30.56 | 28.58 to 32.50 |
  | `t4-bert-gemma-fewshot10-n681` − `bert-claude-sonnet-top3-n681` | +5.41 | 3.55 to 7.22 |
  | `t4-bert-gemma-fewshot10-n681` − `bert-consultant-fewshot10-gemma-full` | +7.24 | 5.36 to 9.14 |

  Old headline over all 4,304 ground-truth turns: 51.14% [49.37, 52.93] (new `r1b`: 49.91%).

---

## 1. Set up on the MacBook (10 min)

```bash
cd ~/github/csen-346            # or wherever the checkout is
git fetch --all --prune
git switch docs/mele-partner-data-reconcile   # first time: git switch -c docs/mele-partner-data-reconcile origin/docs/mele-partner-data-reconcile
git log --oneline -3            # top: this plan, the reconcile commit, f9f49c7
uv sync                         # Mac: CPU/MPS torch is fine, nothing here needs a GPU
ls ~/csen346-archive/*.tgz | wc -l
```

Pull the partner's runs used below (pinned revision; ~94 MB, ~6,900 files; expect one ~5 min
rate-limit pause from the Hub):

```bash
mkdir -p ~/csen346-mele && cd ~/csen346-mele
uv run --no-project --with huggingface_hub python - <<'EOF'
from huggingface_hub import snapshot_download
runs = ["baseline", "qwen35b-a3b-local-unified", "gemma4-31b-local-unified",
        "bert-consultant-fewshot10-gemma-full", "bert-consultant-fewshot10-a3b-full",
        "bert-claude-sonnet-top3-n681", "bert-claude-opus-top3-n681",
        "t4-bert-gemma-fewshot10-n681", "t4-bert-socratteachllm-fewshot10-n681-fixed",
        "t4-bert-glm49b-chat-fewshot10-n681-fixed"]
snapshot_download("slawguy/MELE-experiments", repo_type="dataset", revision="e2a51721",
                  local_dir=".", allow_patterns=[f"runs/{r}/**" for r in runs] + ["manifest.csv"],
                  max_workers=32)
EOF
for d in runs/*/; do echo "$(ls $d/dialogues | wc -l) $d"; done   # expect 681 for each of 10
```

Unpack the new runs needed for pairing:

```bash
mkdir -p ~/csen346-new && cd ~/csen346-new
for r in r1b-qwen35clfzh-gemma31b-fewshot10-n681-seed42 \
         r4-qwen35clfzh-socratteachllm-fewshot10-n681-seed42 \
         r5-qwen35clfzh-glm49b-fewshot10-n681-seed42 \
         r9-gpt54-socratteachllm-fewshot10-n681-seed42 \
         r2-bgeclf-gemma31b-fewshot10-n681-seed42 \
         r3-gemma31b-selfconsult-fewshot10-n681-seed42 \
         r8-qwen35clfzh-gemma31b-fewshot10-n681-rep2 \
         r8-qwen35clfzh-gemma31b-fewshot10-n681-rep3; do
  tar -xzf ~/csen346-archive/$r.tgz
done
find . -maxdepth 3 -type d -name dialogues -exec sh -c 'echo "$(ls "$1" | grep -v "^\._" | wc -l) $1"' _ {} \;
```

Check: each prints 681. If a tarball unpacks to a different folder layout, note the path and use
it below. If a tarball is missing, the run is in `~/csen346-archive/` on the Precision laptop
(the `r6clean` runs certainly are); copy it over first.

**Verify dialogue ids line up** (the partner's files are `0004.json` …):

```bash
diff <(ls ~/csen346-mele/runs/baseline/dialogues) \
     <(ls ~/csen346-new/r4-qwen35clfzh-socratteachllm-fewshot10-n681-seed42/dialogues | grep -v '^\._') \
  && echo "same 681 ids"
```

If the names differ, stop: the pairing scripts match dialogues by file name. Find the id field in
both formats and add a renaming step before going on.

---

## 2. Sample size, final numbers (no GPU, 15 min)

Run the analysis on the 10 partner runs plus the 6 new n=681 runs, 10,000 resamples:

```bash
cd ~/github/csen-346
M=~/csen346-mele/runs; N=~/csen346-new
uv run python scripts/convergence_analysis.py \
  $M/baseline $M/qwen35b-a3b-local-unified $M/gemma4-31b-local-unified \
  $M/bert-consultant-fewshot10-gemma-full $M/bert-consultant-fewshot10-a3b-full \
  $M/bert-claude-sonnet-top3-n681 $M/bert-claude-opus-top3-n681 \
  $M/t4-bert-gemma-fewshot10-n681 $M/t4-bert-socratteachllm-fewshot10-n681-fixed \
  $M/t4-bert-glm49b-chat-fewshot10-n681-fixed \
  $N/r1b-* $N/r2-* $N/r3-* $N/r4-* $N/r5-* $N/r9-* \
  --n-grid 100,200,300,400,500 --n-boot 10000 --seed 42 \
  --out-dir results/convergence-with-replacement
```

Check: each run's full-size `state_acc` equals its `metrics_summary.json`. Then commit
`results/convergence-with-replacement/` (summaries only, no dialogues):

```bash
git add results/convergence-with-replacement
git commit -m "results: sample-size analysis with replacement on 16 full runs"
```

**Then rewrite the docs** (open since 2026-11-18, handoff "No GPU needed" item 2):

- `docs/CONVERGENCE_ANALYSIS.md`: replace the "n=400 is
  canonical" decision and the plateau table with the standard-error table (min–max over runs at
  100/200/400/681 for state accuracy and ROUGE-1) and one paragraph on what it means: keep 681
  for every reported cell; 200 is fine for screening differences above ~6 points. Keep the old
  method in a short "Superseded" note with the reason (subsamples without replacement shrink to
  zero spread at 681). Drop the API/GPU "41% saving" table.
- `README.md`: find the sample-size paragraph (`grep -n "n=400\|n = 400\|canonical" README.md`)
  and replace it with two sentences pointing at the new doc.
- `deliverables/overleaf/latex/acl_latex.tex`: `grep -n "400" ` for the locked-n claim; flag it in
  the paper TODOs rather than editing the paper here.

Commit: `docs: sample-size section from the with-replacement analysis`.

---

## 3. Cross-campaign pairs on the same 681 dialogues (no GPU, 30 min)

State accuracy (`state_accuracy_bootstrap.py --paired`) and ROUGE-1
(`judge_bootstrap.py --paired --rouge`). The partner's runs have **no per-turn judge scores**
(only per-dialogue means in `judge_summary.json`), so judge scores cannot be paired across
campaigns; run the judge bootstrap with `--rouge` only for those pairs.

```bash
M=~/csen346-mele/runs; N=~/csen346-new; OUT=results/cross_campaign; mkdir -p $OUT
pair () {  # A B name
  uv run python scripts/state_accuracy_bootstrap.py --paired --n-boot 10000 "$1" "$2" \
    --out $OUT/state_$3.json
  uv run python scripts/judge_bootstrap.py --paired --rouge --n-boot 10000 "$1" "$2" \
    --out $OUT/rouge_$3.json
}
pair $N/r4-qwen35clfzh-socratteachllm-fewshot10-n681-seed42 $M/baseline            r4_minus_gpt4o_baseline
pair $N/r9-gpt54-socratteachllm-fewshot10-n681-seed42       $M/baseline            r9gpt54_minus_gpt4o_baseline
pair $M/t4-bert-gemma-fewshot10-n681                        $N/r1b-qwen35clfzh-gemma31b-fewshot10-n681-seed42  oldheadline_minus_r1b
pair $M/t4-bert-socratteachllm-fewshot10-n681-fixed         $N/r4-qwen35clfzh-socratteachllm-fewshot10-n681-seed42  oldstl_minus_r4
pair $M/t4-bert-glm49b-chat-fewshot10-n681-fixed            $N/r5-qwen35clfzh-glm49b-fewshot10-n681-seed42  oldglm_minus_r5
```

What each answers:

| Pair | Question |
|---|---|
| r4 − GPT-4o baseline | The plan's open item (1): the classifier-consultant gain over the original KELE baseline, same teacher, with an interval |
| r9 (GPT-5.4) − GPT-4o baseline | Does a newer frontier consultant do better than GPT-4o did? (Same teacher.) |
| old headline − r1b | Same design (clean Qwen3.5 classifier → Gemma 31B), different checkpoint/hardware/serving. Old 55.39 vs new 52.14: is the 3.25-point drop outside the interval? |
| old STL − r4, old GLM − r5 | Same check for the two GLM-family teachers; these measure campaign drift, not a method change |

For the drift pairs, also compare against the run-to-run spread of the headline cell: `r1b`, `r8
rep2`, `r8 rep3` are three runs of one configuration; pair them with each other the same way. If
old − new is inside the spread of rep − rep, write "no change beyond run-to-run variation".

Commit `results/cross_campaign/` and add a dated section to
`docs/handoffs/HANDOFF_JOURNAL_RERUNS.md` with one table (pair, diff, interval, turns scored A/B)
and a sentence per row. Commit: `results: cross-campaign paired comparisons on the 681 test dialogues`.

---

## 4. Dataset release stage (no upload)

The stage at `~/.hermes/cache/scratch/hf_stage/runs-dataset` predates the clean 12B runs.

1. Copy the `r6clean` tarballs from the Precision laptop into `~/csen346-archive/` if they are
   not there (`r6clean-qwen35clfzh-gemma12bsft-fewshot10-n681-seed42`,
   `r6clean-synth75-qwen35clfzh-gemma12bsft-fewshot10`).
2. Status labels come from `run_status()` in `scripts/build_hf_run_release.py` (line ~309), not
   from a list. As written it would mark the clean run **contaminated**: `"gemma12bsft" in run`
   matches `r6clean-…-gemma12bsft-…`. Fix it test-first:
   - In `tests/test_build_hf_run_release.py` add a test that
     `run_status("r6clean-qwen35clfzh-gemma12bsft-fewshot10-n681-seed42", {"teacher_model": "Gemma 4 12B SFT"}, "test-split-681")[0] == "reportable"`,
     and that the leaked `r6-…gemma12bsft…n681…` still returns `contaminated-test-split`.
     Run `uv run pytest tests/test_build_hf_run_release.py -q`: the new test fails.
   - In `run_status`, treat runs whose name starts with `r6clean` as not contaminated (and add a
     note "retrained on the dialogue-level split, 2026-11-21"). Rerun the tests: pass.
   - For the leaked run's note, add "superseded by r6clean-…".
3. Rebuild:
   ```bash
   uv run python scripts/build_hf_run_release.py --archive-dir ~/csen346-archive \
     --overlay <folder with the Sonnet scores> --out ~/.hermes/cache/scratch/hf_stage/runs-dataset \
     --repo-id ulises-c/kele-journal-runs --license cc-by-4.0 --overwrite
   uv run pytest tests/test_build_hf_run_release.py -q
   ```
4. In the card, add a "Related" line linking `slawguy/MELE-experiments` for the May runs (edit the
   script's card template, not the generated card). Copy the regenerated card and `runs.csv`
   into `docs/hf_release/`.
5. Stop. Upload only when the owner says so.

Commit: `feat(release): add the clean 12B runs and link the partner's run dataset`.

---

## 5. Finish

```bash
uv run pytest -q                    # full suite; the hook runs it too
git push --force-with-lease origin docs/mele-partner-data-reconcile   # pushes to both remotes
gh pr create --base feat/journal-phase1-side-items --head docs/mele-partner-data-reconcile \
  --title "Reconcile the partner's 5090 runs; sample size and cross-campaign pairs"
```

`origin` has two push URLs (`ulises-c/csen-346` and `SCU-CSEN346/KELE`); one push updates both.

## Still open after this plan

- Message to Max about his cards (draft on cachy: `~/.hermes/cache/scratch/hfcards/note_to_max.md`):
  the 31B SFT card cites an eval with 0 dialogues; the credit line says all classifier training
  was his.
- The R9700 31B stage 2b QLoRA was trained on the leaky per-turn cut (77,202 records). Any
  further 31B training should start from the dialogue-level loader.
- Why the clean 12B fine-tune scores below the leaked one on the synthetic set (handoff, "Open
  points").
- `~/github/csen-346-main` on cachy is 31 commits behind with uncommitted `judge_summary.json`
  files for r1b/r4/r5; check whether they duplicate what is on the branch before discarding.
