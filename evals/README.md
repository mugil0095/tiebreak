# Is tiebreak's verdict right on real data?

The simulations in [docs/how-it-works.md](../docs/how-it-works.md) test the statistics on made-up scores. This
eval tests the verdict on real text: each trial draws 300 labelled rows from a large public pool, lets a rule
pick a model from those rows alone, then grades the pick against scores on a much larger held-out set.

**Short answer:** when the models are fixed (like hosted LLMs), a tie that tiebreak declares can be trusted and
bad picks are rare. When tiebreak trained the models itself on the 300 rows, it confirmed no tie at all, so it
picked the top scorer and only added a warning.

- **Bad pick:** the chosen model's true score is more than the margin below the best candidate's.
- **Cheapest good pick:** the choice is the cheapest candidate that really is within the margin.

```bash
python evals/verdict_eval.py fetch                    # AG News, SMS spam, SST-2 from their public mirrors
python evals/verdict_eval.py fixed --workers 6        # about 25 minutes on an 8-thread laptop
python evals/verdict_eval.py trained --trials 60      # about 2 hours
```

No API calls and no hosted models. Finished trials are saved in `evals/runs/`, so a stopped run carries on
where it left off. Changing the code starts a fresh set.

## Rules compared

1. **tiebreak**, as shipped (10,000 bootstrap resamples, Holm, discordance guard).
2. **Top score:** the leaderboard habit.
3. **Within margin on the sample:** the cheapest model whose sample score is within the margin of the top one.
4. **Not significantly different:** the cheapest model with McNemar p > 0.05 against the top one.

## Fixed models (the case for hosted models)

Seven TF-IDF classifiers (logistic regression at several training sizes and settings, a linear SVM, naive Bayes)
are trained once on a separate split, so the 300 rows only evaluate them. Each trial picks 3 of them and gives
them a random price order, so price says nothing about quality. 500 trials per dataset and margin.

All three datasets together, 1,500 trials per margin:

| Rule | Bad pick, margin 0.02 | Cheapest good pick, 0.02 | Bad pick, margin 0.05 | Cheapest good pick, 0.05 |
|---|---|---|---|---|
| tiebreak | 1.5% | 65.7% | 0.2% | 82.6% |
| Top score | 1.5% | 62.3% | 0.1% | 51.8% |
| Within margin on the sample | 4.7% | 88.7% | 1.6% | 95.9% |
| Not significantly different | 12.6% | 86.1% | 2.3% | 92.9% |

- **A tie that tiebreak declares holds up.** 1 of 1,202 declared ties was wrong. Of 3,023 candidates that were
  truly more than the margin behind, 1 was called tied.
- **It makes 3 to 11 times fewer bad picks than the two thrifty rules** (3 and 4), and about as few as always
  buying the top scorer.
- **The price is missed savings.** tiebreak finds the cheapest good model less often than the thrifty rules,
  because it will not call a tie it cannot confirm: 30.7% of trials are "inconclusive" at a 0.02 margin and
  16.3% at 0.05. If a 1.6% chance of a bad pick is acceptable to you, rule 3 at 0.05 saves more often.

Per dataset numbers: [results_fixed.json](results_fixed.json).

## Models trained on the 300 rows (tiebreak's scikit-learn path)

Logistic regression, random forest and gradient boosting on TF-IDF features, listed cheapest first, are
cross-validated on the 300 rows. The truth is each model fitted on all 300 rows and scored on the rest of the
pool. 60 trials per dataset, margin 0.05.

| Rule | Bad pick | Cheapest good pick | Mean true loss |
|---|---|---|---|
| tiebreak | 2.2% (4 of 180) | 73.9% | 0.007 |
| Top score | 2.2% (4 of 180) | 73.9% | 0.007 |
| Within margin on the sample | 3.9% (7 of 180) | 84.4% | 0.006 |
| Not significantly different | 12.8% (23 of 180) | 86.7% | 0.032 |

- **tiebreak confirmed no tie in 180 trials,** although in 116 cases a model other than the top scorer was truly
  within the margin of the best. So it made the same pick as the top score every time, and rule 3 found the
  cheaper good model more often. 4 against 7 bad picks is too few to say which of the two is safer.
- **Why:** these model families disagree a lot. In 16 re-run spam and SST-2 trials, the 14 pairs that were truly
  within the margin disagreed on 11.5% of rows (median), against 3% for within-margin pairs of the fixed
  models. The paired bootstrap on macro-F1 confirmed none of the 14 at 300 rows. The discordance guard was not
  what stopped them: on its own it would have passed 8.
- **The warning carried information.** 29 trials were marked inconclusive, and in 22 of them tiebreak had indeed
  paid for a pricier model than needed (it did so in 43 trials in all).
- **AG News says nothing here:** logistic regression was both cheapest and clearly best, so every rule picked it.

Per dataset numbers: [results_trained.json](results_trained.json).

## The "N more labelled examples" hint

When tiebreak cannot separate a cheaper model from the best, it says about how many more labelled examples would
settle it. `hint_check.py` replays the fixed-model trials above, adds that many rows drawn at random from the same
pool, lets tiebreak decide again, and grades the answer against the whole pool. Models trained on the sample were
not tested.

```bash
python evals/hint_check.py --workers 6                # about 1 hour on an 8-thread laptop
```

705 inconclusive trials held 786 unsettled candidates. For 82 of them the report said "more than 100x the current
data", which was not tested. For the other 704, both margins together:

| The candidate's true gap to the best | Cases | Settled correctly | Still unsettled | Settled wrongly |
|---|---|---|---|---|
| Up to half the margin | 481 | 87% | 13% | 0% |
| Over half the margin, still within it | 154 | 51% | 44% | 6% |
| Over the margin | 69 | 81% | 19% | 0% |

- **With the named number of rows, 4 in 5 cases settle** (563 of 704), and a settled case is right 98.4% of the
  time. No candidate that was truly more than the margin behind was confirmed as tied.
- **For close calls it is a coin flip.** Doubling the number helps little there: 58% correct instead of 51%.
- **The number is often large.** The median was 1,131 extra rows at margin 0.02 and 503 at 0.05, on top of 300.

Numbers per margin: [results_hint.json](results_hint.json).

## Limits

- The candidates are TF-IDF classifiers, not LLMs. The decision code only sees labels and predictions, so it is
  the same code, but two LLMs may agree and disagree differently.
- The "truth" is itself measured on a finite set (about 4,000 to 8,400 rows), so cases very close to the margin
  are noisy.
- Samples come from the same pool as the truth, so nothing here tests drift.
- Early elimination of hosted models is not modelled.
- Three English short-text datasets, macro-F1 only. The trained run has one margin and, in effect, two datasets.
