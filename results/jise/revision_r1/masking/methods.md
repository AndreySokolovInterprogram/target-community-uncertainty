# Query-term masking and residual audit

## Text for the manuscript

We concatenated each community's title and description and applied case-insensitive query-term masking. We matched Unicode word tokens (letters, digits, or underscores) and removed a whole token whenever it began with a query stem. For short query terms, we required an exact token match. We retained the surrounding punctuation and whitespace. For instance, the original rule removed `доставкаеды` from `#доставкаеды` and retained the hash sign. A stem preceded by other letters, as in `суперпицца`, could survive this rule.

We screened the masked corpus for five types of candidate residuals. The rules flagged whole tokens within one Levenshtein edit of a query stem of at least five characters, Latin tokens beginning with a romanized form of a Cyrillic stem, exact stems occurring inside word tokens or hashtags, query matches recovered by mapping mixed-script lookalikes to a single script, and stems split by an underscore, period, hyphen, or middle dot. We counted each community once per rule and once in the union, with a 95% Wilson score interval for the union. These are candidates found by the rules. The share is not an upper bound on true residuals, because the rules can both overcount and miss query-related words. Short substring matches and near-neighbours can occur in unrelated words. We prepared a stratified sample of 100 communities (50 per class), with seed 2026, for manual verification.

For the sensitivity analysis, we removed the flagged token or the span of adjacent fragments forming the stem and held the published outer folds and the original inner group-aware splits fixed. We refit the features and classifiers as in the main analysis, choosing the regularization parameter on the inner validation set separately for each masking condition. We report the mean and sample standard deviation of test accuracy across the five folds, and the mean and sample standard deviation of the paired differences (strict minus original).

At least one candidate residual was detected in 1,669 of 11,612 texts (14.37%, 95% Wilson CI 13.75%–15.02%). After candidate removal, test accuracy changed by -0.017 ± 0.187 percentage points for the sparse baseline and -0.078 ± 0.127 percentage points for the dense baseline (mean and sample standard deviation of paired fold differences). The original-mask dense baseline was 0.9680 ± 0.0030 in this rerun and 0.9684 ± 0.0034 in the main table. The paired differences use the rerun in both conditions.

## Additional food words and emoji

The strict mask leaves food emoji and several food words outside the original stem list. Food emoji occur in 1,057 of 5,656 delivery texts (18.7%) and in 2 of 5,956 other texts. We applied the strict mask and then removed these emoji, words containing `фуд`, `шашлыч`, `picca` or `pitsa`, and the separate word `eda`. At least one of these cues was present in 1,270 delivery texts and 6 other texts.

The sparse baseline was refit on the same outer folds and inner splits, with the regularization parameter selected again. Mean test accuracy was 0.9620, compared with 0.9626 under the original mask. The paired difference was -0.06 ± 0.12 percentage points (mean and sample standard deviation across five folds). The dense baseline was not rerun under this mask. The expression is given in `src/jise/revision_r1_masking_extended.py`; the counts and fold results are in `extended_counts.csv` and `extended_accuracy_by_fold.csv`.

```bash
PYTHONPATH=src python -m jise.revision_r1_masking_extended
```

## Original matching inventory

| Lexicon | Prefixes |
|---|---|
| Delivery | `достав`, `пицц`, `суш`, `бургер`, `ролл`, `обед`, `шашлык`, `пирог`, `кулинар`, `кейтер`, `pizz`, `sushi`, `burger`, `roll`, `deliver`, `cater`, `food` |
| Other | `новост`, `юмор`, `мем`, `фотограф`, `фото`, `спорт`, `книг`, `книж`, `фильм`, `музык`, `путешеств`, `искусств`, `news`, `humor`, `humour`, `meme`, `photo`, `sport`, `book`, `film`, `movie`, `music`, `travel` |

The exact-match lists contained `еда`, `еды`, `еду`, `едой`, `еде`, `дом`, `дома`, and `на` on the delivery side and `art` on the other side. The original implementation uses `\w+` in Unicode mode. Masking replaces matching spans with the empty string, and the dataset loader strips whitespace at the ends of the resulting text.

Both lexicons were used for every text regardless of its class. The class breakdown uses the original search-derived labels. `tfidf_lr` denotes the sparse word and character features with logistic regression. `dense_lr` denotes the frozen multilingual encoder and logistic regression used in the main analysis. The audit evaluates the classifier response to candidate removal. Human validation of these candidates is pending.
