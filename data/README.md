# Dataset Setup Instructions — TruthLens AI

TruthLens AI uses two real-world public datasets. Neither dataset is fabricated or bundled in the repository due to file size and licensing terms. You can place the downloaded files manually into the expected paths below.

---

## 1. ISOT Fake News Dataset

- **Authors / Source:** Information Security and Object Technology (ISOT) Research Lab, University of Victoria (Ahmed, Traore, & Saad, 2017/2018).
- **Official Page:** <https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/>
- **Kaggle Mirror:** <https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset>
- **License / Usage:** Academic & educational research use (verify terms on the UVic ISOT / Kaggle page).
- **Approximate Size:** ~110 MB uncompressed (~40 MB zip).

### Expected Manual Placement
Place `True.csv` and `Fake.csv` in **either** of these locations (our loader checks both):
```text
data/raw/isot/True.csv
data/raw/isot/Fake.csv
```
or directly:
```text
data/True.csv
data/Fake.csv
```

### Expected Columns
- `True.csv`: `title`, `text`, `subject`, `date` (assigned label `1` = `REAL`)
- `Fake.csv`: `title`, `text`, `subject`, `date` (assigned label `0` = `FAKE`)

### Important Dataset Research Notes (ISOT)
- **Source Leakage Risk:** Most real articles in `True.csv` begin with datelines such as `WASHINGTON (Reuters) -` or `LONDON (Reuters) -`, whereas fake articles in `Fake.csv` do not share this wire-service header. If left uncleaned, a classifier can achieve near-99% accuracy simply by detecting `"reuters"` or `"washington (reuters)"` rather than writing-style patterns!
- **Duplicate Articles:** ISOT contains exact and near-duplicate articles across rows. TruthLens AI detects and deduplicates them before splitting so identical articles do not leak across train and test sets.

---

## 2. LIAR Dataset

- **Author / Source:** William Yang Wang (2017), *"Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection*, ACL 2017.
- **Official URL:** <https://www.cs.ucsb.edu/~william/data/liar_dataset.zip>
- **Paper:** <https://aclanthology.org/P17-2067/>
- **Approximate Size:** ~3 MB uncompressed.

### Expected Manual Placement
Extract `train.tsv`, `valid.tsv`, and `test.tsv` into:
```text
data/raw/liar/train.tsv
data/raw/liar/valid.tsv
data/raw/liar/test.tsv
```
(or directly into `data/train.tsv`, `data/valid.tsv`, `data/test.tsv`).

### LIAR Format & Binary Label Mapping
LIAR TSV files have **no header row** and 14 tab-separated columns:
1. `id` (JSON ID)
2. `label` (6 classes: `true`, `mostly-true`, `half-true`, `barely-true`, `false`, `pants-fire`)
3. `statement` (short PolitiFact claim)
4. `subject`
5. `speaker`
6. `speaker_job`
7. `state_info`
8. `party_affiliation`
9-13. credit history counts (`barely_true`, `false`, `half_true`, `mostly_true`, `pants_on_fire`)
14. `context` (venue/location of statement)

### Binary Mapping Used for Cross-Dataset Evaluation
Because ISOT is binary (`REAL` vs `FAKE`) while LIAR has 6 truth-rating classes:
- **Strict / Standard Binary Mapping (used in primary cross-dataset test):**
  - `REAL` (`1`): `true`, `mostly-true`
  - `FAKE` (`0`): `false`, `pants-fire`, `barely-true`
  - `half-true`: ambiguous middle class — we evaluate **both** (a) excluding `half-true` and (b) mapping `half-true` to `FAKE` (`0`) so results are transparent and not cherry-picked.

### Why Cross-Dataset Performance Declines (ISOT → LIAR)
1. **Format & Length Mismatch:** ISOT contains full-length news articles (hundreds of words), whereas LIAR consists of short 1–2 sentence political claims (~18 words on average).
2. **Domain & Style Shift:** ISOT `True.csv` is largely Reuters wire reporting and `Fake.csv` is hyper-partisan web blogs/clickbait; LIAR statements are spoken/written claims by politicians graded by PolitiFact.
3. **Label Semantics:** ISOT labels reflect article source collections (newsroom vs unreliable sites), while LIAR labels reflect PolitiFact fact-checker ratings on isolated claims.
