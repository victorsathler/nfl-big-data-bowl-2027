# Fast Until Touched

Entry for the [NFL Big Data Bowl 2027](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027), Open Track.

**Finding.** The faster a receiver runs in the Combine 40, the fewer yards he gains after first contact in NFL games (Spearman ρ = -0.54, 39 wide receivers, 2023-25). Before contact, speed makes no measurable difference.

![Top speed against yards after contact](figures/fig1_speed_vs_after_contact.png)

| Check | Result |
|---|---|
| Cost of +1 mph, adjusted for weight | -0.61 yards per contacted catch (95% CI -0.90 to -0.30) |
| Correction for all 42 trait-by-outcome pairs searched | p = 0.009 |
| Forecast of a draft class the model never saw | ρ = 0.49, 0.66 and 0.54 |
| Alternative analyses that agree on direction | 287 of 288 |
| Split-half reliability of yards after contact | 0.51 (95% CI 0.19 to 0.70) |

The finding is exploratory, and it is a forecast, not proof of cause. The [writeup](writeup/writeup.md) covers the method, the uses for teams and the limits.

## Run it

The competition data cannot be redistributed, so it is not in this repository.

**On Kaggle:** open `notebooks/fast_until_touched.ipynb` with the competition data attached. It takes about two minutes.

**On your computer, with synthetic data:**

```bash
pip install -r requirements.txt
bash tests/run.sh
```

This creates random data with the competition's columns and a planted effect, runs the whole pipeline on it and checks that the effect is recovered. The figures it draws are not results.

**On your computer, with the real data:** download the files from Kaggle, then run

```bash
cat src/data.py src/stats.py src/stability.py src/figs.py > run.py
BDB=/path/to/data BDB_OUT=out MPLBACKEND=Agg python run.py
```

## Layout

| Path | Content |
|---|---|
| `src/data.py` | Builds one row per catch, with first contact and the expected-yards models |
| `src/stats.py` | Tests the claim: bootstrap, permutation, 288 specifications, unseen classes |
| `src/stability.py` | Checks that the outcome repeats, tests the screen advice, replays the 2025 draft |
| `src/figs.py` | Draws the six figures and the scouting table |
| `explore/` | Earlier screens, kept to show what was tried and dropped |
| `tests/` | Synthetic data generator and end-to-end check |
| `notebooks/` | The Kaggle notebook, built from `src/` by `build.py` |
| `writeup/` | The competition writeup |

## License

Code: MIT. Data: NFL, via Kaggle, for non-commercial use.
