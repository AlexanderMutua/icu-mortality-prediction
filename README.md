# ICU mortality prediction

Can the first day of intensive care data show which patients are at highest risk of dying there? This project began as my MSc dissertation at Swansea University (2022) and revisits it with a stricter test.

**Main finding:** the original models scored 92% to 99% accuracy for the medical and surgical ICUs, but several of their inputs were recorded after the outcome. With first-day information only, the models still find real signal (AUROC up to 0.89), but they are not accurate enough to guide care.

![AUROC for each model with all columns and with first-day columns only](figures/auroc.png)

## What changed

The dataset includes columns that are only known once a patient's outcome is known. In the dissertation, these were among the inputs:

| Column | Patients who died in ICU | Patients who survived ICU |
|---|---|---|
| Died in hospital | 100% | 4.6% |
| Died within 28 days | 100% | 7.0% |
| Recorded as a death during follow-up | 100% | 20.4% |

A model given these columns is largely being told the answer. This version removes them, along with length of stay and other values collected across the whole stay.

Accuracy was also a misleading measure. About 9 in 10 patients survive, so predicting "survives" for everyone scores 90.8% in the medical ICU and 89.6% in the surgical ICU.

## Results

Average over three rounds of five-fold cross-validation. AUROC measures how well a model ranks patients by risk: 0.5 is guessing and 1.0 is perfect.

| Model | Medical ICU: all columns | Medical ICU: first day | Surgical ICU: all columns | Surgical ICU: first day |
|---|---|---|---|---|
| Logistic regression | 0.986 | 0.792 | 0.977 | 0.873 |
| SVM | 0.982 | 0.781 | 0.977 | 0.841 |
| Random forest | 0.990 | **0.795** | 0.986 | **0.888** |
| CNN | 0.979 | 0.735 | 0.975 | 0.800 |

- With first-day data, the CNN is the weakest model. Simple logistic regression does about as well as the random forest.
- At the default threshold, every model misses most deaths. The best recall is 0.30, from the CNN in the surgical ICU.

More measures and every individual fold are in `results/`.

## Data

The [MIMIC-II arterial catheter dataset](https://physionet.org/content/mimic2-iaccd/1.0/) holds 1,776 de-identified adult and older-teenage patients from a Boston hospital. Patient data is not included here; the code downloads it from PhysioNet.

The third unit, the FICU, has 62 patients and one death, which is too few to evaluate. The dissertation reported 100% accuracy for it because its test set contained no deaths. It also called the unit "Fetal", which is a mistake: these patients are aged 17 and over.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[cnn,dev]"
python -m icu_mortality.experiment
pytest
```

The full run takes roughly 15 to 30 minutes on a laptop, mostly for the CNN.

## Limits

- This is a research exercise, **not a medical tool**.
- The data comes from one hospital, and is limited to patients chosen for a study of arterial catheters.
- The disease columns may come from records completed after admission, so some hindsight could remain.
- There were 67 deaths in the medical ICU and 102 in the surgical ICU, so the scores are uncertain.

## Layout

| Folder | Contents |
|---|---|
| `src/icu_mortality/` | Data cleaning, models and evaluation |
| `notebooks/` | Original dissertation notebook, with outputs removed |
| `results/`, `figures/` | Saved scores and chart |
| `tests/` | Tests using made-up patients |

## Credits

MSc in Advanced Computer Science, Swansea University, 2022. Supervisors: Professor Xianghua Xie and Dr Sara Sharifzadeh.

Dataset: J. Raffa, "Clinical data from the MIMIC-II database for a case study on indwelling arterial catheters," version 1.0, PhysioNet, 2016. [doi:10.13026/C2NC7F](https://doi.org/10.13026/C2NC7F)
