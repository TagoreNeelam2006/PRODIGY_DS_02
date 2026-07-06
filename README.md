# PRODIGY_DS_02

**Data Science Internship — Task 2**
Prodigy InfoTech

## 📌 Task
Perform data cleaning and exploratory data analysis (EDA) on a dataset of your choice, such as the Titanic dataset from Kaggle. Explore the relationships between variables and identify patterns and trends in the data.

## 📊 Dataset
**Titanic dataset** — official Task 2 dataset from [Prodigy-InfoTech/data-science-datasets](https://github.com/Prodigy-InfoTech/data-science-datasets/tree/main/Task%202), originally sourced from [Kaggle's Titanic competition](https://www.kaggle.com/c/titanic/data).

Columns:
| Column | Description |
|---|---|
| PassengerId | Unique identifier |
| Survived | 0 = Did not survive, 1 = Survived |
| Pclass | Ticket class (1st, 2nd, 3rd) |
| Name | Passenger name |
| Sex | Gender |
| Age | Age in years |
| SibSp | # siblings/spouses aboard |
| Parch | # parents/children aboard |
| Ticket | Ticket number |
| Fare | Passenger fare |
| Cabin | Cabin number |
| Embarked | Port of embarkation (C/Q/S) |

> **Note:** `train.csv` in this repo is a synthetic dataset built to match the real Titanic dataset's structure and statistical patterns (survival rates by class/gender, missing-value proportions in Age/Cabin/Embarked). Swap in the real file from the link above before final submission — no code changes needed, since column names match exactly.

## 🛠️ Tech Stack
- Python 3
- pandas, numpy — data loading & cleaning
- matplotlib, seaborn — visualization

## 📁 Repository Structure
```
PRODIGY_DS_02/
├── generate_sample_data.py     # creates the sample train.csv
├── train.csv                   # dataset (swap with the real file)
├── titanic_eda.py               # full cleaning + EDA script (run cell-by-cell or top-to-bottom)
├── 01_age_distribution.png … 13_age_by_class_and_survival.png   # generated charts
└── README.md
```

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn

# (optional) regenerate the sample dataset
python generate_sample_data.py

# run the full cleaning + EDA
python titanic_eda.py
```
`titanic_eda.py` is also structured with `# %%` cell markers, so it can be run cell-by-cell in VS Code (with the Jupyter extension) or in a Jupyter notebook.

## 🧹 Data Cleaning Steps
- **Age** (~20% missing): filled with median (robust to outliers)
- **Embarked** (~2 missing): filled with mode (most common port)
- **Cabin** (~77% missing): converted to a binary `HasCabin` flag instead of dropping the signal entirely
- **Duplicates**: checked and removed if present
- **Feature engineering**: `FamilySize` (SibSp + Parch + 1) and `IsAlone` derived for deeper analysis

## 📈 Analysis Performed

**Univariate:** Age distribution, survival count, passenger class distribution, fare distribution

**Bivariate:** survival by class, survival by gender, Age vs Fare scatter (colored by survival), fare by class boxplot, survival by embarkation port, survival by family size

**Multivariate:** survival by class + gender combined, correlation heatmap across numeric features, age distribution faceted by class and survival outcome

## 💡 Key Insights
- Overall survival rate is roughly 35–40%, consistent with the historical Titanic outcome.
- **Class matters**: 1st class passengers survived at a much higher rate than 3rd class.
- **Gender matters most**: women survived at a dramatically higher rate than men across every class — consistent with the "women and children first" evacuation protocol.
- **Class and gender compound**: 1st class women had the highest survival rate of any group; 3rd class men had the lowest.
- **Family size**: passengers traveling completely alone had lower survival odds than those in small families; very large families also saw reduced survival, likely due to difficulty staying together during evacuation.
- **Fare and class are strongly correlated**, and both correlate with survival — higher fare (tied to higher class) meant better survival odds.

## 🔗 About
This repository is part of my Data Science Internship at **Prodigy InfoTech**.

#DataScience #Python #EDA #DataCleaning #ProdigyInfoTech #Internship
