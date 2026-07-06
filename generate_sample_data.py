"""
generate_sample_data.py
------------------------
Generates a synthetic Titanic-structured dataset (train.csv) that mirrors
the real dataset's columns and statistical patterns (survival rate by
class/gender, missing-value patterns in Age/Cabin/Embarked, fare
distribution by class, etc).

IMPORTANT: Replace train.csv with the real dataset from:
https://github.com/Prodigy-InfoTech/data-science-datasets/tree/main/Task%202
(originally from https://www.kaggle.com/c/titanic/data)

titanic_eda.py works identically either way, since column names and
structure match the official Kaggle Titanic dataset.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
n = 891

pclass = np.random.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
sex = np.random.choice(["male", "female"], size=n, p=[0.65, 0.35])

# Survival probability shaped by class and sex, mirroring real
# historical patterns (women and 1st class had much higher survival)
base_prob = np.where(sex == "female", 0.65, 0.15)
class_adj = np.select([pclass == 1, pclass == 2, pclass == 3], [0.25, 0.05, -0.1])
prob = np.clip(base_prob + class_adj, 0.02, 0.98)
survived = np.random.binomial(1, prob)

age = np.random.normal(29, 13, n)
age = np.clip(age, 0.5, 80)
age_missing_mask = np.random.rand(n) < 0.20
age[age_missing_mask] = np.nan

sibsp = np.random.choice([0, 1, 2, 3, 4], size=n, p=[0.68, 0.23, 0.05, 0.02, 0.02])
parch = np.random.choice([0, 1, 2, 3], size=n, p=[0.76, 0.13, 0.08, 0.03])

fare = np.where(
    pclass == 1, np.random.normal(84, 60, n),
    np.where(pclass == 2, np.random.normal(20, 10, n), np.random.normal(13, 8, n))
)
fare = np.clip(fare, 4, 512)

embarked = np.random.choice(["S", "C", "Q"], size=n, p=[0.72, 0.19, 0.09]).astype(object)
embarked_missing = np.random.rand(n) < 0.01
embarked[embarked_missing] = None

cabin = np.array([None] * n, dtype=object)
has_cabin_mask = np.random.rand(n) < 0.23
cabin[has_cabin_mask] = "C85"

names = [f"Passenger, Mr. {i}" if sex[i] == "male" else f"Passenger, Mrs. {i}" for i in range(n)]
ticket = [f"A/5 {21000 + i}" for i in range(n)]

df = pd.DataFrame({
    "PassengerId": range(1, n + 1),
    "Survived": survived,
    "Pclass": pclass,
    "Name": names,
    "Sex": sex,
    "Age": age,
    "SibSp": sibsp,
    "Parch": parch,
    "Ticket": ticket,
    "Fare": fare,
    "Cabin": cabin,
    "Embarked": embarked,
})

df.to_csv("train.csv", index=False)
print("Saved train.csv:", df.shape)
print(df.isnull().sum())
