# %% [markdown]
# # Task 2 - PRODIGY_DS_02
# ## Data Cleaning and Exploratory Data Analysis (EDA) — Titanic Dataset
#
# Dataset: train.csv (Titanic dataset from Kaggle / Prodigy InfoTech Task 2)
# https://github.com/Prodigy-InfoTech/data-science-datasets/tree/main/Task%202
#
# Make sure train.csv is in the same folder as this script before running.

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
pd.set_option("display.max_columns", None)

# %% [markdown]
# ## 1. Load the Dataset

# %%
df = pd.read_csv("train.csv")
print("Shape:", df.shape)
df.head()

# %% [markdown]
# ## 2. Initial Inspection
# Before touching anything, understand what you're working with:
# column types, missing values, and basic statistics.

# %%
df.info()

# %%
df.describe(include="all")

# %%
print("Missing values per column:")
print(df.isnull().sum().sort_values(ascending=False))

# %%
print("Duplicate rows:", df.duplicated().sum())

# %% [markdown]
# ## 3. Data Cleaning
#
# Strategy:
# - `Age`: ~20% missing → fill with median (robust to outliers, unlike mean)
# - `Embarked`: only 2 missing → fill with the mode (most common port)
# - `Cabin`: ~77% missing → too sparse to impute meaningfully, so we
#   convert it into a simpler "HasCabin" flag instead of dropping the
#   information entirely
# - Drop exact duplicate rows if any exist
# - Drop irrelevant identifier columns that don't help with analysis
#   (PassengerId, Ticket) — keep Name in case we want to engineer a
#   "Title" feature later

# %%
df_clean = df.copy()

# Age: fill missing with median
median_age = df_clean["Age"].median()
df_clean["Age"] = df_clean["Age"].fillna(median_age)
print(f"Filled missing Age with median: {median_age}")

# Embarked: fill missing with mode
mode_embarked = df_clean["Embarked"].mode()[0]
df_clean["Embarked"] = df_clean["Embarked"].fillna(mode_embarked)
print(f"Filled missing Embarked with mode: {mode_embarked}")

# Cabin: convert to a binary flag instead of dropping
df_clean["HasCabin"] = df_clean["Cabin"].notnull().astype(int)
df_clean.drop(columns=["Cabin"], inplace=True)

# Drop duplicates
before = len(df_clean)
df_clean.drop_duplicates(inplace=True)
print(f"Dropped {before - len(df_clean)} duplicate rows")

# Feature engineering: family size from SibSp + Parch
df_clean["FamilySize"] = df_clean["SibSp"] + df_clean["Parch"] + 1
df_clean["IsAlone"] = (df_clean["FamilySize"] == 1).astype(int)

# Confirm no missing values remain in key columns
print("\nRemaining missing values:")
print(df_clean.isnull().sum().sort_values(ascending=False).head(10))

# %% [markdown]
# ## 4. Univariate Analysis
# Examining one variable at a time to understand its individual distribution.

# %%
plt.figure(figsize=(8, 5))
sns.histplot(df_clean["Age"], bins=30, kde=True, color="#4C72B0")
plt.title("Age Distribution", fontsize=14, fontweight="bold")
plt.xlabel("Age")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("01_age_distribution.png", dpi=200)
plt.show()

# %%
plt.figure(figsize=(6, 5))
sns.countplot(x="Survived", data=df_clean, hue="Survived", palette="pastel", legend=False)
plt.title("Survival Count (0 = Did Not Survive, 1 = Survived)", fontsize=13, fontweight="bold")
plt.xlabel("Survived")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("02_survival_count.png", dpi=200)
plt.show()

survival_rate = df_clean["Survived"].mean() * 100
print(f"Overall survival rate: {survival_rate:.1f}%")

# %%
plt.figure(figsize=(6, 5))
sns.countplot(x="Pclass", data=df_clean, hue="Pclass", palette="Set2", legend=False)
plt.title("Passenger Class Distribution", fontsize=13, fontweight="bold")
plt.xlabel("Passenger Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("03_pclass_distribution.png", dpi=200)
plt.show()

# %%
plt.figure(figsize=(6, 5))
sns.histplot(df_clean["Fare"], bins=40, kde=True, color="#55A868")
plt.title("Fare Distribution", fontsize=13, fontweight="bold")
plt.xlabel("Fare")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("04_fare_distribution.png", dpi=200)
plt.show()

# %% [markdown]
# ## 5. Bivariate Analysis
# Exploring relationships between pairs of variables — especially against
# `Survived`, since that's the key outcome of interest.

# %%
plt.figure(figsize=(6, 5))
sns.barplot(x="Pclass", y="Survived", data=df_clean, hue="Pclass", palette="pastel", legend=False)
plt.title("Survival Rate by Passenger Class", fontsize=13, fontweight="bold")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("05_survival_by_class.png", dpi=200)
plt.show()

# %%
plt.figure(figsize=(6, 5))
sns.barplot(x="Sex", y="Survived", data=df_clean, hue="Sex", palette="Set1", legend=False)
plt.title("Survival Rate by Gender", fontsize=13, fontweight="bold")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("06_survival_by_gender.png", dpi=200)
plt.show()

# %%
plt.figure(figsize=(8, 5))
sns.scatterplot(x="Age", y="Fare", hue="Survived", data=df_clean, palette="Set1", alpha=0.7)
plt.title("Age vs Fare, colored by Survival", fontsize=13, fontweight="bold")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.tight_layout()
plt.savefig("07_age_vs_fare.png", dpi=200)
plt.show()

# %%
plt.figure(figsize=(7, 5))
sns.boxplot(x="Pclass", y="Fare", data=df_clean, hue="Pclass", palette="Set3", legend=False)
plt.title("Fare Distribution by Passenger Class", fontsize=13, fontweight="bold")
plt.xlabel("Passenger Class")
plt.ylabel("Fare")
plt.tight_layout()
plt.savefig("08_fare_by_class.png", dpi=200)
plt.show()

# %%
plt.figure(figsize=(6, 5))
sns.barplot(x="Embarked", y="Survived", data=df_clean, hue="Embarked", palette="muted", legend=False)
plt.title("Survival Rate by Port of Embarkation", fontsize=13, fontweight="bold")
plt.xlabel("Port (C = Cherbourg, Q = Queenstown, S = Southampton)")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("09_survival_by_embarked.png", dpi=200)
plt.show()

# %%
plt.figure(figsize=(6, 5))
sns.barplot(x="FamilySize", y="Survived", data=df_clean, hue="FamilySize", palette="coolwarm", legend=False)
plt.title("Survival Rate by Family Size", fontsize=13, fontweight="bold")
plt.xlabel("Family Size (including self)")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("10_survival_by_familysize.png", dpi=200)
plt.show()

# %% [markdown]
# ## 6. Multivariate Analysis
# Looking at combinations of multiple variables together.

# %%
plt.figure(figsize=(7, 5))
sns.barplot(x="Pclass", y="Survived", hue="Sex", data=df_clean, palette="Set1")
plt.title("Survival Rate by Class and Gender", fontsize=13, fontweight="bold")
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.legend(title="Sex")
plt.tight_layout()
plt.savefig("11_survival_by_class_and_gender.png", dpi=200)
plt.show()

# %%
numeric_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "HasCabin"]
plt.figure(figsize=(9, 7))
corr = df_clean[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("12_correlation_heatmap.png", dpi=200)
plt.show()

# %%
g = sns.FacetGrid(df_clean, col="Pclass", hue="Survived", height=4, palette="Set1")
g.map(sns.histplot, "Age", bins=20, kde=False, alpha=0.6)
g.add_legend(title="Survived")
g.fig.suptitle("Age Distribution by Class and Survival", y=1.05, fontsize=14, fontweight="bold")
g.savefig("13_age_by_class_and_survival.png", dpi=200)
plt.show()

# %% [markdown]
# ## 7. Key Insights Summary
#
# Print out the core statistics behind the patterns visible in the charts
# above, so the findings are backed by numbers, not just visual impression.

# %%
print("=" * 60)
print("KEY INSIGHTS")
print("=" * 60)

print(f"\n1. Overall survival rate: {df_clean['Survived'].mean()*100:.1f}%")

print("\n2. Survival rate by class:")
print(df_clean.groupby("Pclass")["Survived"].mean().mul(100).round(1))

print("\n3. Survival rate by gender:")
print(df_clean.groupby("Sex")["Survived"].mean().mul(100).round(1))

print("\n4. Survival rate by class AND gender:")
print(df_clean.groupby(["Pclass", "Sex"])["Survived"].mean().mul(100).round(1))

print("\n5. Average fare by class:")
print(df_clean.groupby("Pclass")["Fare"].mean().round(2))

print("\n6. Survival rate by family size category:")
df_clean["FamilyCategory"] = pd.cut(
    df_clean["FamilySize"], bins=[0, 1, 4, 11], labels=["Alone", "Small Family", "Large Family"]
)
print(df_clean.groupby("FamilyCategory", observed=True)["Survived"].mean().mul(100).round(1))

print("\n7. Survival rate by whether passenger had a recorded cabin:")
print(df_clean.groupby("HasCabin")["Survived"].mean().mul(100).round(1))

# %% [markdown]
# ## Summary of Findings
#
# - **Class matters**: 1st class passengers survived at a much higher rate
#   than 2nd or 3rd class — likely reflecting proximity to lifeboats and
#   priority during evacuation.
# - **Gender matters most**: women survived at a dramatically higher rate
#   than men across all classes, consistent with the "women and children
#   first" evacuation protocol.
# - **Class + gender compound**: 1st class women had the highest survival
#   rate of any group; 3rd class men had the lowest.
# - **Family size**: passengers traveling completely alone had a lower
#   survival rate than those in small families, but very large families
#   also saw lower survival — likely harder to stay together during
#   evacuation.
# - **Fare correlates with class and survival**: higher fares (tied to
#   higher class) are associated with better survival odds.
# - **Having a recorded cabin** (a proxy for higher class / cabin-deck
#   location) is associated with higher survival.
