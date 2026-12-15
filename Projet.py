# IMPLEMENTATION DES LIBRAIRIES

import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (make_scorer, fbeta_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, precision_recall_curve)

RANDOM_STATE = 42

## PREPARATION DES DONNEES.

data_dir = Path(__file__).parent / "Data"

# 1. Chargement des fichiers
general  = pd.read_csv(data_dir / "general_data.csv")
emp_surv = pd.read_csv(data_dir / "employee_survey_data.csv")
mgr_surv = pd.read_csv(data_dir / "manager_survey_data.csv")

# 2. in_time / out_time : format large, 1re colonne = ID sans nom
in_time  = pd.read_csv(data_dir / "in_time.csv").rename(columns={"Unnamed: 0": "EmployeeID"})
out_time = pd.read_csv(data_dir / "out_time.csv").rename(columns={"Unnamed: 0": "EmployeeID"})

# Conversion en datetime (les jours fériés/absences sont NaN)
date_cols = in_time.columns.drop("EmployeeID")
in_time[date_cols]  = in_time[date_cols].apply(pd.to_datetime, errors="coerce")
out_time[date_cols] = out_time[date_cols].apply(pd.to_datetime, errors="coerce")

# Durée de travail par jour, puis résumé par employé
duree = (out_time[date_cols] - in_time[date_cols]).apply(lambda s: s.dt.total_seconds() / 3600)

horaires = pd.DataFrame({
    "EmployeeID": in_time["EmployeeID"],
    "heures_moy_jour": duree.mean(axis=1),
    "jours_travailles": duree.notna().sum(axis=1),
    "heure_arrivee_moy": in_time[date_cols].apply(lambda s: s.dt.hour + s.dt.minute / 60).mean(axis=1),
    "heure_depart_moy": out_time[date_cols].apply(lambda s: s.dt.hour + s.dt.minute / 60).mean(axis=1),
})

df = (
    general
    .merge(emp_surv, on="EmployeeID", how="left")
    .merge(mgr_surv, on="EmployeeID", how="left")
    .merge(horaires, on="EmployeeID", how="left")
)

print(df.shape)
print(df.head())
print(df["EmployeeID"].is_unique)   # doit être True
print("Valeurs manquantes par colonne :")
print(df.isna().sum()[lambda s: s > 0])

## EDA

df = df.drop(columns=["EmployeeCount", "Over18", "StandardHours", "EmployeeID"])

df.to_csv(data_dir / "donnees_fusionnees.csv", index=False)

df["Attrition"] = (df["Attrition"] == "Yes").astype(int)
print(df["Attrition"].value_counts())   # après : 0 / 1
print(df["Attrition"].value_counts(normalize=True))

cols = ["NumCompaniesWorked", "TotalWorkingYears", "EnvironmentSatisfaction", "JobSatisfaction", "WorkLifeBalance"]

df[cols].hist(bins=50, figsize=(15, 10))
plt.tight_layout()
plt.show()

## A RAJOUTER LA MATRICE DE CORRELATION EN ANNEXE

## PREPARATION DES DONNEES.

### Suppression des colonnes redondantes
cols_redondantes = ["heure_depart_moy","PerformanceRating","YearsAtCompany"]
df = df.drop(columns=cols_redondantes)
print(f"Colonnes supprimées : {cols_redondantes}")
print(f"Nouvelle taille : {df.shape}")


X = df.drop(columns=["Attrition"])
y = df["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
print("X_train :", X_train.shape, "| X_test :", X_test.shape)
print("Proportion de Attrition (train / test) :", round(y_train.mean(), 3), "/", round(y_test.mean(), 3))

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

X_train_p = preprocessor.fit_transform(X_train)
X_test_p = preprocessor.transform(X_test)
feature_names = preprocessor.get_feature_names_out()

# Vérification (jeu d'apprentissage)
X_train_df = pd.DataFrame(X_train_p, columns=feature_names)
print("Valeurs manquantes restantes :", int(np.isnan(X_train_p).sum()))

### MODELISATION

log_reg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
log_reg = evaluer(log_reg, "Régression logistique", X_train, y_train)