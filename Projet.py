import pandas as pd
from pathlib import Path
import urllib.request
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno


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


df.to_csv(data_dir / "donnees_fusionnees.csv", index=False)

print("Traitement des valeurs manquantes...")
num_cols = df.select_dtypes(include="number").columns
cat_cols = df.select_dtypes(exclude="number").columns

df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

if df.isna().sum().sum() > 0:
    print("Il reste des valeurs manquantes !")
else :
    print("Après imputation de la médianne et du mode, toutes les valeurs manquantes ont été traitées.")


cols = ["NumCompaniesWorked", "TotalWorkingYears", "EnvironmentSatisfaction", "JobSatisfaction", "WorkLifeBalance"]

df[cols].hist(bins=50, figsize=(15, 10))
plt.tight_layout()
plt.show()

## A RAJOUTER LA MATRICE DE CORRELATION POUR VOIR LES RELATIONS ENTRE LES VARIABLES NUMERIQUES.abs

