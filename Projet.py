import pandas as pd
from pathlib import Path


data_dir = Path(__file__).parent / "Data"

general  = pd.read_csv(data_dir / "general_data.csv")
emp_surv = pd.read_csv(data_dir / "employee_survey_data.csv")
mgr_surv = pd.read_csv(data_dir / "manager_survey_data.csv")
in_time  = pd.read_csv(data_dir / "in_time.csv").rename(columns={"Unnamed: 0": "EmployeeID"})
out_time = pd.read_csv(data_dir / "out_time.csv").rename(columns={"Unnamed: 0": "EmployeeID"})

# 1. Chargement des fichiers "classiques" (1 ligne par employé)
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

# 3. Fusion sur EmployeeID
df = (
    general
    .merge(emp_surv, on="EmployeeID", how="left")
    .merge(mgr_surv, on="EmployeeID", how="left")
    .merge(horaires, on="EmployeeID", how="left")
)

# 4. Vérifications rapides
print(df.shape)
print(df["EmployeeID"].is_unique)   # doit être True
print(df.isna().sum()[lambda s: s > 0])

# 5. Export
df.to_csv(data_dir / "donnees_fusionnees.csv", index=False)
