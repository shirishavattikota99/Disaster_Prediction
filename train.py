import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    confusion_matrix, classification_report,
)

# ── 1. Load Data ───────────────────────────────────────────────────────────
print("=" * 50)
print("        DISASTER PREDICTION — TRAIN.PY")
print("=" * 50)

df = pd.read_csv("synthetic_disaster_events_2025.csv")
print(f"\n✅ Data loaded  →  {df.shape[0]} rows, {df.shape[1]} columns")

# ── 2. Drop unused / leakage columns ──────────────────────────────────────
DROP_COLS = [
    "event_id",           # identifier only
    "date",               # not useful in this model
    "severity_level",     # removed after leakage analysis
    "affected_population" # removed after leakage analysis
]
df = df.drop(columns=DROP_COLS)
print(f"✅ Dropped columns: {DROP_COLS}")

# ── 3. Define features & target ────────────────────────────────────────────
TARGET = "is_major_disaster"

CATEGORICAL = ["disaster_type", "location", "aid_provided"]
NUMERICAL   = [
    "latitude",
    "longitude",
    "estimated_economic_loss_usd",
    "response_time_hours",
    "infrastructure_damage_index",
]

X = df[CATEGORICAL + NUMERICAL]
y = df[TARGET]

print(f"\n✅ Features  →  {len(CATEGORICAL)} categorical + {len(NUMERICAL)} numerical")
print(f"✅ Target distribution:\n{y.value_counts().to_string()}")

# ── 4. Train / Test split ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✅ Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# ── 5. Preprocessor  (OHE + StandardScaler) ───────────────────────────────
preprocessor = ColumnTransformer(transformers=[
    ("ohe",    OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ("scaler", StandardScaler(),                                             NUMERICAL),
])

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc  = preprocessor.transform(X_test)
print("✅ Preprocessing done  (OneHotEncoder + StandardScaler)")

# ── 6. Train Decision Tree ─────────────────────────────────────────────────
#    Best params from GridSearchCV (Sprint 3)
model = DecisionTreeClassifier(
    criterion         = "entropy",
    max_depth         = 5,
    min_samples_split = 2,
    min_samples_leaf  = 2,
    random_state      = 42,
)

model.fit(X_train_proc, y_train)
print("\n✅ Decision Tree trained successfully")
print(f"   Best params used: criterion=entropy | max_depth=5 | "
      f"min_samples_split=2 | min_samples_leaf=2")

# ── 7. Evaluate ────────────────────────────────────────────────────────────
y_train_pred = model.predict(X_train_proc)
y_test_pred  = model.predict(X_test_proc)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc  = accuracy_score(y_test,  y_test_pred)

print("\n" + "─" * 50)
print("  TRAINING PERFORMANCE")
print("─" * 50)
print(f"  Accuracy  : {train_acc:.4f}")
print(f"  Precision : {precision_score(y_train, y_train_pred):.4f}")
print(f"  Recall    : {recall_score(y_train, y_train_pred):.4f}")
print(f"  F1 Score  : {f1_score(y_train, y_train_pred):.4f}")

print("\n" + "─" * 50)
print("  TESTING PERFORMANCE")
print("─" * 50)
print(f"  Accuracy  : {test_acc:.4f}")
print(f"  Precision : {precision_score(y_test, y_test_pred):.4f}")
print(f"  Recall    : {recall_score(y_test, y_test_pred):.4f}")
print(f"  F1 Score  : {f1_score(y_test, y_test_pred):.4f}")

gap = train_acc - test_acc
if gap > 0.10:
    fit = "⚠️  Overfitting"
elif train_acc < 0.60:
    fit = "⚠️  Underfitting"
else:
    fit = "✅  Good Fit"
print(f"\n  Train-Test Gap : {gap:.4f}  →  {fit}")

print("\n" + "─" * 50)
print("  CONFUSION MATRIX")
print("─" * 50)
cm = confusion_matrix(y_test, y_test_pred)
print(f"  True Negative  (Not Major, correct) : {cm[0][0]}")
print(f"  False Positive (Not Major, wrong)   : {cm[0][1]}")
print(f"  False Negative (Major, wrong)       : {cm[1][0]}")
print(f"  True Positive  (Major, correct)     : {cm[1][1]}")

print("\n" + "─" * 50)
print("  CLASSIFICATION REPORT")
print("─" * 50)
print(classification_report(y_test, y_test_pred,
      target_names=["Not Major Disaster", "Major Disaster"]))

# ── 8. Save model + preprocessor ──────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

print("=" * 50)
print("✅  model.pkl        saved successfully")
print("✅  preprocessor.pkl saved successfully")
print("=" * 50)
print("\n👉  Now run:  streamlit run app.py")