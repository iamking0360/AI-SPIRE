import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, classification_report, 
                              mean_squared_error, r2_score, confusion_matrix)
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("MODULE 1: ASSESSMENT MODULE")
print("Evaluates marks, knowledge, aptitude, communication, coding")
print("=" * 60)

# ─── Synthetic Dataset ───────────────────────────────────────────
np.random.seed(42)
n = 500

# Features: realistic student assessment columns
math_score        = np.random.randint(40, 100, n)
science_score     = np.random.randint(40, 100, n)
english_score     = np.random.randint(40, 100, n)
aptitude_score    = np.random.randint(30, 100, n)
coding_score      = np.random.randint(20, 100, n)
communication     = np.random.randint(40, 100, n)
problem_solving   = np.random.randint(30, 100, n)
creativity        = np.random.randint(30, 100, n)

# Overall performance = weighted average
performance_score = (
    0.20 * math_score +
    0.15 * science_score +
    0.10 * english_score +
    0.20 * aptitude_score +
    0.15 * coding_score +
    0.10 * communication +
    0.05 * problem_solving +
    0.05 * creativity
) + np.random.randn(n) * 3

performance_score = np.clip(performance_score, 0, 100)

# Classification target: grade
def assign_grade(score):
    if score >= 85: return 'A'
    elif score >= 70: return 'B'
    elif score >= 55: return 'C'
    elif score >= 40: return 'D'
    else: return 'F'

grades = np.array([assign_grade(s) for s in performance_score])

df = pd.DataFrame({
    'math_score': math_score,
    'science_score': science_score,
    'english_score': english_score,
    'aptitude_score': aptitude_score,
    'coding_score': coding_score,
    'communication': communication,
    'problem_solving': problem_solving,
    'creativity': creativity,
    'performance_score': performance_score,
    'grade': grades
})

print(f"\nDataset shape: {df.shape}")
print(f"Grade distribution:\n{df['grade'].value_counts()}")

X = df[['math_score','science_score','english_score','aptitude_score',
        'coding_score','communication','problem_solving','creativity']].values

le = LabelEncoder()
y_class = le.fit_transform(df['grade'].values)
y_reg   = df['performance_score'].values

X_tr, X_te, yc_tr, yc_te = train_test_split(X, y_class, test_size=0.2, random_state=42)
_, _, yr_tr, yr_te        = train_test_split(X, y_reg, test_size=0.2, random_state=42)

# ─── Train 5 Models ──────────────────────────────────────────────
models = {
    'Decision Tree':         DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc', StandardScaler()), ('lr', LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc', StandardScaler()), ('pf', PolynomialFeatures(2, include_bias=False)), ('lr', LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc', StandardScaler()), ('lg', LogisticRegression(max_iter=500))]),
}

results = {}
print("\n── Model Comparison ──")
for name, model in models.items():
    if name in ['Linear Regression', 'Polynomial Regression']:
        model.fit(X_tr, yr_tr)
        preds = model.predict(X_te)
        score = r2_score(yr_te, preds)
        results[name] = ('R2', round(score, 4))
        print(f"  {name:30s} | R2 Score: {score:.4f}")
    else:
        model.fit(X_tr, yc_tr)
        preds = model.predict(X_te)
        score = accuracy_score(yc_te, preds)
        results[name] = ('Accuracy', round(score, 4))
        print(f"  {name:30s} | Accuracy: {score:.4f}")

# Best by highest numeric score
best_name = max(results, key=lambda k: results[k][1])
print(f"\n✅ Best Model: {best_name} ({results[best_name][0]}: {results[best_name][1]})")

best_model = models[best_name]
os.makedirs('models', exist_ok=True)
joblib.dump(best_model, 'models/model_1.pkl')
joblib.dump(le, 'models/label_encoder_1.pkl')
joblib.dump(results, 'models/results_1.pkl')
print("Saved: models/model_1.pkl, label_encoder_1.pkl, results_1.pkl")
