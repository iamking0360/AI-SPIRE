import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("MODULE 2: CAREER MATCH MODULE")
print("Predicts best career & differentiates all options based on skills")
print("=" * 60)

np.random.seed(42)
n = 800

# Careers and their typical skill weights
CAREERS = {
    'Software Engineer':     {'coding': 0.40, 'math': 0.25, 'problem_solving': 0.20, 'communication': 0.10, 'creativity': 0.05},
    'Data Scientist':        {'math': 0.35,   'coding': 0.30, 'problem_solving': 0.20, 'creativity': 0.10, 'communication': 0.05},
    'UI/UX Designer':        {'creativity': 0.45,'communication': 0.25, 'problem_solving': 0.15, 'math': 0.10, 'coding': 0.05},
    'Cybersecurity Analyst': {'problem_solving': 0.35, 'coding': 0.30, 'math': 0.20, 'communication': 0.10, 'creativity': 0.05},
    'Product Manager':       {'communication': 0.40, 'problem_solving': 0.30, 'creativity': 0.15, 'math': 0.10, 'coding': 0.05},
}
career_names = list(CAREERS.keys())

# Generate student profiles
math           = np.random.randint(30, 100, n)
coding         = np.random.randint(20, 100, n)
communication  = np.random.randint(30, 100, n)
creativity     = np.random.randint(30, 100, n)
problem_solving= np.random.randint(30, 100, n)
aptitude       = np.random.randint(40, 100, n)
leadership     = np.random.randint(30, 100, n)

# Assign best-fit career based on weighted match
def best_career(m, c, comm, cr, ps):
    scores = {}
    for career, weights in CAREERS.items():
        scores[career] = (
            weights.get('math', 0) * m +
            weights.get('coding', 0) * c +
            weights.get('communication', 0) * comm +
            weights.get('creativity', 0) * cr +
            weights.get('problem_solving', 0) * ps
        )
    return max(scores, key=scores.get)

labels = [best_career(math[i], coding[i], communication[i], creativity[i], problem_solving[i])
          for i in range(n)]

df = pd.DataFrame({
    'math': math, 'coding': coding, 'communication': communication,
    'creativity': creativity, 'problem_solving': problem_solving,
    'aptitude': aptitude, 'leadership': leadership, 'career': labels
})

print(f"\nCareer distribution:\n{df['career'].value_counts()}")

X = df[['math','coding','communication','creativity','problem_solving','aptitude','leadership']].values
le = LabelEncoder()
y = le.fit_transform(df['career'].values)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    'Decision Tree':         DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=150, random_state=42),
    'Linear Regression':     Pipeline([('sc', StandardScaler()), ('lr', LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc', StandardScaler()), ('pf', PolynomialFeatures(2, include_bias=False)), ('lr', LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc', StandardScaler()), ('lg', LogisticRegression(multi_class='ovr', max_iter=1000))]),
}

results = {}
print("\n── Model Comparison ──")
for name, model in models.items():
    if name in ['Linear Regression', 'Polynomial Regression']:
        model.fit(X_tr, y_tr.astype(float))
        preds = np.round(model.predict(X_te)).astype(int).clip(0, len(career_names)-1)
        score = accuracy_score(y_te, preds)
        results[name] = ('Accuracy(reg)', round(score, 4))
        print(f"  {name:30s} | Approx Accuracy: {score:.4f}")
    else:
        model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        score = accuracy_score(y_te, preds)
        results[name] = ('Accuracy', round(score, 4))
        print(f"  {name:30s} | Accuracy: {score:.4f}")

best_name = max(results, key=lambda k: results[k][1])
print(f"\n✅ Best Model: {best_name} ({results[best_name][0]}: {results[best_name][1]})")

best_model = models[best_name]
joblib.dump(best_model, 'models/model_2.pkl')
joblib.dump(le, 'models/label_encoder_2.pkl')
joblib.dump(CAREERS, 'models/career_weights.pkl')
joblib.dump(results, 'models/results_2.pkl')
print("Saved: models/model_2.pkl, label_encoder_2.pkl, career_weights.pkl, results_2.pkl")
