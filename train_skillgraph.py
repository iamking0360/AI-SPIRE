import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("MODULE 5: SKILL GRAPH MODULE")
print("Generates weighted skill graph from all modules' data")
print("=" * 60)

ALL_SKILLS = [
    'Python', 'Java', 'JavaScript', 'C++', 'SQL', 'HTML/CSS',
    'Machine Learning', 'Deep Learning', 'Data Analysis',
    'React', 'Node.js', 'Django', 'Flask', 'Git', 'Docker',
    'Kubernetes', 'AWS', 'Azure', 'Linux', 'Networking',
    'Cybersecurity', 'UI/UX Design', 'Figma', 'Communication',
    'Leadership', 'Problem Solving', 'Agile/Scrum'
]

# Skill relationships (edges in skill graph)
SKILL_EDGES = {
    'Python':        ['Machine Learning', 'Django', 'Flask', 'Data Analysis'],
    'JavaScript':    ['React', 'Node.js', 'HTML/CSS'],
    'Machine Learning': ['Deep Learning', 'Data Analysis', 'Python'],
    'Docker':        ['Kubernetes', 'Linux', 'AWS'],
    'Linux':         ['Networking', 'Cybersecurity', 'Docker'],
    'SQL':           ['Data Analysis', 'Python', 'AWS'],
    'Git':           ['Docker', 'Linux'],
    'React':         ['JavaScript', 'HTML/CSS', 'UI/UX Design'],
    'AWS':           ['Docker', 'Kubernetes', 'Azure'],
    'Communication': ['Leadership', 'Agile/Scrum'],
}

np.random.seed(42)
n = 700

# Features: binary skill knowledge (simulating all module outputs)
skill_presence = np.random.randint(0, 2, (n, len(ALL_SKILLS)))
skill_df = pd.DataFrame(skill_presence, columns=ALL_SKILLS)

# Extra features
assessment_pct  = np.random.randint(40, 100, n)
career_idx      = np.random.randint(0, 5, n)
resume_score    = np.random.randint(30, 100, n)

# Target: overall skill graph score (how connected the student's skills are)
# More skills + more interconnected = higher score
connectivity_bonus = np.array([
    sum(1 for s in ALL_SKILLS if skill_df.iloc[i][s] == 1
        and any(skill_df.iloc[i].get(linked, 0) == 1
                for linked in SKILL_EDGES.get(s, [])))
    for i in range(n)
], dtype=float)

skill_score = (
    0.4  * skill_df.sum(axis=1) / len(ALL_SKILLS) * 100 +
    0.25 * assessment_pct +
    0.2  * resume_score +
    0.15 * (connectivity_bonus / 5 * 100)
) + np.random.randn(n) * 3
skill_score = np.clip(skill_score, 0, 100)

X = np.column_stack([skill_presence, assessment_pct, career_idx, resume_score])
y_reg   = skill_score
y_class = (skill_score >= 60).astype(int)  # 1 = strong skill profile

X_tr, X_te, yr_tr, yr_te = train_test_split(X, y_reg,   test_size=0.2, random_state=42)
_, _, yc_tr, yc_te        = train_test_split(X, y_class, test_size=0.2, random_state=42)

models = {
    'Decision Tree':         DecisionTreeRegressor(max_depth=6, random_state=42),
    'Random Forest':         RandomForestRegressor(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc', StandardScaler()), ('lr', LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc', StandardScaler()), ('pf', PolynomialFeatures(2, include_bias=False)), ('lr', LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc', StandardScaler()), ('lg', LogisticRegression(max_iter=500))]),
}

results = {}
print("\n── Model Comparison ──")
for name, model in models.items():
    if name == 'Logistic Regression':
        model.fit(X_tr, yc_tr)
        score = accuracy_score(yc_te, model.predict(X_te))
        results[name] = ('Accuracy', round(score, 4))
        print(f"  {name:30s} | Accuracy: {score:.4f}")
    else:
        model.fit(X_tr, yr_tr)
        score = r2_score(yr_te, model.predict(X_te))
        results[name] = ('R2', round(score, 4))
        print(f"  {name:30s} | R2 Score: {score:.4f}")

best_name = max(results, key=lambda k: results[k][1])
print(f"\n✅ Best Model: {best_name} ({results[best_name][0]}: {results[best_name][1]})")

best_model = models[best_name]
joblib.dump(best_model, 'models/model_5.pkl')
joblib.dump(ALL_SKILLS, 'models/all_skills_5.pkl')
joblib.dump(SKILL_EDGES, 'models/skill_edges.pkl')
joblib.dump(results, 'models/results_5.pkl')
print("Saved: model_5.pkl, all_skills_5.pkl, skill_edges.pkl, results_5.pkl")
