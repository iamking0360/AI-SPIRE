import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder, MultiLabelBinarizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score, hamming_loss
from sklearn.multiclass import OneVsRestClassifier
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ─── All Tech Skills that can appear in a resume ─────────────────
ALL_SKILLS = [
    'Python', 'Java', 'JavaScript', 'C++', 'SQL', 'HTML/CSS',
    'Machine Learning', 'Deep Learning', 'Data Analysis',
    'React', 'Node.js', 'Django', 'Flask', 'Git', 'Docker',
    'Kubernetes', 'AWS', 'Azure', 'Linux', 'Networking',
    'Cybersecurity', 'UI/UX Design', 'Figma', 'Communication',
    'Leadership', 'Problem Solving', 'Agile/Scrum'
]

# ─── Career → Required Skills mapping ────────────────────────────
CAREER_SKILLS = {
    'Software Engineer':    ['Python','Java','JavaScript','C++','SQL','Git','Docker','React','Node.js','Linux'],
    'Data Scientist':       ['Python','Machine Learning','Deep Learning','Data Analysis','SQL','TensorFlow','Docker','AWS'],
    'UI/UX Designer':       ['UI/UX Design','Figma','JavaScript','HTML/CSS','Communication','React'],
    'Cybersecurity Analyst':['Networking','Cybersecurity','Linux','Python','C++','AWS','Docker','Kubernetes'],
    'Product Manager':      ['Communication','Leadership','Problem Solving','Agile/Scrum','UI/UX Design','SQL'],
}

print("=" * 60)
print("MODULE 3: RESUME MODULE")
print("Predicts learned and not-learned skills from resume features")
print("=" * 60)

np.random.seed(42)
n = 600

# Binary presence of each skill (simulating parsed resume)
skill_presence = np.random.randint(0, 2, (n, len(ALL_SKILLS)))
skill_df = pd.DataFrame(skill_presence, columns=ALL_SKILLS)

# Total known skills
total_skills = skill_df.sum(axis=1)

# A "resume strength score" (1-100) based on skill count + randomness
resume_score = (total_skills / len(ALL_SKILLS) * 100) + np.random.randn(n) * 8
resume_score = np.clip(resume_score, 10, 100)

# ATS grade: A/B/C/D/F
def ats_grade(score):
    if score >= 75: return 'A'
    elif score >= 60: return 'B'
    elif score >= 45: return 'C'
    elif score >= 30: return 'D'
    else: return 'F'

grades = [ats_grade(s) for s in resume_score]

X = skill_df.values
le = LabelEncoder()
y_class = le.fit_transform(grades)
y_reg = resume_score.values

X_tr, X_te, yc_tr, yc_te = train_test_split(X, y_class, test_size=0.2, random_state=42)
_, _, yr_tr, yr_te        = train_test_split(X, y_reg,   test_size=0.2, random_state=42)

models = {
    'Decision Tree':         DecisionTreeClassifier(max_depth=8, random_state=42),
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
        score = r2_score(yr_te, model.predict(X_te))
        results[name] = ('R2', round(score, 4))
        print(f"  {name:30s} | R2 Score: {score:.4f}")
    else:
        model.fit(X_tr, yc_tr)
        score = accuracy_score(yc_te, model.predict(X_te))
        results[name] = ('Accuracy', round(score, 4))
        print(f"  {name:30s} | Accuracy: {score:.4f}")

best_name = max(results, key=lambda k: results[k][1])
print(f"\n✅ Best Model: {best_name} ({results[best_name][0]}: {results[best_name][1]})")

best_model = models[best_name]
joblib.dump(best_model, 'models/model_3.pkl')
joblib.dump(le, 'models/label_encoder_3.pkl')
joblib.dump(ALL_SKILLS, 'models/all_skills.pkl')
joblib.dump(CAREER_SKILLS, 'models/career_skills.pkl')
joblib.dump(results, 'models/results_3.pkl')
print("Saved: model_3.pkl, label_encoder_3.pkl, all_skills.pkl, career_skills.pkl, results_3.pkl")
