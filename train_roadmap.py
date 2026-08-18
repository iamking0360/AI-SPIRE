import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("MODULE 4: ROADMAP MODULE")
print("Generates personalized learning roadmap based on skill gaps")
print("=" * 60)

# Roadmap phases mapped to career paths
ROADMAP_PHASES = {
    'Software Engineer': [
        'Foundations: Python/Java Basics',
        'Data Structures & Algorithms',
        'Web Development (HTML/CSS/JS)',
        'Backend: Django/Node.js',
        'Database Design & SQL',
        'Git & Version Control',
        'Docker & DevOps Basics',
        'System Design',
        'Cloud (AWS/Azure)',
        'Capstone Project'
    ],
    'Data Scientist': [
        'Python & Statistics Foundations',
        'Data Analysis with Pandas/NumPy',
        'Data Visualization (Matplotlib/Seaborn)',
        'Machine Learning Basics (Scikit-Learn)',
        'Supervised & Unsupervised Learning',
        'Deep Learning & Neural Networks',
        'SQL for Data Analysis',
        'Big Data (Spark Basics)',
        'Model Deployment (Flask/FastAPI)',
        'Capstone ML Project'
    ],
    'UI/UX Designer': [
        'Design Principles & Color Theory',
        'Wireframing & Prototyping',
        'Figma Mastery',
        'User Research Methods',
        'HTML/CSS for Designers',
        'Responsive Design',
        'Usability Testing',
        'Design Systems',
        'Portfolio Building',
        'Industry Project'
    ],
    'Cybersecurity Analyst': [
        'Networking Fundamentals',
        'Linux Command Line',
        'Python for Security',
        'Ethical Hacking Basics',
        'Cryptography',
        'Web Application Security',
        'Penetration Testing',
        'SIEM & Log Analysis',
        'Cloud Security',
        'CTF Challenges & Certification'
    ],
    'Product Manager': [
        'Product Thinking & Strategy',
        'Agile & Scrum Methodology',
        'User Story Writing',
        'Roadmap Planning Tools',
        'Stakeholder Communication',
        'Data-Driven Decision Making',
        'Competitive Analysis',
        'A/B Testing & Metrics',
        'Product Launch Strategy',
        'Case Study Portfolio'
    ]
}

np.random.seed(42)
n = 600

# Features: skill levels per area (from modules 1 & 2)
skills_known   = np.random.randint(0, 15, n)   # num known skills
assessment_score = np.random.randint(40, 100, n)
career_fit_score = np.random.randint(50, 100, n)
coding_level   = np.random.randint(1, 5, n)     # 1=beginner, 4=expert
months_free    = np.random.randint(1, 12, n)    # time available

# Roadmap complexity (1=easy, 5=very advanced) → regression target
roadmap_level  = (
    0.3 * coding_level +
    0.25 * (assessment_score / 100 * 5) +
    0.2 * (career_fit_score / 100 * 5) +
    0.15 * (skills_known / 15 * 5) +
    0.1 * (months_free / 12 * 5)
) + np.random.randn(n) * 0.3
roadmap_level = np.clip(roadmap_level, 1, 5)

df = pd.DataFrame({
    'skills_known': skills_known, 'assessment_score': assessment_score,
    'career_fit_score': career_fit_score, 'coding_level': coding_level,
    'months_free': months_free, 'roadmap_level': roadmap_level
})

X = df[['skills_known','assessment_score','career_fit_score','coding_level','months_free']].values
y = df['roadmap_level'].values

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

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
        y_bin = (y_tr > 3).astype(int)
        y_te_bin = (y_te > 3).astype(int)
        model.fit(X_tr, y_bin)
        score = accuracy_score(y_te_bin, model.predict(X_te))
        results[name] = ('Accuracy(advanced?)', round(score, 4))
        print(f"  {name:30s} | Accuracy: {score:.4f}")
    else:
        model.fit(X_tr, y_tr)
        score = r2_score(y_te, model.predict(X_te))
        results[name] = ('R2', round(score, 4))
        print(f"  {name:30s} | R2 Score: {score:.4f}")

best_name = max(results, key=lambda k: results[k][1])
print(f"\n✅ Best Model: {best_name} ({results[best_name][0]}: {results[best_name][1]})")

best_model = models[best_name]
joblib.dump(best_model, 'models/model_4.pkl')
joblib.dump(ROADMAP_PHASES, 'models/roadmap_phases.pkl')
joblib.dump(results, 'models/results_4.pkl')
print("Saved: model_4.pkl, roadmap_phases.pkl, results_4.pkl")
