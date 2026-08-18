"""
AIspire - Master ML Training Script
Reads from CSV databases in data/ and trains 5 ML models per module:
1. Decision Tree
2. Random Forest
3. Linear Regression
4. Polynomial Regression
5. Logistic Regression
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score

os.makedirs('models', exist_ok=True)

# =====================================================================
# MODULE 1 - ASSESSMENT (from data/assessment_database.csv)
# =====================================================================
print(">>> MODULE 1: Assessment (loading data/assessment_database.csv)")
df1 = pd.read_csv('data/assessment_database.csv')
features1 = ['math_score','science_score','english_score','aptitude_score',
             'coding_score','communication','problem_solving','creativity']
X1 = df1[features1].values
le1 = LabelEncoder()
y1c = le1.fit_transform(df1['grade'].values)
y1r = df1['performance_score'].values

Xtr, Xte, yctr, ycte = train_test_split(X1, y1c, test_size=0.2, random_state=42)
_, _, yrtr, yrte     = train_test_split(X1, y1r, test_size=0.2, random_state=42)

m1 = {
    'Decision Tree':         DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc',StandardScaler()),('lr',LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc',StandardScaler()),('pf',PolynomialFeatures(2,include_bias=False)),('lr',LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc',StandardScaler()),('lg',LogisticRegression(max_iter=500))])
}
res1 = {}
for nm, mo in m1.items():
    if nm in ['Linear Regression','Polynomial Regression']:
        mo.fit(Xtr, yrtr)
        s = r2_score(yrte, mo.predict(Xte))
        res1[nm] = ('R2', round(s, 4))
    else:
        mo.fit(Xtr, yctr)
        s = accuracy_score(ycte, mo.predict(Xte))
        res1[nm] = ('Accuracy', round(s, 4))
    print(f"  {nm:25s} | {res1[nm][0]}: {res1[nm][1]}")

best1 = max(res1, key=lambda k: res1[k][1])
print(f"  => Best Model: {best1} ({res1[best1][0]} = {res1[best1][1]})\n")
joblib.dump(m1[best1], 'models/model_1.pkl')
joblib.dump(le1, 'models/label_encoder_1.pkl')
joblib.dump(res1, 'models/results_1.pkl')


# =====================================================================
# MODULE 2 - CAREER MATCH (from data/career_database.csv)
# =====================================================================
print(">>> MODULE 2: Career Match (loading data/career_database.csv)")
df2 = pd.read_csv('data/career_database.csv')
features2 = ['math','coding','communication','creativity','problem_solving','aptitude','leadership']
X2 = df2[features2].values
le2 = LabelEncoder()
y2c = le2.fit_transform(df2['recommended_career'].values)

Xtr2, Xte2, ytr2, yte2 = train_test_split(X2, y2c, test_size=0.2, random_state=42)

CAREERS = {
    'Software Engineer':     {'coding':0.40,'math':0.25,'problem_solving':0.20,'communication':0.10,'creativity':0.05},
    'Data Scientist':        {'math':0.35,'coding':0.30,'problem_solving':0.20,'creativity':0.10,'communication':0.05},
    'UI/UX Designer':        {'creativity':0.45,'communication':0.25,'problem_solving':0.15,'math':0.10,'coding':0.05},
    'Cybersecurity Analyst': {'problem_solving':0.35,'coding':0.30,'math':0.20,'communication':0.10,'creativity':0.05},
    'Product Manager':       {'communication':0.40,'problem_solving':0.30,'creativity':0.15,'math':0.10,'coding':0.05},
}

m2 = {
    'Decision Tree':         DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=150, random_state=42),
    'Linear Regression':     Pipeline([('sc',StandardScaler()),('lr',LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc',StandardScaler()),('pf',PolynomialFeatures(2,include_bias=False)),('lr',LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc',StandardScaler()),('lg',LogisticRegression(multi_class='ovr',max_iter=1000))])
}
res2 = {}
for nm, mo in m2.items():
    if nm in ['Linear Regression','Polynomial Regression']:
        mo.fit(Xtr2, ytr2.astype(float))
        p = np.round(mo.predict(Xte2)).astype(int).clip(0, len(le2.classes_)-1)
        s = accuracy_score(yte2, p)
        res2[nm] = ('Accuracy', round(s, 4))
    else:
        mo.fit(Xtr2, ytr2)
        s = accuracy_score(yte2, mo.predict(Xte2))
        res2[nm] = ('Accuracy', round(s, 4))
    print(f"  {nm:25s} | {res2[nm][0]}: {res2[nm][1]}")

best2 = max(res2, key=lambda k: res2[k][1])
print(f"  => Best Model: {best2} ({res2[best2][0]} = {res2[best2][1]})\n")
joblib.dump(m2[best2], 'models/model_2.pkl')
joblib.dump(le2, 'models/label_encoder_2.pkl')
joblib.dump(CAREERS, 'models/career_weights.pkl')
joblib.dump(res2, 'models/results_2.pkl')


# =====================================================================
# MODULE 3 - RESUME (from data/resume_database.csv)
# =====================================================================
print(">>> MODULE 3: Resume (loading data/resume_database.csv)")
df3 = pd.read_csv('data/resume_database.csv')
ALL_SKILLS = [
    'Python','Java','JavaScript','C++','SQL','HTML/CSS',
    'Machine Learning','Deep Learning','Data Analysis',
    'React','Node.js','Django','Flask','Git','Docker',
    'Kubernetes','AWS','Azure','Linux','Networking',
    'Cybersecurity','UI/UX Design','Figma','Communication',
    'Leadership','Problem Solving','Agile/Scrum'
]
CAREER_SKILLS = {
    'Software Engineer':    ['Python','Java','JavaScript','C++','SQL','Git','Docker','React','Node.js','Linux'],
    'Data Scientist':       ['Python','Machine Learning','Deep Learning','Data Analysis','SQL','Docker','AWS'],
    'UI/UX Designer':       ['UI/UX Design','Figma','JavaScript','HTML/CSS','Communication','React'],
    'Cybersecurity Analyst':['Networking','Cybersecurity','Linux','Python','C++','AWS','Docker','Kubernetes'],
    'Product Manager':      ['Communication','Leadership','Problem Solving','Agile/Scrum','UI/UX Design','SQL'],
}
X3 = df3[ALL_SKILLS].values
le3 = LabelEncoder()
y3c = le3.fit_transform(df3['ats_grade'].values)
y3r = df3['ats_score'].values

Xtr3, Xte3, y3ctr, y3cte = train_test_split(X3, y3c, test_size=0.2, random_state=42)
_, _, y3rtr, y3rte        = train_test_split(X3, y3r, test_size=0.2, random_state=42)

m3 = {
    'Decision Tree':         DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc',StandardScaler()),('lr',LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc',StandardScaler()),('pf',PolynomialFeatures(2,include_bias=False)),('lr',LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc',StandardScaler()),('lg',LogisticRegression(max_iter=500))])
}
res3 = {}
for nm, mo in m3.items():
    if nm in ['Linear Regression','Polynomial Regression']:
        mo.fit(Xtr3, y3rtr)
        s = r2_score(y3rte, mo.predict(Xte3))
        res3[nm] = ('R2', round(s, 4))
    else:
        mo.fit(Xtr3, y3ctr)
        s = accuracy_score(y3cte, mo.predict(Xte3))
        res3[nm] = ('Accuracy', round(s, 4))
    print(f"  {nm:25s} | {res3[nm][0]}: {res3[nm][1]}")

best3 = max(res3, key=lambda k: res3[k][1])
print(f"  => Best Model: {best3} ({res3[best3][0]} = {res3[best3][1]})\n")
joblib.dump(m3[best3], 'models/model_3.pkl')
joblib.dump(le3, 'models/label_encoder_3.pkl')
joblib.dump(ALL_SKILLS, 'models/all_skills.pkl')
joblib.dump(CAREER_SKILLS, 'models/career_skills.pkl')
joblib.dump(res3, 'models/results_3.pkl')


# =====================================================================
# MODULE 4 - ROADMAP (from data/roadmap_database.csv)
# =====================================================================
print(">>> MODULE 4: Roadmap (loading data/roadmap_database.csv)")
df4 = pd.read_csv('data/roadmap_database.csv')
features4 = ['skills_known_count','assessment_score','career_fit_score','coding_level','months_free']
X4 = df4[features4].values
y4 = df4['roadmap_complexity_level'].values

Xtr4, Xte4, ytr4, yte4 = train_test_split(X4, y4, test_size=0.2, random_state=42)
ytr4b, yte4b = (ytr4 > 3.0).astype(int), (yte4 > 3.0).astype(int)

ROADMAP_PHASES = {
    'Software Engineer':['Foundations: Python/Java Basics','Data Structures & Algorithms','Web Dev (HTML/CSS/JS)','Backend: Django/Node.js','Database Design & SQL','Git & Version Control','Docker & DevOps Basics','System Design','Cloud (AWS/Azure)','Capstone Project'],
    'Data Scientist':['Python & Statistics','Data Analysis with Pandas','Data Visualization','ML Basics (Scikit-Learn)','Supervised & Unsupervised Learning','Deep Learning & Neural Networks','SQL for Data Analysis','Big Data Basics','Model Deployment (Flask)','Capstone ML Project'],
    'UI/UX Designer':['Design Principles & Color Theory','Wireframing & Prototyping','Figma Mastery','User Research Methods','HTML/CSS for Designers','Responsive Design','Usability Testing','Design Systems','Portfolio Building','Industry Project'],
    'Cybersecurity Analyst':['Networking Fundamentals','Linux Command Line','Python for Security','Ethical Hacking Basics','Cryptography','Web Application Security','Penetration Testing','SIEM & Log Analysis','Cloud Security','CTF & Certification'],
    'Product Manager':['Product Thinking & Strategy','Agile & Scrum','User Story Writing','Roadmap Planning Tools','Stakeholder Communication','Data-Driven Decisions','Competitive Analysis','A/B Testing & Metrics','Product Launch Strategy','Case Study Portfolio'],
}

m4 = {
    'Decision Tree':         DecisionTreeRegressor(max_depth=6, random_state=42),
    'Random Forest':         RandomForestRegressor(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc',StandardScaler()),('lr',LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc',StandardScaler()),('pf',PolynomialFeatures(2,include_bias=False)),('lr',LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc',StandardScaler()),('lg',LogisticRegression(max_iter=500))])
}
res4 = {}
for nm, mo in m4.items():
    if nm == 'Logistic Regression':
        mo.fit(Xtr4, ytr4b)
        s = accuracy_score(yte4b, mo.predict(Xte4))
        res4[nm] = ('Accuracy', round(s, 4))
    else:
        mo.fit(Xtr4, ytr4)
        s = r2_score(yte4, mo.predict(Xte4))
        res4[nm] = ('R2', round(s, 4))
    print(f"  {nm:25s} | {res4[nm][0]}: {res4[nm][1]}")

best4 = max(res4, key=lambda k: res4[k][1])
print(f"  => Best Model: {best4} ({res4[best4][0]} = {res4[best4][1]})\n")
joblib.dump(m4[best4], 'models/model_4.pkl')
joblib.dump(ROADMAP_PHASES, 'models/roadmap_phases.pkl')
joblib.dump(res4, 'models/results_4.pkl')


# =====================================================================
# MODULE 5 - SKILL GRAPH (from data/skillgraph_database.csv)
# =====================================================================
print(">>> MODULE 5: Skill Graph (loading data/skillgraph_database.csv)")
df5 = pd.read_csv('data/skillgraph_database.csv')
features5 = ALL_SKILLS + ['assessment_percent','career_category_idx','resume_score']
X5 = df5[features5].values
y5r = df5['skill_connectivity_score'].values
y5c = (y5r >= 60.0).astype(int)

Xtr5, Xte5, y5rtr, y5rte = train_test_split(X5, y5r, test_size=0.2, random_state=42)
_, _, y5ctr, y5cte        = train_test_split(X5, y5c, test_size=0.2, random_state=42)

SKILL_EDGES = {
    'Python':['Machine Learning','Django','Flask','Data Analysis'],
    'JavaScript':['React','Node.js','HTML/CSS'],
    'Machine Learning':['Deep Learning','Data Analysis','Python'],
    'Deep Learning':['Machine Learning','Python'],
    'Docker':['Kubernetes','Linux','AWS'],
    'Linux':['Networking','Cybersecurity','Docker'],
    'SQL':['Data Analysis','Python','AWS'],
    'Git':['Docker','Linux'],
    'React':['JavaScript','HTML/CSS','UI/UX Design'],
    'AWS':['Docker','Kubernetes','Azure'],
    'Communication':['Leadership','Agile/Scrum'],
    'UI/UX Design':['Figma','HTML/CSS','React'],
    'Cybersecurity':['Networking','Linux','Python']
}

m5 = {
    'Decision Tree':         DecisionTreeRegressor(max_depth=6, random_state=42),
    'Random Forest':         RandomForestRegressor(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc',StandardScaler()),('lr',LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc',StandardScaler()),('pf',PolynomialFeatures(2,include_bias=False)),('lr',LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc',StandardScaler()),('lg',LogisticRegression(max_iter=500))])
}
res5 = {}
for nm, mo in m5.items():
    if nm == 'Logistic Regression':
        mo.fit(Xtr5, y5ctr)
        s = accuracy_score(y5cte, mo.predict(Xte5))
        res5[nm] = ('Accuracy', round(s, 4))
    else:
        mo.fit(Xtr5, y5rtr)
        s = r2_score(y5rte, mo.predict(Xte5))
        res5[nm] = ('R2', round(s, 4))
    print(f"  {nm:25s} | {res5[nm][0]}: {res5[nm][1]}")

best5 = max(res5, key=lambda k: res5[k][1])
print(f"  => Best Model: {best5} ({res5[best5][0]} = {res5[best5][1]})\n")
joblib.dump(m5[best5], 'models/model_5.pkl')
joblib.dump(ALL_SKILLS, 'models/all_skills_5.pkl')
joblib.dump(SKILL_EDGES, 'models/skill_edges.pkl')
joblib.dump(res5, 'models/results_5.pkl')

print("All 5 models trained directly from CSV databases and saved to models/ folder.")
