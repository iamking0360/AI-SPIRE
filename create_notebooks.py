import nbformat as nbf
import os

os.makedirs('notebooks', exist_ok=True)

notebook_defs = [
    {
        "filename": "notebooks/1_assessment_module.ipynb",
        "title": "Module 1: Student Skill Assessment & Grade Prediction",
        "csv_path": "data/assessment_database.csv",
        "desc": "Loads student academic marks and skill scores from `data/assessment_database.csv`, evaluates 5 ML models (Decision Tree, Random Forest, Linear Regression, Polynomial Regression, Logistic Regression), and selects the best model for real-time assessment.",
        "code": """# 1. Import Libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score, classification_report
import joblib

# 2. Load Dataset from CSV Database
csv_path = '../data/assessment_database.csv' if os.path.exists('../data/assessment_database.csv') else 'data/assessment_database.csv'
df = pd.read_csv(csv_path)
print("Assessment Dataset Loaded successfully. Shape:", df.shape)
display(df.head())

# 3. Exploratory Data Analysis
print("\\n--- Dataset Summary ---")
display(df.describe())
print("\\nGrade Distribution:")
print(df['grade'].value_counts())

# 4. Feature Extraction & Train-Test Split
feature_cols = ['math_score','science_score','english_score','aptitude_score',
                'coding_score','communication','problem_solving','creativity']
X = df[feature_cols].values
le = LabelEncoder()
y_class = le.fit_transform(df['grade'].values)
y_reg = df['performance_score'].values

X_train, X_test, yc_train, yc_test = train_test_split(X, y_class, test_size=0.2, random_state=42)
_, _, yr_train, yr_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)

# 5. Train & Evaluate 5 Machine Learning Models
models = {
    'Decision Tree':         DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc', StandardScaler()), ('lr', LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc', StandardScaler()), ('pf', PolynomialFeatures(2, include_bias=False)), ('lr', LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc', StandardScaler()), ('lg', LogisticRegression(max_iter=500))])
}

results = {}
print("\\n=== Model Performance Comparison ===")
for name, model in models.items():
    if name in ['Linear Regression', 'Polynomial Regression']:
        model.fit(X_train, yr_train)
        score = r2_score(yr_test, model.predict(X_test))
        results[name] = ('R2 Score', round(score, 4))
    else:
        model.fit(X_train, yc_train)
        score = accuracy_score(yc_test, model.predict(X_test))
        results[name] = ('Accuracy', round(score, 4))
    print(f"{name:25s} | {results[name][0]}: {results[name][1]}")

# 6. Select Best Performing Model
best_name = max(results, key=lambda k: results[k][1])
print(f"\\n🏆 Best Model Selected: {best_name} with score {results[best_name][1]}")

# 7. Save Model & Encoders
os.makedirs('../models', exist_ok=True)
joblib.dump(models[best_name], '../models/model_1.pkl')
joblib.dump(le, '../models/label_encoder_1.pkl')
joblib.dump(results, '../models/results_1.pkl')
print("Model saved to ../models/model_1.pkl")
"""
    },
    {
        "filename": "notebooks/2_career_match_module.ipynb",
        "title": "Module 2: Career Match & Recommendation System",
        "csv_path": "data/career_database.csv",
        "desc": "Loads candidate multidimensional skill vectors from `data/career_database.csv`, compares 5 ML models, and outputs career alignment scores across tech specializations.",
        "code": """# 1. Import Libraries
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib

# 2. Load Dataset from CSV Database
csv_path = '../data/career_database.csv' if os.path.exists('../data/career_database.csv') else 'data/career_database.csv'
df = pd.read_csv(csv_path)
print("Career Match Dataset Loaded. Shape:", df.shape)
display(df.head())

# 3. Features & Target
feature_cols = ['math','coding','communication','creativity','problem_solving','aptitude','leadership']
X = df[feature_cols].values
le = LabelEncoder()
y = le.fit_transform(df['recommended_career'].values)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train 5 ML Models
models = {
    'Decision Tree':         DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=150, random_state=42),
    'Linear Regression':     Pipeline([('sc', StandardScaler()), ('lr', LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc', StandardScaler()), ('pf', PolynomialFeatures(2, include_bias=False)), ('lr', LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc', StandardScaler()), ('lg', LogisticRegression(multi_class='ovr', max_iter=1000))])
}

results = {}
print("\\n=== Model Comparison ===")
for name, model in models.items():
    if name in ['Linear Regression', 'Polynomial Regression']:
        model.fit(X_train, y_train.astype(float))
        preds = np.round(model.predict(X_test)).astype(int).clip(0, len(le.classes_)-1)
        score = accuracy_score(y_test, preds)
        results[name] = ('Accuracy', round(score, 4))
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        score = accuracy_score(y_test, preds)
        results[name] = ('Accuracy', round(score, 4))
    print(f"{name:25s} | {results[name][0]}: {results[name][1]}")

best_name = max(results, key=lambda k: results[k][1])
print(f"\\n🏆 Best Model: {best_name} ({results[best_name][1]})")

# 5. Save Model
os.makedirs('../models', exist_ok=True)
joblib.dump(models[best_name], '../models/model_2.pkl')
joblib.dump(le, '../models/label_encoder_2.pkl')
joblib.dump(results, '../models/results_2.pkl')
print("Model saved to ../models/model_2.pkl")
"""
    },
    {
        "filename": "notebooks/3_resume_module.ipynb",
        "title": "Module 3: Resume Skill Gap & ATS Scoring",
        "csv_path": "data/resume_database.csv",
        "desc": "Analyzes candidate resume skill matrices from `data/resume_database.csv`, determines learned vs missing skills, and predicts ATS match scores with 5 ML models.",
        "code": """# 1. Import Libraries
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score
import joblib

# 2. Load Dataset from CSV Database
csv_path = '../data/resume_database.csv' if os.path.exists('../data/resume_database.csv') else 'data/resume_database.csv'
df = pd.read_csv(csv_path)
print("Resume Dataset Loaded. Shape:", df.shape)
display(df.head())

ALL_SKILLS = [
    'Python','Java','JavaScript','C++','SQL','HTML/CSS',
    'Machine Learning','Deep Learning','Data Analysis',
    'React','Node.js','Django','Flask','Git','Docker',
    'Kubernetes','AWS','Azure','Linux','Networking',
    'Cybersecurity','UI/UX Design','Figma','Communication',
    'Leadership','Problem Solving','Agile/Scrum'
]

X = df[ALL_SKILLS].values
le = LabelEncoder()
y_class = le.fit_transform(df['ats_grade'].values)
y_reg = df['ats_score'].values

X_train, X_test, yc_train, yc_test = train_test_split(X, y_class, test_size=0.2, random_state=42)
_, _, yr_train, yr_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)

# 3. Train 5 Models
models = {
    'Decision Tree':         DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest':         RandomForestClassifier(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc', StandardScaler()), ('lr', LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc', StandardScaler()), ('pf', PolynomialFeatures(2, include_bias=False)), ('lr', LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc', StandardScaler()), ('lg', LogisticRegression(max_iter=500))])
}

results = {}
for name, model in models.items():
    if name in ['Linear Regression', 'Polynomial Regression']:
        model.fit(X_train, yr_train)
        score = r2_score(yr_test, model.predict(X_test))
        results[name] = ('R2 Score', round(score, 4))
    else:
        model.fit(X_train, yc_train)
        score = accuracy_score(yc_test, model.predict(X_test))
        results[name] = ('Accuracy', round(score, 4))
    print(f"{name:25s} | {results[name][0]}: {results[name][1]}")

best_name = max(results, key=lambda k: results[k][1])
print(f"\\n🏆 Best Model: {best_name}")

os.makedirs('../models', exist_ok=True)
joblib.dump(models[best_name], '../models/model_3.pkl')
joblib.dump(le, '../models/label_encoder_3.pkl')
joblib.dump(ALL_SKILLS, '../models/all_skills.pkl')
joblib.dump(results, '../models/results_3.pkl')
print("Model saved to ../models/model_3.pkl")
"""
    },
    {
        "filename": "notebooks/4_roadmap_module.ipynb",
        "title": "Module 4: Dynamic Learning Roadmap Level Predictor",
        "csv_path": "data/roadmap_database.csv",
        "desc": "Predicts personalized curriculum pace and stage complexity from `data/roadmap_database.csv` using 5 comparative ML architectures.",
        "code": """# 1. Import Libraries
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score
import joblib

# 2. Load Dataset from CSV Database
csv_path = '../data/roadmap_database.csv' if os.path.exists('../data/roadmap_database.csv') else 'data/roadmap_database.csv'
df = pd.read_csv(csv_path)
print("Roadmap Dataset Loaded. Shape:", df.shape)
display(df.head())

feature_cols = ['skills_known_count','assessment_score','career_fit_score','coding_level','months_free']
X = df[feature_cols].values
y = df['roadmap_complexity_level'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
y_train_b, y_test_b = (y_train > 3.0).astype(int), (y_test > 3.0).astype(int)

# 3. Train 5 Models
models = {
    'Decision Tree':         DecisionTreeRegressor(max_depth=6, random_state=42),
    'Random Forest':         RandomForestRegressor(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc', StandardScaler()), ('lr', LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc', StandardScaler()), ('pf', PolynomialFeatures(2, include_bias=False)), ('lr', LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc', StandardScaler()), ('lg', LogisticRegression(max_iter=500))])
}

results = {}
for name, model in models.items():
    if name == 'Logistic Regression':
        model.fit(X_train, y_train_b)
        score = accuracy_score(y_test_b, model.predict(X_test))
        results[name] = ('Accuracy', round(score, 4))
    else:
        model.fit(X_train, y_train)
        score = r2_score(y_test, model.predict(X_test))
        results[name] = ('R2 Score', round(score, 4))
    print(f"{name:25s} | {results[name][0]}: {results[name][1]}")

best_name = max(results, key=lambda k: results[k][1])
print(f"\\n🏆 Best Model: {best_name}")

os.makedirs('../models', exist_ok=True)
joblib.dump(models[best_name], '../models/model_4.pkl')
joblib.dump(results, '../models/results_4.pkl')
print("Model saved to ../models/model_4.pkl")
"""
    },
    {
        "filename": "notebooks/5_skill_graph_module.ipynb",
        "title": "Module 5: Skill Graph Centrality & Node Connectivity Model",
        "csv_path": "data/skillgraph_database.csv",
        "desc": "Evaluates full graph connectivity and next-skill progression using `data/skillgraph_database.csv` across 5 ML regressors & classifiers.",
        "code": """# 1. Import Libraries
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, r2_score
import joblib

# 2. Load Dataset from CSV Database
csv_path = '../data/skillgraph_database.csv' if os.path.exists('../data/skillgraph_database.csv') else 'data/skillgraph_database.csv'
df = pd.read_csv(csv_path)
print("Skill Graph Dataset Loaded. Shape:", df.shape)
display(df.head())

ALL_SKILLS = [
    'Python','Java','JavaScript','C++','SQL','HTML/CSS',
    'Machine Learning','Deep Learning','Data Analysis',
    'React','Node.js','Django','Flask','Git','Docker',
    'Kubernetes','AWS','Azure','Linux','Networking',
    'Cybersecurity','UI/UX Design','Figma','Communication',
    'Leadership','Problem Solving','Agile/Scrum'
]

features = ALL_SKILLS + ['assessment_percent','career_category_idx','resume_score']
X = df[features].values
y_reg = df['skill_connectivity_score'].values
y_class = (y_reg >= 60.0).astype(int)

X_train, X_test, yr_train, yr_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
_, _, yc_train, yc_test = train_test_split(X, y_class, test_size=0.2, random_state=42)

# 3. Train 5 ML Models
models = {
    'Decision Tree':         DecisionTreeRegressor(max_depth=6, random_state=42),
    'Random Forest':         RandomForestRegressor(n_estimators=100, random_state=42),
    'Linear Regression':     Pipeline([('sc', StandardScaler()), ('lr', LinearRegression())]),
    'Polynomial Regression': Pipeline([('sc', StandardScaler()), ('pf', PolynomialFeatures(2, include_bias=False)), ('lr', LinearRegression())]),
    'Logistic Regression':   Pipeline([('sc', StandardScaler()), ('lg', LogisticRegression(max_iter=500))])
}

results = {}
for name, model in models.items():
    if name == 'Logistic Regression':
        model.fit(X_train, yc_train)
        score = accuracy_score(yc_test, model.predict(X_test))
        results[name] = ('Accuracy', round(score, 4))
    else:
        model.fit(X_train, yr_train)
        score = r2_score(yr_test, model.predict(X_test))
        results[name] = ('R2 Score', round(score, 4))
    print(f"{name:25s} | {results[name][0]}: {results[name][1]}")

best_name = max(results, key=lambda k: results[k][1])
print(f"\\n🏆 Best Model: {best_name}")

os.makedirs('../models', exist_ok=True)
joblib.dump(models[best_name], '../models/model_5.pkl')
joblib.dump(results, '../models/results_5.pkl')
print("Model saved to ../models/model_5.pkl")
"""
    }
]

for item in notebook_defs:
    nb = nbf.v4.new_notebook()
    nb['cells'] = [
        nbf.v4.new_markdown_cell(f"# {item['title']}\n\n**Dataset Source**: `{item['csv_path']}`\n\n{item['desc']}"),
        nbf.v4.new_code_cell(item['code'])
    ]
    with open(item['filename'], 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Generated notebook: {item['filename']}")

print("\nAll 5 Jupyter Notebooks created successfully with CSV dataset loading!")
