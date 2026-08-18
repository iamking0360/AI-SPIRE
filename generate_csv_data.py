import os
import numpy as np
import pandas as pd

os.makedirs('data', exist_ok=True)
np.random.seed(42)

# ==============================================================================
# 1. Assessment Database (data/assessment_database.csv)
# ==============================================================================
n_assess = 1000
math_score      = np.random.randint(35, 100, n_assess)
science_score   = np.random.randint(35, 100, n_assess)
english_score   = np.random.randint(35, 100, n_assess)
aptitude_score  = np.random.randint(30, 100, n_assess)
coding_score    = np.random.randint(20, 100, n_assess)
communication   = np.random.randint(35, 100, n_assess)
problem_solving = np.random.randint(25, 100, n_assess)
creativity      = np.random.randint(25, 100, n_assess)

perf_raw = (
    0.20 * math_score +
    0.15 * science_score +
    0.10 * english_score +
    0.20 * aptitude_score +
    0.15 * coding_score +
    0.10 * communication +
    0.05 * problem_solving +
    0.05 * creativity
) + np.random.randn(n_assess) * 2.5
performance_score = np.round(np.clip(perf_raw, 0, 100), 2)

def calc_grade(s):
    if s >= 85: return 'A'
    elif s >= 70: return 'B'
    elif s >= 55: return 'C'
    elif s >= 40: return 'D'
    else: return 'F'

grades = [calc_grade(s) for s in performance_score]

df_assess = pd.DataFrame({
    'student_id': [f"STU_{1000+i}" for i in range(n_assess)],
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
df_assess.to_csv('data/assessment_database.csv', index=False)
print("Saved data/assessment_database.csv with shape:", df_assess.shape)


# ==============================================================================
# 2. Career Match Database (data/career_database.csv)
# ==============================================================================
n_career = 1200
CAREERS = {
    'Software Engineer':     {'coding': 0.40, 'math': 0.25, 'problem_solving': 0.20, 'communication': 0.10, 'creativity': 0.05},
    'Data Scientist':        {'math': 0.35,   'coding': 0.30, 'problem_solving': 0.20, 'creativity': 0.10, 'communication': 0.05},
    'UI/UX Designer':        {'creativity': 0.45,'communication': 0.25, 'problem_solving': 0.15, 'math': 0.10, 'coding': 0.05},
    'Cybersecurity Analyst': {'problem_solving': 0.35, 'coding': 0.30, 'math': 0.20, 'communication': 0.10, 'creativity': 0.05},
    'Product Manager':       {'communication': 0.40, 'problem_solving': 0.30, 'creativity': 0.15, 'math': 0.10, 'coding': 0.05},
}

m_c   = np.random.randint(25, 100, n_career)
cod_c = np.random.randint(20, 100, n_career)
com_c = np.random.randint(25, 100, n_career)
cr_c  = np.random.randint(25, 100, n_career)
ps_c  = np.random.randint(25, 100, n_career)
apt_c = np.random.randint(30, 100, n_career)
lead_c= np.random.randint(20, 100, n_career)

def pick_best_career(m, c, co, cr, ps):
    scores = {}
    for car, weights in CAREERS.items():
        score = (
            weights['math'] * m +
            weights['coding'] * c +
            weights['communication'] * co +
            weights['creativity'] * cr +
            weights['problem_solving'] * ps
        )
        scores[car] = score
    return max(scores, key=scores.get)

best_careers = [pick_best_career(m_c[i], cod_c[i], com_c[i], cr_c[i], ps_c[i]) for i in range(n_career)]

df_career = pd.DataFrame({
    'profile_id': [f"PRF_{2000+i}" for i in range(n_career)],
    'math': m_c,
    'coding': cod_c,
    'communication': com_c,
    'creativity': cr_c,
    'problem_solving': ps_c,
    'aptitude': apt_c,
    'leadership': lead_c,
    'recommended_career': best_careers
})
df_career.to_csv('data/career_database.csv', index=False)
print("Saved data/career_database.csv with shape:", df_career.shape)


# ==============================================================================
# 3. Resume Database (data/resume_database.csv)
# ==============================================================================
ALL_SKILLS = [
    'Python', 'Java', 'JavaScript', 'C++', 'SQL', 'HTML/CSS',
    'Machine Learning', 'Deep Learning', 'Data Analysis',
    'React', 'Node.js', 'Django', 'Flask', 'Git', 'Docker',
    'Kubernetes', 'AWS', 'Azure', 'Linux', 'Networking',
    'Cybersecurity', 'UI/UX Design', 'Figma', 'Communication',
    'Leadership', 'Problem Solving', 'Agile/Scrum'
]

n_resume = 1000
skill_matrix = np.random.randint(0, 2, (n_resume, len(ALL_SKILLS)))
experience_yrs = np.random.choice([0, 1, 2, 3, 4, 5], n_resume, p=[0.4, 0.25, 0.15, 0.1, 0.06, 0.04])
projects_count = np.random.randint(1, 8, n_resume)

total_known = skill_matrix.sum(axis=1)
ats_score_raw = (total_known / len(ALL_SKILLS) * 80) + (experience_yrs * 2.5) + (projects_count * 1.5) + np.random.randn(n_resume)*3
ats_score = np.round(np.clip(ats_score_raw, 10, 100), 2)

def ats_grade_calc(s):
    if s >= 80: return 'A'
    elif s >= 65: return 'B'
    elif s >= 50: return 'C'
    elif s >= 35: return 'D'
    else: return 'F'

ats_grades = [ats_grade_calc(s) for s in ats_score]

df_resume = pd.DataFrame(skill_matrix, columns=ALL_SKILLS)
df_resume.insert(0, 'resume_id', [f"RES_{3000+i}" for i in range(n_resume)])
df_resume['experience_years'] = experience_yrs
df_resume['projects_count'] = projects_count
df_resume['total_skills_count'] = total_known
df_resume['ats_score'] = ats_score
df_resume['ats_grade'] = ats_grades

df_resume.to_csv('data/resume_database.csv', index=False)
print("Saved data/resume_database.csv with shape:", df_resume.shape)


# ==============================================================================
# 4. Roadmap Database (data/roadmap_database.csv)
# ==============================================================================
n_roadmap = 1000
skills_known_r   = np.random.randint(1, 16, n_roadmap)
assessment_pct_r = np.random.randint(35, 100, n_roadmap)
career_fit_r     = np.random.randint(45, 100, n_roadmap)
coding_level_r   = np.random.randint(1, 5, n_roadmap) # 1=Beginner, 4=Expert
months_free_r    = np.random.randint(1, 13, n_roadmap)

complexity_raw = (
    0.30 * coding_level_r +
    0.25 * (assessment_pct_r / 100 * 5) +
    0.20 * (career_fit_r / 100 * 5) +
    0.15 * (skills_known_r / 15 * 5) +
    0.10 * (months_free_r / 12 * 5)
) + np.random.randn(n_roadmap) * 0.25
complexity_score = np.round(np.clip(complexity_raw, 1.0, 5.0), 2)

df_roadmap = pd.DataFrame({
    'roadmap_id': [f"RDM_{4000+i}" for i in range(n_roadmap)],
    'skills_known_count': skills_known_r,
    'assessment_score': assessment_pct_r,
    'career_fit_score': career_fit_r,
    'coding_level': coding_level_r,
    'months_free': months_free_r,
    'roadmap_complexity_level': complexity_score
})
df_roadmap.to_csv('data/roadmap_database.csv', index=False)
print("Saved data/roadmap_database.csv with shape:", df_roadmap.shape)


# ==============================================================================
# 5. Skill Graph Database (data/skillgraph_database.csv & data/skills_metadata.csv)
# ==============================================================================
SKILLS_METADATA = [
    {"name": "Python", "category": "Languages", "level": "Core", "icon": "🐍", "description": "General-purpose programming & AI standard"},
    {"name": "Java", "category": "Languages", "level": "Enterprise", "icon": "☕", "description": "OOP enterprise software development"},
    {"name": "JavaScript", "category": "Languages", "level": "Core", "icon": "🌐", "description": "Web client & runtime scripting"},
    {"name": "C++", "category": "Languages", "level": "Systems", "icon": "⚡", "description": "High performance low-level computation"},
    {"name": "SQL", "category": "Data & DB", "level": "Core", "icon": "🗄️", "description": "Relational data querying & architecture"},
    {"name": "HTML/CSS", "category": "Frontend", "level": "Core", "icon": "🎨", "description": "Visual semantics & responsive layouts"},
    {"name": "Machine Learning", "category": "AI / ML", "level": "Advanced", "icon": "🤖", "description": "Statistical modeling & pattern detection"},
    {"name": "Deep Learning", "category": "AI / ML", "level": "Expert", "icon": "🧠", "description": "Neural networks & representation learning"},
    {"name": "Data Analysis", "category": "AI / ML", "level": "Core", "icon": "📈", "description": "Pandas, statistics, exploratory analytics"},
    {"name": "React", "category": "Frontend", "level": "Advanced", "icon": "⚛️", "description": "Component-based modern web interfaces"},
    {"name": "Node.js", "category": "Backend", "level": "Advanced", "icon": "🟢", "description": "Async server-side JavaScript runtime"},
    {"name": "Django", "category": "Backend", "level": "Advanced", "icon": "🎯", "description": "Full-stack Python web framework"},
    {"name": "Flask", "category": "Backend", "level": "Core", "icon": "🧪", "description": "Micro web framework & API service"},
    {"name": "Git", "category": "DevOps", "level": "Core", "icon": "🌿", "description": "Distributed version control & collaboration"},
    {"name": "Docker", "category": "DevOps", "level": "Advanced", "icon": "🐳", "description": "Containerization & reproducible environments"},
    {"name": "Kubernetes", "category": "DevOps", "level": "Expert", "icon": "☸️", "description": "Container orchestration & cluster scaling"},
    {"name": "AWS", "category": "Cloud", "level": "Advanced", "icon": "☁️", "description": "Amazon Web Services cloud architecture"},
    {"name": "Azure", "category": "Cloud", "level": "Advanced", "icon": "⛅", "description": "Microsoft cloud enterprise solutions"},
    {"name": "Linux", "category": "Systems", "level": "Core", "icon": "🐧", "description": "Server OS, CLI & kernel foundations"},
    {"name": "Networking", "category": "Systems", "level": "Core", "icon": "📡", "description": "TCP/IP, HTTP, routing & protocols"},
    {"name": "Cybersecurity", "category": "Security", "level": "Expert", "icon": "🛡️", "description": "Threat defense, crypto & pentesting"},
    {"name": "UI/UX Design", "category": "Design", "level": "Core", "icon": "📐", "description": "Design thinking, user journey & UX wireframes"},
    {"name": "Figma", "category": "Design", "level": "Core", "icon": "✨", "description": "Collaborative prototyping & vector design"},
    {"name": "Communication", "category": "Soft Skills", "level": "Core", "icon": "💬", "description": "Stakeholder clarity & presentation"},
    {"name": "Leadership", "category": "Soft Skills", "level": "Advanced", "icon": "👑", "description": "Team management & strategic vision"},
    {"name": "Problem Solving", "category": "Soft Skills", "level": "Core", "icon": "🧩", "description": "Algorithmic thinking & root-cause analysis"},
    {"name": "Agile/Scrum", "category": "Soft Skills", "level": "Core", "icon": "🔄", "description": "Iterative delivery sprints & backlog tracking"}
]
df_meta = pd.DataFrame(SKILLS_METADATA)
df_meta.to_csv('data/skills_metadata.csv', index=False)
print("Saved data/skills_metadata.csv with", len(df_meta), "skills.")

n_sg = 1000
sg_matrix = np.random.randint(0, 2, (n_sg, len(ALL_SKILLS)))
assess_input = np.random.randint(35, 100, n_sg)
career_input = np.random.randint(0, 5, n_sg)
resume_input = np.random.randint(30, 100, n_sg)

sg_score_raw = (
    0.40 * (sg_matrix.sum(axis=1) / len(ALL_SKILLS) * 100) +
    0.25 * assess_input +
    0.20 * resume_input +
    np.random.randn(n_sg) * 2.5
)
sg_score = np.round(np.clip(sg_score_raw, 0, 100), 2)

df_sg = pd.DataFrame(sg_matrix, columns=ALL_SKILLS)
df_sg.insert(0, 'graph_profile_id', [f"SGP_{5000+i}" for i in range(n_sg)])
df_sg['assessment_percent'] = assess_input
df_sg['career_category_idx'] = career_input
df_sg['resume_score'] = resume_input
df_sg['skill_connectivity_score'] = sg_score
df_sg.to_csv('data/skillgraph_database.csv', index=False)
print("Saved data/skillgraph_database.csv with shape:", df_sg.shape)

print("\nAll 5 CSV databases generated successfully in ./data/ folder!")
