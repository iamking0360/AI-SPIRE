from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import os
import json
import numpy as np
import pandas as pd

app = Flask(__name__)
app.config['SECRET_KEY'] = 'aispire_super_secret_2026'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///aispire.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
app.jinja_env.globals['enumerate'] = enumerate

# ─── Database Models ──────────────────────────────────────────────

class User(UserMixin, db.Model):
    id       = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)
    results  = db.relationship('UserResult', backref='user', lazy=True)

class UserResult(db.Model):
    id            = db.Column(db.Integer, primary_key=True)
    user_id       = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    module        = db.Column(db.String(50))
    result_json   = db.Column(db.Text)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

with app.app_context():
    db.create_all()

# ─── Load ML Artifacts & CSV Database ─────────────────────────────

def safe_load(path, default=None):
    try:
        return joblib.load(path) if os.path.exists(path) else default
    except:
        return default

model1  = safe_load('models/model_1.pkl')
le1     = safe_load('models/label_encoder_1.pkl')
res1    = safe_load('models/results_1.pkl', {})

model2  = safe_load('models/model_2.pkl')
le2     = safe_load('models/label_encoder_2.pkl')
career_weights = safe_load('models/career_weights.pkl', {})
res2    = safe_load('models/results_2.pkl', {})

model3  = safe_load('models/model_3.pkl')
le3     = safe_load('models/label_encoder_3.pkl')
all_skills   = safe_load('models/all_skills.pkl', [])
career_skills= safe_load('models/career_skills.pkl', {})
res3    = safe_load('models/results_3.pkl', {})

model4  = safe_load('models/model_4.pkl')
roadmap_phases = safe_load('models/roadmap_phases.pkl', {})
res4    = safe_load('models/results_4.pkl', {})

model5       = safe_load('models/model_5.pkl')
all_skills5  = safe_load('models/all_skills_5.pkl', [])
skill_edges  = safe_load('models/skill_edges.pkl', {})
res5         = safe_load('models/results_5.pkl', {})

# Load skills metadata from CSV
skills_meta_df = pd.DataFrame()
if os.path.exists('data/skills_metadata.csv'):
    try:
        skills_meta_df = pd.read_csv('data/skills_metadata.csv')
    except Exception as e:
        print("Could not read skills_metadata.csv:", e)

# ─── Helpers ──────────────────────────────────────────────────────

def save_result(module_name, data):
    if current_user.is_authenticated:
        existing = UserResult.query.filter_by(user_id=current_user.id, module=module_name).first()
        if existing:
            existing.result_json = json.dumps(data)
        else:
            r = UserResult(user_id=current_user.id, module=module_name, result_json=json.dumps(data))
            db.session.add(r)
        db.session.commit()

def get_result(module_name):
    if current_user.is_authenticated:
        r = UserResult.query.filter_by(user_id=current_user.id, module=module_name).first()
        if r:
            return json.loads(r.result_json)
    return None

# ─── Routes ───────────────────────────────────────────────────────

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user, remember=True)
            return redirect(url_for('home'))
        flash('Invalid username or password.')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        if not username or not password:
            flash('Username and password are required.')
            return redirect(url_for('register'))
        if User.query.filter_by(username=username).first():
            flash('Username already taken.')
            return redirect(url_for('register'))
        hashed = generate_password_hash(password)
        db.session.add(User(username=username, password=hashed))
        db.session.commit()
        user = User.query.filter_by(username=username).first()
        login_user(user)
        return redirect(url_for('home'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

# ── Module 1: Assessment (Predicts from CSV Trained Model) ────────
@app.route('/assessment', methods=['GET', 'POST'])
@login_required
def assessment():
    result = get_result('assessment')
    if request.method == 'POST':
        fields = ['math_score','science_score','english_score','aptitude_score',
                  'coding_score','communication','problem_solving','creativity']
        scores = {f: float(request.form.get(f, 0)) for f in fields}
        X = np.array([[scores[f] for f in fields]])

        grade, perf = None, None
        if model1:
            try:
                pred = model1.predict(X)
                # Check if regressor or classifier
                if isinstance(pred[0], (float, np.floating)):
                    perf = round(float(pred[0]), 1)
                    if perf >= 85: grade = 'A'
                    elif perf >= 70: grade = 'B'
                    elif perf >= 55: grade = 'C'
                    elif perf >= 40: grade = 'D'
                    else: grade = 'F'
                elif le1:
                    grade = le1.inverse_transform([int(round(float(pred[0])))])[0]
                    perf = round(sum(scores.values()) / len(scores), 1)
                else:
                    grade = str(pred[0])
                    perf = round(sum(scores.values()) / len(scores), 1)
            except Exception as ex:
                print("Model 1 pred error:", ex)
                perf = round(sum(scores.values()) / len(scores), 1)
                grade = 'B'
        else:
            perf = round(sum(scores.values()) / len(scores), 1)
            grade = 'B'

        perf = max(0, min(100, perf))
        strengths  = [k for k, v in scores.items() if v >= 75]
        weaknesses = [k for k, v in scores.items() if v < 55]

        result = {
            'scores': scores,
            'grade': grade or 'B',
            'performance': perf,
            'strengths': strengths,
            'weaknesses': weaknesses,
            'model_results': res1
        }
        save_result('assessment', result)
    return render_template('assessment.html', result=result)

# ── Module 2: Career Match (Predicts from CSV Trained Model) ───────
@app.route('/career-match', methods=['GET', 'POST'])
@login_required
def career_match():
    result = get_result('career_match')
    assessment_data = get_result('assessment')
    if request.method == 'POST':
        math    = float(request.form.get('math', 0))
        coding  = float(request.form.get('coding', 0))
        comm    = float(request.form.get('communication', 0))
        creat   = float(request.form.get('creativity', 0))
        ps      = float(request.form.get('problem_solving', 0))
        apt     = float(request.form.get('aptitude', 0))
        lead    = float(request.form.get('leadership', 0))
        X = np.array([[math, coding, comm, creat, ps, apt, lead]])

        best_career = 'Software Engineer'
        if model2 and le2:
            try:
                pred = model2.predict(X)
                pred_idx = int(round(float(pred[0])))
                best_career = le2.inverse_transform([pred_idx])[0]
            except:
                best_career = str(pred[0]) if 'pred' in locals() else 'Software Engineer'

        # Score all careers
        user_vals = {'math': math, 'coding': coding, 'communication': comm,
                     'creativity': creat, 'problem_solving': ps}
        career_scores = {}
        for career, weights in career_weights.items():
            s = sum(weights.get(k, 0) * user_vals.get(k, 0) for k in weights)
            career_scores[career] = round(s, 1)

        result = {
            'best_career': best_career,
            'input': {'math': math, 'coding': coding, 'communication': comm,
                      'creativity': creat, 'problem_solving': ps, 'aptitude': apt, 'leadership': lead},
            'career_scores': career_scores,
            'model_results': res2
        }
        save_result('career_match', result)
    return render_template('career_match.html', result=result, assessment_data=assessment_data)

# ── Module 3: Resume (Predicts from CSV Trained Model) ─────────────
@app.route('/resume', methods=['GET', 'POST'])
@login_required
def resume():
    result = get_result('resume')
    career_data = get_result('career_match')
    if request.method == 'POST':
        selected_skills = request.form.getlist('skills')
        skills_known_set = set(selected_skills)

        best_career = career_data['best_career'] if career_data else 'Software Engineer'
        required    = set(career_skills.get(best_career, []))
        learned     = skills_known_set & required
        not_learned = required - skills_known_set
        extra       = skills_known_set - required

        # Build feature vector
        X = np.array([[1 if s in skills_known_set else 0 for s in all_skills]])
        ats_score = round(len(learned) / max(len(required), 1) * 100, 1) if required else 0
        if model3:
            try:
                p = model3.predict(X)[0]
                if isinstance(p, (float, np.floating)):
                    ats_score = round(float(p), 1)
            except:
                pass

        ats_score = max(5, min(100, ats_score))
        ats_grade = 'A' if ats_score >= 80 else 'B' if ats_score >= 65 else 'C' if ats_score >= 50 else 'D'

        result = {
            'selected_skills': selected_skills,
            'best_career': best_career,
            'required_skills': list(required),
            'learned_skills': list(learned),
            'not_learned_skills': list(not_learned),
            'extra_skills': list(extra),
            'ats_score': ats_score,
            'ats_grade': ats_grade,
            'all_skills': all_skills,
            'model_results': res3
        }
        save_result('resume', result)
    return render_template('resume.html', result=result, all_skills=all_skills,
                           career_data=career_data)

# ── Module 4: Roadmap (Predicts from CSV Trained Model) ────────────
@app.route('/roadmap', methods=['GET', 'POST'])
@login_required
def roadmap():
    result = get_result('roadmap')
    resume_data  = get_result('resume')
    career_data  = get_result('career_match')
    assessment_data = get_result('assessment')
    if request.method == 'POST' or (not result and resume_data and career_data and assessment_data):
        if resume_data and career_data and assessment_data:
            skills_known    = len(resume_data.get('learned_skills', []))
            assessment_score= assessment_data.get('performance', 60)
            career_fit_score= max(career_data.get('career_scores', {}).values(), default=60)
            coding_level    = min(max(int(assessment_data.get('scores', {}).get('coding_score', 50) // 25), 1), 4)
            months_free     = int(request.form.get('months_free', 6))

            X = np.array([[skills_known, assessment_score, career_fit_score, coding_level, months_free]])
            level = 3.0
            if model4:
                try:
                    level = float(model4.predict(X)[0])
                    level = max(1, min(5, level))
                except:
                    pass

            best_career = career_data.get('best_career', 'Software Engineer')
            phases = roadmap_phases.get(best_career, [])

            # Split phases based on level
            beginner_end = max(1, int(len(phases) * 0.35))
            inter_end    = max(beginner_end+1, int(len(phases) * 0.65))
            beginner = phases[:beginner_end]
            inter    = phases[beginner_end:inter_end]
            advanced = phases[inter_end:]

            not_learned = resume_data.get('not_learned_skills', [])
            priority_skills = not_learned[:5]

            result = {
                'best_career': best_career,
                'roadmap_level': round(level, 2),
                'phases': {'Beginner': beginner, 'Intermediate': inter, 'Advanced': advanced},
                'priority_skills': priority_skills,
                'months_free': months_free,
                'model_results': res4
            }
            save_result('roadmap', result)
    return render_template('roadmap.html', result=result, resume_data=resume_data,
                           career_data=career_data)

# ── Module 5: Professional Interactive Skill Graph ─────────────────
@app.route('/skill-graph')
@login_required
def skill_graph():
    resume_data   = get_result('resume')
    assessment_data = get_result('assessment')
    career_data   = get_result('career_match')

    selected = set(resume_data.get('selected_skills', [])) if resume_data else set()
    best_career = career_data.get('best_career', 'Software Engineer') if career_data else 'Software Engineer'
    target_career_required = set(career_skills.get(best_career, []))

    # Convert metadata dataframe into quick lookup
    meta_dict = {}
    if not skills_meta_df.empty:
        for _, row in skills_meta_df.iterrows():
            meta_dict[row['name']] = {
                'category': row.get('category', 'Core CS'),
                'level': row.get('level', 'Core'),
                'icon': row.get('icon', '💡'),
                'description': row.get('description', '')
            }

    # Category Colors Palette (Enterprise design)
    CATEGORY_COLORS = {
        'Languages':   {'bg': '#e0f2fe', 'border': '#0284c7', 'highlight': '#38bdf8', 'color': '#0369a1'},
        'Frontend':    {'bg': '#fef3c7', 'border': '#d97706', 'highlight': '#fbbf24', 'color': '#b45309'},
        'Backend':     {'bg': '#dcfce7', 'border': '#16a34a', 'highlight': '#4ade80', 'color': '#15803d'},
        'AI / ML':     {'bg': '#f3e8ff', 'border': '#9333ea', 'highlight': '#c084fc', 'color': '#7e22ce'},
        'Data & DB':   {'bg': '#ffedd5', 'border': '#ea580c', 'highlight': '#fb923c', 'color': '#c2410c'},
        'DevOps':      {'bg': '#ccfbf1', 'border': '#0d9488', 'highlight': '#2dd4bf', 'color': '#0f766e'},
        'Cloud':       {'bg': '#e0e7ff', 'border': '#4f46e5', 'highlight': '#818cf8', 'color': '#4338ca'},
        'Systems':     {'bg': '#f1f5f9', 'border': '#475569', 'highlight': '#94a3b8', 'color': '#334155'},
        'Security':    {'bg': '#fee2e2', 'border': '#dc2626', 'highlight': '#f87171', 'color': '#b91c1c'},
        'Design':      {'bg': '#fce7f3', 'border': '#db2777', 'highlight': '#f472b6', 'color': '#be185d'},
        'Soft Skills': {'bg': '#fae8ff', 'border': '#a21caf', 'highlight': '#e879f9', 'color': '#86198f'}
    }

    # Calculate Model 5 Connectivity Score
    skill_vec = [1 if s in selected else 0 for s in all_skills5]
    assessment_pct = assessment_data.get('performance', 60) if assessment_data else 60
    career_idx = 0
    resume_score = resume_data.get('ats_score', 50) if resume_data else 50
    X = np.array([skill_vec + [assessment_pct, career_idx, resume_score]])

    graph_score = 50.0
    if model5:
        try:
            p5 = model5.predict(X)[0]
            if isinstance(p5, (float, np.floating)):
                graph_score = float(p5)
            elif p5 == 1:
                graph_score = 85.0
            else:
                graph_score = 45.0
            graph_score = max(10, min(100, graph_score))
        except Exception as e:
            print("Model 5 error:", e)

    # Build rich nodes list for Vis.js & Inspector
    nodes = []
    edges = []
    edge_set = set()

    for i, skill in enumerate(all_skills5):
        m = meta_dict.get(skill, {'category': 'General', 'level': 'Core', 'icon': '💡', 'description': 'Key technology skill'})
        cat = m['category']
        palette = CATEGORY_COLORS.get(cat, {'bg': '#f8fafc', 'border': '#64748b', 'highlight': '#94a3b8', 'color': '#334155'})

        is_known = skill in selected
        is_required = skill in target_career_required

        # Status badge
        if is_known:
            status = 'Mastered'
            badge_color = '#16a34a'
            node_bg = '#dcfce7'
            node_border = '#16a34a'
        elif is_required:
            status = 'Priority Gap'
            badge_color = '#dc2626'
            node_bg = '#fee2e2'
            node_border = '#dc2626'
        else:
            status = 'Available'
            badge_color = '#64748b'
            node_bg = palette['bg']
            node_border = palette['border']

        prereqs = [k for k, targets in skill_edges.items() if skill in targets]
        unlocks = skill_edges.get(skill, [])

        nodes.append({
            'id': skill,
            'label': f"{m['icon']} {skill}",
            'title': f"<b>{skill}</b> ({cat})<br>Status: {status}<br>Level: {m['level']}<br>{m['description']}",
            'category': cat,
            'level': m['level'],
            'icon': m['icon'],
            'description': m['description'],
            'status': status,
            'is_known': is_known,
            'is_required': is_required,
            'prerequisites': prereqs,
            'unlocks': unlocks,
            'color': {
                'background': node_bg,
                'border': node_border,
                'highlight': {
                    'background': palette['highlight'],
                    'border': '#0f172a'
                }
            },
            'shape': 'box',
            'margin': 12,
            'font': {'size': 13, 'face': 'Inter', 'color': '#0f172a', 'bold': True},
            'borderWidth': 2 if not is_known else 3
        })

    # Build edges
    for src, targets in skill_edges.items():
        if src in all_skills5:
            for tgt in targets:
                if tgt in all_skills5:
                    edge_key = f"{src}->{tgt}"
                    if edge_key not in edge_set:
                        edge_set.add(edge_key)
                        src_known = src in selected
                        tgt_known = tgt in selected
                        is_active_path = src_known and tgt_known

                        edges.append({
                            'from': src,
                            'to': tgt,
                            'arrows': 'to',
                            'color': {
                                'color': '#16a34a' if is_active_path else '#cbd5e1',
                                'highlight': '#0284c7',
                                'opacity': 0.85 if is_active_path else 0.4
                            },
                            'width': 2.5 if is_active_path else 1.2,
                            'smooth': {'type': 'cubicBezier', 'roundness': 0.3}
                        })

    # Graph analytics summary
    total_skills_count = len(all_skills5)
    known_count = len(selected)
    gap_count = len(target_career_required - selected)
    career_coverage_pct = round((len(selected & target_career_required) / max(len(target_career_required), 1)) * 100, 1)

    result = {
        'graph_score': round(graph_score, 1),
        'nodes': nodes,
        'edges': edges,
        'selected_skills': list(selected),
        'best_career': best_career,
        'career_coverage_pct': career_coverage_pct,
        'total_skills_count': total_skills_count,
        'known_count': known_count,
        'gap_count': gap_count,
        'category_colors': CATEGORY_COLORS,
        'model_results': res5
    }
    save_result('skill_graph', result)

    return render_template('skill_graph.html', result=result,
                           resume_data=resume_data, assessment_data=assessment_data, career_data=career_data)

# ── Summary / PDF ─────────────────────────────────────────────────
@app.route('/summary')
@login_required
def summary():
    data = {
        'assessment': get_result('assessment'),
        'career_match': get_result('career_match'),
        'resume': get_result('resume'),
        'roadmap': get_result('roadmap'),
        'skill_graph': get_result('skill_graph'),
    }
    return render_template('summary.html', data=data, username=current_user.username)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
