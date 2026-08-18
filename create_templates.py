import os

templates_dir = "templates"
os.makedirs(templates_dir, exist_ok=True)

base_html = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AIspire - Premium Platform</title>
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <!-- html2pdf for PDF generation -->
    <script src="https://cdnjs.cloudflare.com/ajax/libs/html2pdf.js/0.10.1/html2pdf.bundle.min.js"></script>
</head>
<body>
    <nav class="navbar">
        <div class="brand">
            <span>AI</span>spire
        </div>
        <div class="nav-links">
            <a href="{{ url_for('home') }}" class="nav-item">Home</a>
            {% if current_user.is_authenticated %}
                <a href="{{ url_for('assessment') }}" class="nav-item">Assessment</a>
                <a href="{{ url_for('career_match') }}" class="nav-item">Career Match</a>
                <a href="{{ url_for('skill_graph') }}" class="nav-item">Skill Graph</a>
                <a href="{{ url_for('roadmap') }}" class="nav-item">Roadmap</a>
                <a href="{{ url_for('resume') }}" class="nav-item">Resume</a>
                <button onclick="downloadPDF()" class="btn-secondary" style="padding: 0.4rem 1rem; font-size: 0.85rem;">Download PDF</button>
                <a href="{{ url_for('logout') }}" class="btn-secondary" style="padding: 0.4rem 1rem; font-size: 0.85rem;">Logout</a>
            {% else %}
                <a href="{{ url_for('login') }}" class="nav-item">Login</a>
                <a href="{{ url_for('register') }}" class="btn-primary" style="padding: 0.4rem 1rem; font-size: 0.85rem;">Register</a>
            {% endif %}
        </div>
    </nav>

    <div class="container" id="pdf-content">
        {% with messages = get_flashed_messages() %}
          {% if messages %}
            {% for message in messages %}
              <div class="flash-message">{{ message }}</div>
            {% endfor %}
          {% endif %}
        {% endwith %}
        
        {% block content %}{% endblock %}
    </div>

    <footer>
        &copy; 2026 AIspire. Intelligent Skill Modules & Machine Learning Connections.
    </footer>

    <script>
        function downloadPDF() {
            const element = document.getElementById('pdf-content');
            const opt = {
                margin:       1,
                filename:     'AIspire_Report.pdf',
                image:        { type: 'jpeg', quality: 0.98 },
                html2canvas:  { scale: 2 },
                jsPDF:        { unit: 'in', format: 'letter', orientation: 'portrait' }
            };
            html2pdf().set(opt).from(element).save();
        }
    </script>
</body>
</html>
"""

index_html = """{% extends "base.html" %}
{% block content %}
<div style="text-align: center; padding: 40px 0;">
    <div style="display: inline-block; background: rgba(13, 148, 136, 0.1); border: 1px solid rgba(13, 148, 136, 0.3); padding: 6px 18px; border-radius: 20px; color: var(--primary-color); font-size: 13px; font-weight: 600; margin-bottom: 24px;">
        ✨ Premium Light UI Edition
    </div>
    
    <h1>
        Architect Your Tech Career with<br>
        <span style="color: var(--primary-color);">Connected Intelligence</span>
    </h1>
    
    <p style="max-width: 720px; margin: 0 auto 36px auto;">
        AIspire maps your academic skills, aptitude, and coding potential into interconnected learning modules, salary projections, and interactive career graph nodes.
    </p>

    <div style="display: flex; gap: 16px; justify-content: center;">
        <a href="{{ url_for('assessment') }}" class="btn-primary">Start Skill Assessment 🚀</a>
        <a href="{{ url_for('skill_graph') }}" class="btn-secondary">Explore Skill Mesh ⚙️</a>
    </div>

    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-icon" style="color: var(--primary-color);">🧬</div>
            <h3>Adaptive Skill Mesh</h3>
            <p style="font-size: 0.95rem;">Dynamically connects learning modules with career outcome vectors.</p>
        </div>
        <div class="feature-card">
            <div class="feature-icon" style="color: var(--secondary-color);">📊</div>
            <h3>Predictive ML Engine</h3>
            <p style="font-size: 0.95rem;">5 ML Models used for precision matching and scoring.</p>
        </div>
        <div class="feature-card">
            <div class="feature-icon" style="color: #ec4899;">🤖</div>
            <h3>Intelligent Match</h3>
            <p style="font-size: 0.95rem;">Scans skill gaps against real industry role specifications.</p>
        </div>
    </div>
</div>
{% endblock %}
"""

login_html = """{% extends "base.html" %}
{% block content %}
<div class="content-box" style="max-width: 400px; margin: 2rem auto;">
    <h2>Login</h2>
    <form method="POST">
        <div class="form-group">
            <label>Username</label>
            <input type="text" name="username" required>
        </div>
        <div class="form-group">
            <label>Password</label>
            <input type="password" name="password" required>
        </div>
        <button type="submit" class="btn-primary" style="width: 100%;">Login</button>
    </form>
    <p style="margin-top: 1rem; font-size: 0.9rem; text-align: center;">Don't have an account? <a href="{{ url_for('register') }}" style="color: var(--primary-color);">Register</a></p>
</div>
{% endblock %}
"""

register_html = """{% extends "base.html" %}
{% block content %}
<div class="content-box" style="max-width: 400px; margin: 2rem auto;">
    <h2>Register</h2>
    <form method="POST">
        <div class="form-group">
            <label>Username</label>
            <input type="text" name="username" required>
        </div>
        <div class="form-group">
            <label>Password</label>
            <input type="password" name="password" required>
        </div>
        <button type="submit" class="btn-primary" style="width: 100%;">Create Account</button>
    </form>
    <p style="margin-top: 1rem; font-size: 0.9rem; text-align: center;">Already have an account? <a href="{{ url_for('login') }}" style="color: var(--primary-color);">Login</a></p>
</div>
{% endblock %}
"""

module_template = """{% extends "base.html" %}
{% block content %}
<div class="content-box">
    <h2>{title}</h2>
    <p>{desc}</p>
    
    <form method="POST" style="max-width: 500px; margin-top: 2rem;">
        <div class="form-group">
            <label>Feature 1 (e.g., Coding Score)</label>
            <input type="number" step="0.1" name="feat1" required>
        </div>
        <div class="form-group">
            <label>Feature 2 (e.g., Aptitude Score)</label>
            <input type="number" step="0.1" name="feat2" required>
        </div>
        <div class="form-group">
            <label>Feature 3 (e.g., Communication)</label>
            <input type="number" step="0.1" name="feat3" required>
        </div>
        <button type="submit" class="btn-primary">Generate Result</button>
    </form>

    {% if result %}
    <div class="result-box">
        🎉 {{ result }}
    </div>
    {% endif %}
</div>
{% endblock %}
"""

modules = {
    'assessment.html': ('Assessment Module', 'Test your skills and get an evaluated score.'),
    'career_match.html': ('Career Match', 'Find the best role for you based on ML predictions.'),
    'skill_graph.html': ('Skill Graph', 'Predict your next best skill to learn.'),
    'roadmap.html': ('Roadmap Generation', 'Analyze roadmap complexity based on your inputs.'),
    'resume.html': ('Resume Evaluation', 'Get an ATS match score based on resume factors.')
}

with open(os.path.join(templates_dir, "base.html"), "w", encoding="utf-8") as f:
    f.write(base_html)

with open(os.path.join(templates_dir, "index.html"), "w", encoding="utf-8") as f:
    f.write(index_html)

with open(os.path.join(templates_dir, "login.html"), "w", encoding="utf-8") as f:
    f.write(login_html)

with open(os.path.join(templates_dir, "register.html"), "w", encoding="utf-8") as f:
    f.write(register_html)

for filename, (title, desc) in modules.items():
    with open(os.path.join(templates_dir, filename), "w", encoding="utf-8") as f:
        f.write(module_template.replace("{title}", title).replace("{desc}", desc))

print("Templates generated.")
