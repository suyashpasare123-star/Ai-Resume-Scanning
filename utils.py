import re
import docx
import pdfplumber


def extract_text(uploaded_file):
    """
    Extract raw text from an uploaded resume file.
    Supports PDF, DOCX, and TXT.
    IMPORTANT: always seek(0) first — Streamlit reruns the script on every
    interaction, and if the file was read before, the pointer is left at
    EOF, which silently returns empty text (this was the main bug).
    """
    filename = uploaded_file.name.lower()
    text = ""

    try:
        uploaded_file.seek(0)

        if filename.endswith(".pdf"):
            with pdfplumber.open(uploaded_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                    # also pull text out of any tables on the page
                    for table in page.extract_tables():
                        for row in table:
                            text += " ".join(cell for cell in row if cell) + "\n"

        elif filename.endswith(".docx"):
            document = docx.Document(uploaded_file)
            for para in document.paragraphs:
                text += para.text + "\n"
            for table in document.tables:
                for row in table.rows:
                    for cell in row.cells:
                        text += cell.text + " "
                    text += "\n"

        elif filename.endswith(".txt"):
            raw = uploaded_file.read()
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw

        else:
            text = ""

    except Exception as e:
        print(f"Error extracting text from {uploaded_file.name}: {e}")
        text = ""

    finally:
        try:
            uploaded_file.seek(0)
        except Exception:
            pass

    return text.strip()


def preprocess(text):
    """
    Clean and normalize text for comparison:
    lowercase, strip special characters (keep tech tokens like c++, c#, .net),
    collapse whitespace.
    """
    if not text:
        return ""

    text = text.lower()
    text = re.sub(r"[^a-z0-9\s+.#/-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# A large, extensible skill keyword bank used for keyword-match scoring.
# This is checked against the JD dynamically -- only skills that actually
# appear in the JD are used for scoring, so it adapts to any job posting.
SKILL_BANK = [
    # Languages
    "python", "java", "javascript", "typescript", "c++", "c#", "c",
    "sql", "r", "go", "golang", "rust", "php", "ruby", "swift", "kotlin",
    "scala", "matlab", "bash", "shell scripting",
    # Web / frameworks
    "html", "css", "react", "react.js", "angular", "vue", "vue.js",
    "node.js", "express.js", "django", "flask", "fastapi", "streamlit",
    "next.js", "spring boot", "asp.net", ".net", "rest api", "graphql",
    "web scraping", "webpack",
    # Cloud / devops
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes",
    "terraform", "jenkins", "ci/cd", "linux", "git", "github", "gitlab",
    "devops", "microservices",
    # Data / ML / AI
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "data analysis", "data science", "data engineering",
    "data visualization", "pandas", "numpy", "scikit-learn", "sklearn",
    "tensorflow", "pytorch", "keras", "opencv", "tableau", "power bi",
    "excel", "spark", "pyspark", "hadoop", "airflow", "etl", "big data",
    "statistics", "a/b testing", "predictive modeling",
    # Databases
    "mongodb", "mysql", "postgresql", "sqlite", "oracle", "redis",
    "elasticsearch", "firebase", "database management",
    # Soft / management
    "communication", "leadership", "teamwork", "problem solving",
    "project management", "agile", "scrum", "kanban", "time management",
    "critical thinking", "stakeholder management", "presentation skills",
    "collaboration", "analytical skills",
    # General/business
    "marketing", "sales", "seo", "content writing", "customer service",
    "financial analysis", "accounting", "business analysis",
]


def extract_jd_skills(jd_text, skill_bank=None):
    """
    Return the list of skills (from skill_bank) that appear in the
    job description text. This defines what we score resumes against.
    """
    if skill_bank is None:
        skill_bank = SKILL_BANK

    jd_clean = preprocess(jd_text)
    found = []
    for skill in skill_bank:
        skill_clean = preprocess(skill)
        if skill_clean and re.search(r"(?<!\w)" + re.escape(skill_clean) + r"(?!\w)", jd_clean):
            found.append(skill)
    return found


def match_skills_in_resume(resume_text, jd_skills):
    """
    Given a list of skills required by the JD, return which ones are
    present in the resume text vs missing.
    """
    resume_clean = preprocess(resume_text)
    matched, missing = [], []
    for skill in jd_skills:
        skill_clean = preprocess(skill)
        if re.search(r"(?<!\w)" + re.escape(skill_clean) + r"(?!\w)", resume_clean):
            matched.append(skill)
        else:
            missing.append(skill)
    return matched, missing
