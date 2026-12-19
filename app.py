import io
import re
from datetime import datetime

import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional document readers
try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from docx import Document
except ImportError:
    Document = None


st.set_page_config(
    page_title="Smart Recruiting Platform",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- Styling -------------------------
st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.35rem 1.5rem; border-radius: 16px;
        background: linear-gradient(115deg, #102a43, #176b87);
        color: white; margin-bottom: 1rem;
    }
    .hero h1 {color: white; margin-bottom: .25rem;}
    .hero p {color: #e4f2f7; margin-bottom: 0;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e5eaf0;
        padding: 14px; border-radius: 12px;
    }
    .small-note {color: #667085; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

# ------------------------- Helpers -------------------------
SKILL_BANK = [
    "python", "java", "javascript", "typescript", "c++", "c#", "sql",
    "mysql", "postgresql", "mongodb", "html", "css", "react", "node.js",
    "flask", "django", "streamlit", "machine learning", "deep learning",
    "natural language processing", "nlp", "tensorflow", "pytorch",
    "scikit-learn", "pandas", "numpy", "power bi", "tableau", "excel",
    "aws", "azure", "google cloud", "docker", "kubernetes", "git",
    "linux", "sap", "sap mm", "sap fico", "sap abap", "data analysis",
    "data science", "人工 intelligence", "communication", "project management",
]


def extract_text(uploaded_file):
    """Extract text from PDF, DOCX or TXT uploaded files."""
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        if pdfplumber is None:
            raise RuntimeError("Install pdfplumber to read PDF files.")
        pieces = []
        with pdfplumber.open(io.BytesIO(raw)) as pdf:
            for page in pdf.pages:
                pieces.append(page.extract_text() or "")
        return "\n".join(pieces)

    if name.endswith(".docx"):
        if Document is None:
            raise RuntimeError("Install python-docx to read DOCX files.")
        doc = Document(io.BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs)

    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="ignore")

    raise ValueError("Unsupported file type. Upload PDF, DOCX or TXT.")


def clean_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def find_skills(text):
    normalized = clean_text(text)
    found = []
    for skill in SKILL_BANK:
        # Match phrases/terms while avoiding partial word matches.
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            found.append(skill)
    return sorted(set(found))


def extract_email(text):
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match.group(0) if match else "Not detected"


def extract_phone(text):
    match = re.search(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)", text)
    return re.sub(r"\s+", " ", match.group(0)).strip() if match else "Not detected"


def calculate_scores(job_description, resume_texts):
    """Return cosine similarity percentages for each resume."""
    docs = [clean_text(job_description)] + [
        clean_text(text) if clean_text(text) else "empty resume"
        for text in resume_texts
    ]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=12000,
    )
    matrix = vectorizer.fit_transform(docs)
    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    return [round(float(score) * 100, 2) for score in scores]


def build_candidate_table(job_description, uploaded_files):
    names, texts, errors = [], [], []
    for file in uploaded_files:
        try:
            text = extract_text(file)
            if not text.strip():
                errors.append(f"{file.name}: no readable text found (possibly a scanned PDF).")
                continue
            names.append(file.name)
            texts.append(text)
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")

    if not texts:
        return pd.DataFrame(), {}, errors

    scores = calculate_scores(job_description, texts)
    rows = []
    full_text_by_name = {}

    for name, text, score in zip(names, texts, scores):
        skills = find_skills(text)
        rows.append({
            "Candidate / File": name,
            "Match Score (%)": score,
            "Skills Found": ", ".join(skills) if skills else "No listed skills detected",
            "Email": extract_email(text),
            "Phone": extract_phone(text),
            "Word Count": len(text.split()),
            "Review Status": "Needs HR review",
        })
        full_text_by_name[name] = text

    df = pd.DataFrame(rows).sort_values(
        "Match Score (%)", ascending=False
    ).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df, full_text_by_name, errors


# ------------------------- Session state -------------------------
if "results" not in st.session_state:
    st.session_state.results = pd.DataFrame()
if "resume_texts" not in st.session_state:
    st.session_state.resume_texts = {}
if "job_title" not in st.session_state:
    st.session_state.job_title = ""

# ------------------------- Sidebar -------------------------
st.sidebar.title("👥 Smart Recruiter")
page = st.sidebar.radio(
    "Navigation",
    ["Overview", "Resume Screening", "Candidate Details", "About Project"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Smart Recruiting Platform")
st.sidebar.caption("Resume matching is decision support, not an automatic hiring decision.")

# ------------------------- Header -------------------------
st.markdown("""
<div class="hero">
  <h1>Smart Recruiting Platform</h1>
  <p>Screen resumes, compare job relevance and organize candidate reviews.</p>
</div>
""", unsafe_allow_html=True)

# ------------------------- Overview -------------------------
if page == "Overview":
    df = st.session_state.results
    total = len(df)
    shortlisted = int((df["Match Score (%)"] >= 60).sum()) if total else 0
    avg = float(df["Match Score (%)"].mean()) if total else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Resumes processed", total)
    c2.metric("Candidates to review (60%+)", shortlisted)
    c3.metric("Average text match", f"{avg:.1f}%")

    st.subheader("Recruitment overview")
    if df.empty:
        st.info("No screening results yet. Open **Resume Screening** to enter a job description and upload resumes.")
    else:
        left, right = st.columns(2)
        with left:
            fig = px.bar(
                df, x="Candidate / File", y="Match Score (%)",
                title="Candidate text-match scores",
                color="Match Score (%)",
                color_continuous_scale="Blues",
            )
            fig.update_layout(xaxis_title="", yaxis_range=[0, 100])
            st.plotly_chart(fig, use_container_width=True)
        with right:
            counts = pd.DataFrame({
                "Review group": ["60% and above", "Below 60%"],
                "Candidates": [
                    int((df["Match Score (%)"] >= 60).sum()),
                    int((df["Match Score (%)"] < 60).sum()),
                ],
            })
            fig = px.pie(
                counts, names="Review group", values="Candidates",
                title="Review grouping (illustrative threshold)",
                hole=0.45,
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Top matching resumes")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)

# ------------------------- Resume Screening -------------------------
elif page == "Resume Screening":
    st.subheader("1. Enter job requirements")
    job_title = st.text_input("Job title", placeholder="e.g. Python Developer")
    job_description = st.text_area(
        "Paste the complete job description",
        height=190,
        placeholder="Enter responsibilities, required skills, education and experience...",
    )

    st.subheader("2. Upload candidate resumes")
    uploaded_files = st.file_uploader(
        "Choose multiple PDF, DOCX or TXT resumes",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Text-based PDFs work best. Scanned image-only PDFs need OCR, which is not included in this starter version.",
    )

    st.caption("Files are processed in this app session. This starter app does not save uploaded resumes to a permanent database.")

    if st.button("🚀 Screen and rank candidates", type="primary", use_container_width=True):
        if not job_title.strip():
            st.error("Please enter a job title.")
        elif len(job_description.strip()) < 20:
            st.error("Please enter a more detailed job description (at least 20 characters).")
        elif not uploaded_files:
            st.error("Please upload at least one resume.")
        else:
            with st.spinner("Extracting resume text and calculating similarity..."):
                results, text_map, errors = build_candidate_table(
                    job_description, uploaded_files
                )
                st.session_state.results = results
                st.session_state.resume_texts = text_map
                st.session_state.job_title = job_title.strip()
                st.session_state.screened_at = datetime.now().strftime("%Y-%m-%d %H:%M")

            if errors:
                with st.expander("Files that could not be processed"):
                    for error in errors:
                        st.warning(error)

            if results.empty:
                st.error("No readable resumes were processed. Check the file formats and contents.")
            else:
                st.success(f"Screening completed: {len(results)} resume(s) processed.")
                st.rerun()

    if not st.session_state.results.empty:
        st.divider()
        st.subheader("3. Screening results")
        st.write(f"**Job:** {st.session_state.job_title}")
        st.dataframe(
            st.session_state.results,
            use_container_width=True,
            hide_index=True,
        )
        csv = st.session_state.results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download candidate ranking (CSV)",
            data=csv,
            file_name="candidate_ranking.csv",
            mime="text/csv",
        )

# ------------------------- Candidate Details -------------------------
elif page == "Candidate Details":
    st.subheader("Candidate review")
    df = st.session_state.results
    if df.empty:
        st.info("Run resume screening first to view candidate details.")
    else:
        selected = st.selectbox(
            "Select a candidate",
            df["Candidate / File"].tolist(),
        )
        row = df[df["Candidate / File"] == selected].iloc[0]
        a, b, c = st.columns(3)
        a.metric("Rank", int(row["Rank"]))
        b.metric("Text-match score", f'{row["Match Score (%)"]:.2f}%')
        c.metric("Word count", int(row["Word Count"]))

        st.write("**Email:**", row["Email"])
        st.write("**Phone:**", row["Phone"])
        st.write("**Skills detected:**", row["Skills Found"])
        st.write("**Review status:**", row["Review Status"])

        with st.expander("View extracted resume text"):
            st.text(st.session_state.resume_texts.get(selected, "Resume text unavailable."))

        st.warning(
            "Review the original resume and assess candidates consistently. "
            "A text similarity score is not a measure of a person's ability, "
            "potential, or suitability on its own."
        )

# ------------------------- About -------------------------
elif page == "About Project":
    st.subheader("Project information")
    st.markdown("""
**Smart Recruiting Platform** is a Python and Streamlit web application
that assists recruiters with resume text extraction, job-description
matching, candidate ranking and recruitment analytics.

**Technologies**
- Python – application logic
- Streamlit – interactive website
- pdfplumber / python-docx – document text extraction
- Scikit-learn – TF-IDF and cosine similarity
- Pandas – candidate data processing
- Plotly – interactive charts

**How matching works**
1. Extract text from each resume.
2. Clean and normalize the resume and job-description text.
3. Convert documents into TF-IDF vectors.
4. Calculate cosine similarity.
5. Sort candidates by similarity score.
6. Let a recruiter review the original resumes and make the decision.

**Limitations**
- Scanned PDFs are not OCR-processed.
- Skill extraction uses a small editable keyword list.
- Similarity can miss synonyms and context.
- The score is not a validated prediction of job performance.
- This demo does not include login, a permanent database, or production security.
""")
    st.info("For real hiring use, add access controls, retention/deletion rules, security review, fairness testing and human oversight.")

st.markdown("---")
st.markdown(
    '<p class="small-note">Smart Recruiting Platform • Prototype for learning and demonstration</p>',
    unsafe_allow_html=True,
)
