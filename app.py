import re

import pdfplumber
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = [
    "python", "java", "javascript", "html", "css", "react", "node.js",
    "sql", "mysql", "mongodb", "git", "docker", "aws", "flask", "django",
    "machine learning", "deep learning", "nlp", "pandas", "rest api",
]


def read_pdf(file):
    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def clean(text):
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text.lower())
    words = (w.strip(".") for w in text.split())
    return " ".join(w for w in words if w and w not in ENGLISH_STOP_WORDS)


def find_skills(text):
    text = text.lower()
    return {
        s for s in SKILLS
        if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", text)
    }


def match_score(resume, job):
    vectors = TfidfVectorizer(ngram_range=(1, 2)).fit_transform(
        [clean(resume), clean(job)]
    )
    return cosine_similarity(vectors[0], vectors[1])[0][0] * 100


st.title("Resume Analyzer")
uploaded = st.file_uploader("Upload your resume (PDF)", type="pdf")
job = st.text_area("Paste the job description", height=200)

if st.button("Analyze"):
    if not uploaded or not job.strip():
        st.warning("Add both a resume and a job description.")
    else:
        resume = read_pdf(uploaded)
        if not clean(resume) or not clean(job):
            st.error("Not enough readable text. Scanned PDFs won't work.")
        else:
            have, need = find_skills(resume), find_skills(job)
            st.metric("Text similarity", f"{match_score(resume, job):.1f}%")
            if need:
                covered = len(have & need)
                st.metric("Skills covered", f"{covered} of {len(need)}")
            st.write("**Matched:**", ", ".join(sorted(have & need)) or "None")
            st.write("**Missing:**", ", ".join(sorted(need - have)) or "None")