import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import extract_text, preprocess, extract_jd_skills, match_skills_in_resume

st.set_page_config(page_title="AI Resume Screening System", layout="wide")

st.title("🤖 AI Resume Screening System")
st.caption("Rank resumes against a job description using skill matching and keyword analysis.")

# ---------------------------------------------------------
# Inputs
# ---------------------------------------------------------
job_description = st.text_area("📋 Paste Job Description", height=200)

uploaded_files = st.file_uploader(
    "📁 Upload Resumes",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

analyze_clicked = st.button("🔍 Analyze", type="primary")

# ---------------------------------------------------------
# Core scoring logic
# ---------------------------------------------------------
def rank_resumes(job_description, resumes):
    """
    resumes: list of (filename, raw_text)
    Returns a DataFrame ranked by a blended score of:
      - TF-IDF cosine similarity (overall content match), rescaled so the
        best-matching resume in the batch anchors close to 100%
      - Skill keyword match rate (skills required by JD found in resume)
    """
    jd_clean = preprocess(job_description)
    resume_texts_clean = [preprocess(text) for _, text in resumes]
    corpus = [jd_clean] + resume_texts_clean

    # unigrams + bigrams captures phrases like "machine learning",
    # sublinear_tf dampens the effect of very long resumes
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    tfidf_matrix = vectorizer.fit_transform(corpus)

    jd_vector = tfidf_matrix[0:1]
    resume_vectors = tfidf_matrix[1:]
    raw_similarity = cosine_similarity(jd_vector, resume_vectors).flatten()

    # Raw cosine similarity is almost always low (0.05-0.35) even for a
    # genuinely strong match, because resumes contain lots of content
    # (unrelated jobs, education, etc.) that isn't in the JD. Rescale
    # relative to the best score in this batch so numbers are readable,
    # while still preserving the ranking order.
    max_sim = raw_similarity.max() if raw_similarity.max() > 0 else 1.0
    scaled_similarity = raw_similarity / max_sim

    jd_skills = extract_jd_skills(job_description)

    results = []
    for (filename, raw_text), sim_raw, sim_scaled in zip(resumes, raw_similarity, scaled_similarity):
        matched, missing = match_skills_in_resume(raw_text, jd_skills)
        skill_score = (len(matched) / len(jd_skills)) if jd_skills else 0.0

        # Blended final score: 50% content similarity, 50% skill match
        final_score = (0.5 * sim_scaled) + (0.5 * skill_score)

        results.append({
            "Resume": filename,
            "Match Score (%)": round(final_score * 100, 1),
            "Content Similarity (%)": round(sim_raw * 100, 1),
            "Skill Match (%)": round(skill_score * 100, 1),
            "Matched Skills": ", ".join(matched) if matched else "-",
            "Missing Skills": ", ".join(missing) if missing else "-",
        })

    df = pd.DataFrame(results).sort_values(by="Match Score (%)", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df, jd_skills


# ---------------------------------------------------------
# Run analysis
# ---------------------------------------------------------
if analyze_clicked:
    if not job_description.strip():
        st.warning("Please paste a job description first.")
    elif not uploaded_files:
        st.warning("Please upload at least one resume.")
    else:
        with st.spinner("Analyzing resumes..."):
            resumes = []
            for file in uploaded_files:
                text = extract_text(file)
                if text.strip():
                    resumes.append((file.name, text))
                else:
                    st.error(f"⚠️ Could not extract any text from: {file.name} (file may be a scanned image, password-protected, or empty)")

            if resumes:
                results_df, jd_skills = rank_resumes(job_description, resumes)

                if not jd_skills:
                    st.info(
                        "ℹ️ No recognized skill keywords were found in the job description, "
                        "so ranking is based purely on overall content similarity. "
                        "Try adding specific tools/skills (e.g. Python, SQL, AWS) to the JD for better scoring."
                    )

                st.success(f"Analyzed {len(resumes)} resume(s) against {len(jd_skills)} detected JD skill(s).")
                st.subheader("📊 Ranking Results")
                st.dataframe(
                    results_df,
                    use_container_width=True,
                    hide_index=True,
                )

                st.subheader("🏆 Top Match")
                top = results_df.iloc[0]
                col1, col2, col3 = st.columns(3)
                col1.metric("Best Resume", top["Resume"])
                col2.metric("Match Score", f"{top['Match Score (%)']}%")
                col3.metric("Skill Match", f"{top['Skill Match (%)']}%")

                csv = results_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Results as CSV",
                    data=csv,
                    file_name="resume_ranking_results.csv",
                    mime="text/csv",
                )
else:
    st.info("Paste a job description, upload resumes, then click **Analyze**.")
