import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import string

def clean_words(text):
    return set([word.strip(string.punctuation).lower() for word in text.split()])

stop_words = set([
    'i', 'a', 'the', 'and', 'or', 'to', 'of', 'in', 'for', 'on', 'with',
    'is', 'are', 'as', 'we', 'be', 'our', 'this', 'that', 'it', 'from',
    'by', 'an', 'at', 'have', 'has', 'you', 'your', 'will', 'must', 'required', 
    'like', 'knowledge', 'experience', 'skills', 'plus', 'strong', 'looking'
])

st.set_page_config(page_title="AI Resume Matcher", page_icon="🤖", layout="centered")
st.title("🤖 AI Resume & Job Description Matcher")

resume_text = st.text_area("Paste Your Resume Here")
job_desc_text = st.text_area("Paste Job Description Here")

if st.button("Check Match"):
    if not resume_text or not job_desc_text:
        st.warning("Please paste both resume and job description!")
    else:
        documents = [resume_text, job_desc_text]
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(documents)
        similarity_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]

        st.subheader("📊 Match Percentage")
        st.success(f"{round(similarity_score * 100, 2)} %")

        resume_words = clean_words(resume_text) - stop_words
        job_words = clean_words(job_desc_text) - stop_words
        missing_skills = job_words - resume_words

        st.subheader("⚠️ Missing Skills / Keywords")
        if missing_skills:
            st.write(", ".join(list(missing_skills)))
            df = pd.DataFrame({"Missing Skills": list(missing_skills)})
            st.download_button(
                label="📥 Download Missing Skills",
                data=df.to_csv(index=False),
                file_name="missing_skills.csv",
                mime="text/csv"
            )
        else:
            st.write("No missing skills! 🎉 Great match.")
