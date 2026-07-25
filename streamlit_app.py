"""
Simple demo frontend for ResuMatch.

This is a separate process from the FastAPI backend — it runs on its
own port and calls the API over HTTP, the same way any external client
would. That's intentional: it proves the API is a real, usable service,
not something only reachable from inside its own codebase.
"""
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/v1/match"
API_KEY = "dev-only-key-change-me"  # matches .env — fine for local demo use

st.set_page_config(page_title="ResuMatch", page_icon="🎯")

st.title("🎯 ResuMatch")
st.caption("RAG + fine-tuned LLM resume-to-job matching engine")

resume_text = st.text_area(
    "Resume text",
    placeholder="e.g. Worked on a Python project involving data analysis and backend development",
    height=120,
)

job_description = st.text_area(
    "Job description",
    placeholder="e.g. Looking for a backend engineer with Python and FastAPI experience",
    height=120,
)

if st.button("Analyze match", type="primary"):
    if len(resume_text) < 20 or len(job_description) < 20:
        st.warning("Please enter at least 20 characters in both fields.")
    else:
        with st.spinner("Scoring resume and generating rewrite... (this calls a remote model, may take 10-30s)"):
            try:
                response = requests.post(
                    API_URL,
                    headers={"x-api-key": API_KEY},
                    json={"resume_text": resume_text, "job_description": job_description},
                    timeout=60,
                )
                response.raise_for_status()
                result = response.json()

                st.subheader("Results")
                st.metric("Fit Score", f"{result['fit_score']:.2f}")

                st.write("**Related job titles from retrieval:**")
                for skill in result["missing_skills"]:
                    st.write(f"- {skill}")

                st.write("**Suggested rewrite:**")
                for suggestion in result["rewrite_suggestions"]:
                    st.info(suggestion)

                st.caption(f"Model: {result['model_version']} · Request ID: {result['request_id']}")

            except requests.exceptions.RequestException as e:
                st.error(f"Request failed: {e}")