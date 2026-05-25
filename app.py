import streamlit as st
import pandas as pd
from parser import extract_text_from_pdf, chunk_text, clean_text
from retriever import RetrieverService
from scorer import ScorerService
from explainer import ExplainerService


def initialize_session_state():
    """Initialize session state variables."""
    if "screening_complete" not in st.session_state:
        st.session_state.screening_complete = False
    if "results" not in st.session_state:
        st.session_state.results = None
    if "embedder" not in st.session_state:
        st.session_state.embedder = None


def process_job_description(job_pdf):
    """Extract and process job description."""
    try:
        with st.spinner("Processing job description..."):
            job_text = extract_text_from_pdf(job_pdf)
            job_text = clean_text(job_text)
            return job_text
    except Exception as e:
        st.error(f"Error processing job description: {str(e)}")
        return None


def process_resumes(resume_pdfs):
    """Extract and process resumes."""
    try:
        resumes_data = {}
        for resume_pdf in resume_pdfs:
            with st.spinner(f"Processing {resume_pdf.name}..."):
                resume_text = extract_text_from_pdf(resume_pdf)
                resume_text = clean_text(resume_text)
                candidate_name = resume_pdf.name.replace(".pdf", "").replace("_", " ")
                resumes_data[candidate_name] = resume_text
        return resumes_data
    except Exception as e:
        st.error(f"Error processing resumes: {str(e)}")
        return None


def screen_candidates(job_description, resumes_data):
    """Run the screening process."""
    try:
        with st.spinner("Initializing AI models..."):
            from embedder import EmbedderService
            embedder = EmbedderService("all-MiniLM-L6-v2")
            embedding_dim = embedder.get_embedding_dimension()
            retriever = RetrieverService(embedding_dim)
            explainer = ExplainerService()
            
            if not explainer.api_key_valid:
                st.error(f"⚠️ Configuration Error: {explainer.error_message}\n\nPlease restart the application.")
                return None
        
        with st.spinner("Creating embeddings..."):
            job_embedding = embedder.embed_text(job_description)
            
            for candidate_name, resume_text in resumes_data.items():
                resume_chunks = chunk_text(resume_text, chunk_size=500, overlap=100)
                if resume_chunks:
                    chunk_embeddings = embedder.embed_texts(resume_chunks)
                    retriever.add_candidate_chunks(candidate_name, chunk_embeddings, resume_chunks)
        
        results = []
        
        with st.spinner("Scoring candidates..."):
            for candidate_name, resume_text in resumes_data.items():
                resume_chunks = chunk_text(resume_text, chunk_size=500, overlap=100)
                if resume_chunks:
                    chunk_embeddings = embedder.embed_texts(resume_chunks)
                    score = ScorerService.score_candidate(job_embedding, chunk_embeddings)
                    
                    top_chunks = retriever.search(job_embedding, k=5)
                    top_chunk_texts = [chunk["chunk"] for chunk in top_chunks]
                    
                    results.append({
                        "candidate_name": candidate_name,
                        "score": score,
                        "top_chunks": top_chunk_texts
                    })
        
        results.sort(key=lambda x: x["score"], reverse=True)
        
        with st.spinner("Generating professional evaluations..."):
            for result in results:
                explanation = explainer.generate_explanation(
                    job_description,
                    result["top_chunks"],
                    result["candidate_name"]
                )
                result["explanation"] = explanation
        
        return results
    except Exception as e:
        st.error(f"Error during screening: {str(e)}")
        return None


def display_results(results):
    """Display screening results in Streamlit UI."""
    try:
        st.success("Screening Complete! ✅")
        
        leaderboard_data = []
        for rank, result in enumerate(results, 1):
            leaderboard_data.append({
                "Rank": rank,
                "Candidate Name": result["candidate_name"],
                "Match Score (%)": f"{result['score']:.2f}%"
            })
        
        leaderboard_df = pd.DataFrame(leaderboard_data)
        st.subheader("📊 Candidate Leaderboard")
        st.dataframe(leaderboard_df, use_container_width=True, hide_index=True)
        
        st.subheader("📋 Detailed Evaluations")
        for rank, result in enumerate(results, 1):
            with st.expander(f"Rank {rank} - {result['candidate_name']} ({result['score']:.2f}%)"):
                st.write(result["explanation"])
                with st.expander("View Top Resume Chunks"):
                    for i, chunk in enumerate(result["top_chunks"], 1):
                        st.text_area(f"Chunk {i}", value=chunk, height=100, disabled=True, key=f"chunk_{rank}_{i}")
    except Exception as e:
        st.error(f"Error displaying results: {str(e)}")


def main():
    """Main Streamlit application."""
    st.set_page_config(page_title="AI Resume Screener", layout="wide")
    st.title("🤖 AI Resume Screener with Explainability")
    
    initialize_session_state()
    
    st.write("Upload a job description PDF and multiple resume PDFs to automatically screen and rank candidates.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📄 Job Description")
        job_pdf = st.file_uploader("Upload Job Description PDF", type="pdf", key="job_pdf")
    
    with col2:
        st.subheader("📑 Resumes")
        resume_pdfs = st.file_uploader(
            "Upload Resume PDFs",
            type="pdf",
            accept_multiple_files=True,
            key="resume_pdfs"
        )
    
    if st.button("🚀 Start Screening", type="primary"):
        if not job_pdf:
            st.error("Please upload a job description PDF")
        elif not resume_pdfs or len(resume_pdfs) == 0:
            st.error("Please upload at least one resume PDF")
        else:
            job_description = process_job_description(job_pdf)
            
            if job_description:
                resumes_data = process_resumes(resume_pdfs)
                
                if resumes_data:
                    results = screen_candidates(job_description, resumes_data)
                    
                    if results:
                        st.session_state.screening_complete = True
                        st.session_state.results = results
    
    if st.session_state.screening_complete and st.session_state.results:
        st.divider()
        display_results(st.session_state.results)


if __name__ == "__main__":
    main()
