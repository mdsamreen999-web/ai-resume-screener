"""
Test script to run the screening pipeline end-to-end without Streamlit UI
"""
import sys
from embedder import EmbedderService
from retriever import RetrieverService
from scorer import ScorerService
from parser import chunk_text

# Sample job description
JOB_DESCRIPTION = """
Senior Python Engineer
We are looking for a Senior Python Engineer with 5+ years of experience.

Required Skills:
- Python programming (5+ years)
- FastAPI or Django experience
- PostgreSQL database design
- Docker and Kubernetes
- CI/CD pipelines
- REST API design
- Unit testing and TDD

Responsibilities:
- Design and develop scalable backend systems
- Mentor junior developers
- Write clean, maintainable code
- Participate in code reviews
- Optimize database queries
- Deploy and monitor production systems

Experience:
- 5+ years Python development
- 3+ years backend web development
- 2+ years with cloud platforms (AWS, GCP, Azure)
- Experience with microservices architecture
"""

# Sample resumes
RESUME_ALICE = """
Alice Johnson
Email: alice@example.com | Phone: 555-0101

PROFESSIONAL SUMMARY
Senior Software Engineer with 6 years of Python development experience. Expert in building 
scalable backend systems using FastAPI and PostgreSQL. Strong background in cloud deployment 
with AWS and Docker containerization.

EXPERIENCE
Senior Backend Developer at TechCorp (2021-2024)
- Led development of microservices using FastAPI framework
- Designed and optimized PostgreSQL databases handling 1M+ daily queries
- Implemented CI/CD pipelines using GitHub Actions and Jenkins
- Mentored 3 junior developers on Python best practices and TDD
- Deployed applications on AWS using ECS and Lambda

Full Stack Developer at DataSys (2018-2021)
- Developed REST APIs using Django and DRF
- Implemented unit tests achieving 85% code coverage
- Worked with Docker for containerization and local development
- Collaborated with DevOps on Kubernetes deployments

TECHNICAL SKILLS
Languages: Python (Expert), JavaScript, SQL
Frameworks: FastAPI, Django, Flask
Databases: PostgreSQL, Redis, MongoDB
Tools: Docker, Kubernetes, AWS, Git, pytest, Jenkins
Cloud: AWS (EC2, S3, RDS, Lambda), GCP

EDUCATION
BS Computer Science, State University (2018)

CERTIFICATIONS
AWS Solutions Architect Associate (2022)
"""

RESUME_BOB = """
Bob Smith
Email: bob@example.com

PROFESSIONAL EXPERIENCE
Python Developer at WebStudio (2022-2024)
- Developed backend services using Django framework
- Created REST APIs with Django REST Framework
- Wrote unit tests using pytest
- Basic Docker experience

Junior Developer at StartupX (2020-2022)
- Learned Python programming fundamentals
- Assisted with bug fixes and feature implementations
- Participated in code reviews

SKILLS
Programming: Python, JavaScript
Web: Django, Flask (basic)
Databases: MySQL, SQLite
Version Control: Git

EDUCATION
Self-taught programmer, completed online courses (2019-2020)
"""

RESUME_CAROL = """
Carol Williams
Email: carol@example.com

SUMMARY
Experienced DevOps and Infrastructure Engineer with 8 years in system administration. 
Recently transitioning to backend development with Python.

EXPERIENCE
DevOps Engineer at CloudInfra (2018-2024)
- Managed Kubernetes clusters at scale
- Set up CI/CD pipelines with GitLab CI and Jenkins
- Docker container orchestration and optimization
- AWS infrastructure management
- Monitoring and observability with Prometheus and Grafana
- Basic Python scripting for automation

Systems Administrator at HostingCo (2016-2018)
- Linux server management
- Database administration (PostgreSQL basics)
- Network configuration

SKILLS
Cloud: AWS (Advanced), Kubernetes, Docker (Advanced)
CI/CD: Jenkins, GitLab CI, GitHub Actions
Languages: Python (beginner), Bash, Go (beginner)
Databases: PostgreSQL (basics), MySQL
Monitoring: Prometheus, Grafana, ELK Stack

EDUCATION
BS Information Technology (2016)
AWS Solutions Architect Professional (2023)
"""

RESUME_DAVE = """
Dave Brown
Email: dave@example.com

PROFESSIONAL SUMMARY
Full-stack JavaScript Developer with 4 years experience. Recently started learning Python.

EXPERIENCE
Senior Frontend Developer at WebApp Inc (2020-2024)
- React and Vue.js expertise
- JavaScript/TypeScript development
- REST API integration
- Started learning Python in 2023

Junior Developer at StartupY (2019-2020)
- HTML/CSS/JavaScript
- jQuery programming

SKILLS
Languages: JavaScript (Expert), TypeScript, Python (beginner)
Frontend: React, Vue.js, Angular
Backend: Node.js, Express
Databases: MongoDB, Firebase

EDUCATION
Boot Camp Coding Program (2019)
"""

def test_screening():
    """Run the complete screening pipeline"""
    print("=" * 80)
    print("AI RESUME SCREENER - END-TO-END TEST")
    print("=" * 80)
    print()
    
    # Step 1: Initialize embedder
    print("[1/5] Initializing embedder...")
    try:
        embedder = EmbedderService("all-MiniLM-L6-v2")
        embedding_dim = embedder.get_embedding_dimension()
        print(f"✓ Embedder initialized (embedding dimension: {embedding_dim})")
    except Exception as e:
        print(f"✗ Error initializing embedder: {e}")
        return
    
    print()
    
    # Step 2: Create embeddings for job description
    print("[2/5] Creating job description embedding...")
    try:
        job_embedding = embedder.embed_text(JOB_DESCRIPTION)
        print(f"✓ Job embedding created (shape: {job_embedding.shape})")
    except Exception as e:
        print(f"✗ Error creating job embedding: {e}")
        return
    
    print()
    
    # Step 3: Initialize retriever and process resumes
    print("[3/5] Processing resumes and creating embeddings...")
    try:
        retriever = RetrieverService(embedding_dim)
        
        resumes = {
            "Alice Johnson": RESUME_ALICE,
            "Bob Smith": RESUME_BOB,
            "Carol Williams": RESUME_CAROL,
            "Dave Brown": RESUME_DAVE
        }
        
        resume_embeddings = {}
        for candidate_name, resume_text in resumes.items():
            resume_chunks = chunk_text(resume_text, chunk_size=500, overlap=100)
            if resume_chunks:
                chunk_embeddings = embedder.embed_texts(resume_chunks)
                resume_embeddings[candidate_name] = chunk_embeddings
                retriever.add_candidate_chunks(candidate_name, chunk_embeddings, resume_chunks)
                print(f"✓ Processed {candidate_name}: {len(resume_chunks)} chunks")
        
    except Exception as e:
        print(f"✗ Error processing resumes: {e}")
        return
    
    print()
    
    # Step 4: Score candidates
    print("[4/5] Scoring candidates...")
    try:
        results = []
        for candidate_name, resume_text in resumes.items():
            resume_chunks = chunk_text(resume_text, chunk_size=500, overlap=100)
            if resume_chunks:
                chunk_embeddings = resume_embeddings[candidate_name]
                
                # Score the candidate
                score = ScorerService.score_candidate(job_embedding, chunk_embeddings)
                
                # Verify score is a plain Python float
                score_type = type(score).__name__
                print(f"✓ {candidate_name}: Score = {score:.2f}% (type: {score_type})")
                
                # Verify it's safe in boolean context
                try:
                    if score >= 0:
                        pass  # This would fail with NumPy array
                    print(f"  ✓ Score is safe in boolean context")
                except Exception as e:
                    print(f"  ✗ Score failed boolean context test: {e}")
                
                results.append({
                    "candidate_name": candidate_name,
                    "score": score
                })
        
    except Exception as e:
        print(f"✗ Error scoring candidates: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print()
    
    # Step 5: Rank and display results
    print("[5/5] Ranking candidates...")
    try:
        results.sort(key=lambda x: x["score"], reverse=True)
        
        print()
        print("=" * 80)
        print("SCREENING RESULTS - RANKED CANDIDATES")
        print("=" * 80)
        print()
        
        for rank, result in enumerate(results, 1):
            print(f"Rank {rank}: {result['candidate_name']}")
            print(f"  Match Score: {result['score']:.2f}%")
            print()
        
        print("=" * 80)
        print("✓ SCREENING COMPLETED SUCCESSFULLY")
        print("=" * 80)
        
    except Exception as e:
        print(f"✗ Error during ranking: {e}")
        import traceback
        traceback.print_exc()
        return

if __name__ == "__main__":
    test_screening()
