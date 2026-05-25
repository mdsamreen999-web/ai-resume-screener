import re
from dotenv import load_dotenv


class ExplainerService:
    """Service for generating LLM-based explanations using local text analysis."""
    
    RECRUITER_PROMPT = """You are a senior technical recruiter with 15 years of experience in hiring AI and software engineers. Evaluate the candidate resume sections against the job description."""
    
    def __init__(self):
        """Initialize explanation service (no API key needed)."""
        try:
            load_dotenv(override=True)
            self.api_key_valid = True
            self.error_message = None
        except Exception as e:
            self.api_key_valid = False
            self.error_message = f"Error initializing service: {str(e)}"
    
    def _extract_keywords(self, text: str) -> set:
        """Extract key technical keywords from text."""
        keywords = set()
        tech_patterns = [
            r'\b(python|java|javascript|typescript|c\+\+|sql|react|django|flask|nodejs|aws|gcp|azure|docker|kubernetes|machine learning|ai|data science|tensorflow|pytorch|nlp|computer vision)\b',
            r'\b(agile|scrum|leadership|communication|problem solving|analytical|strategic|teamwork|collaboration)\b',
            r'\b(\d+\s*years?)\b'
        ]
        for pattern in tech_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            keywords.update([m.lower() for m in matches])
        return keywords
    
    def _calculate_match_score(self, job_desc: str, resume_text: str) -> float:
        """Calculate match percentage based on keyword overlap."""
        job_keywords = self._extract_keywords(job_desc)
        resume_keywords = self._extract_keywords(resume_text)
        
        if not job_keywords:
            return 50.0
        
        matches = len(job_keywords & resume_keywords)
        match_percentage = (matches / len(job_keywords)) * 100
        return min(100.0, match_percentage)
    
    def generate_explanation(self, job_description: str, resume_chunks: list, candidate_name: str) -> str:
        """
        Generate professional evaluation for a candidate using local analysis.
        
        Args:
            job_description: Full job description text
            resume_chunks: List of top resume chunks
            candidate_name: Name of the candidate
            
        Returns:
            str: Professional evaluation (5-7 sentences)
        """
        try:
            if not self.api_key_valid:
                raise Exception(self.error_message)
            
            resume_text = " ".join(resume_chunks)
            match_score = self._calculate_match_score(job_description, resume_text)
            
            job_keywords = self._extract_keywords(job_description)
            resume_keywords = self._extract_keywords(resume_text)
            matched_skills = list(job_keywords & resume_keywords)[:5]
            missing_skills = list(job_keywords - resume_keywords)[:3]
            
            if match_score >= 75:
                recommendation = "Shortlist"
                fit_summary = f"{candidate_name} demonstrates strong alignment with the role requirements."
            elif match_score >= 50:
                recommendation = "Consider with caution"
                fit_summary = f"{candidate_name} shows moderate alignment with some key requirements."
            else:
                recommendation = "Reject"
                fit_summary = f"{candidate_name} does not meet sufficient qualification requirements for this role."
            
            matched_str = ", ".join(matched_skills) if matched_skills else "limited relevant skills"
            missing_str = ", ".join(missing_skills) if missing_skills else "most required skills"
            
            explanation = (
                f"{fit_summary} "
                f"The candidate demonstrates experience with {matched_str}. "
                f"Key gaps include {missing_str}. "
                f"Based on the profile analysis with {match_score:.1f}% skill match, "
                f"recommendation: {recommendation} - "
                f"This candidate is suitable for further discussion." if recommendation == "Shortlist" 
                else f"This candidate requires additional evaluation." if recommendation == "Consider with caution"
                else "This candidate does not meet minimum qualifications."
            )
            
            return explanation
        except Exception as e:
            raise Exception(f"Error generating explanation: {str(e)}")
