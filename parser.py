import pdfplumber
import re


def extract_text_from_pdf(pdf_file) -> str:
    """
    Extract text from a PDF file object.
    
    Args:
        pdf_file: File object from Streamlit uploader
        
    Returns:
        str: Extracted text from PDF
    """
    try:
        text = ""
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text.strip()
    except Exception as e:
        raise Exception(f"Error extracting text from PDF: {str(e)}")


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list:
    """
    Split text into overlapping chunks.
    
    Args:
        text: Full text to chunk
        chunk_size: Number of words per chunk
        overlap: Number of overlapping words between chunks
        
    Returns:
        list: List of text chunks
    """
    try:
        words = text.split()
        chunks = []
        step = chunk_size - overlap
        
        for i in range(0, len(words), step):
            chunk = " ".join(words[i : i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks
    except Exception as e:
        raise Exception(f"Error chunking text: {str(e)}")


def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Text to clean
        
    Returns:
        str: Cleaned text
    """
    try:
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        return text
    except Exception as e:
        raise Exception(f"Error cleaning text: {str(e)}")
