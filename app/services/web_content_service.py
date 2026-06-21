
import re
import unicodedata
from typing import List
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from bs4 import BeautifulSoup
import requests


BOILERPLATE_SELECTORS = [
    "header",
    "nav",
    "footer",
    "aside",
    "form",
    "script",
    "style",
    "noscript",
    "svg",
    "iframe"
]

CONTENT_SELECTORS = [
    "article",
    "main",
    "[role='main']",
    ".content",
    ".post-content",
    ".entry-content",
    ".article-content",
    ".page-content",
    "#content",
    "#main",
]


def clean_sinhala_text(text: str) -> str:
    """
    Comprehensive Sinhala text cleaning.
    Handles Sinhala-specific Unicode normalization and formatting issues.
    """
    if not text:
        return ""
    
    # Unicode normalization (critical for Sinhala)
    text = unicodedata.normalize("NFKC", text)
    
    # Remove Zero-Width Characters and invisible Unicode
    text = re.sub(r'[\u200B-\u200D\uFEFF\u061C\u202A-\u202E]', '', text)
    
    # Remove HTML entities remnants
    text = re.sub(r'&[a-zA-Z]+;', '', text)
    
    # Normalize multiple spaces/newlines to single space
    text = re.sub(r'\s+', ' ', text)
    
    # Remove control characters (except newlines we'll handle separately)
    text = ''.join(char for char in text if unicodedata.category(char)[0] != 'C' or char == '\n')
    
    # Clean up line breaks - preserve paragraph structure
    text = re.sub(r'\n\s*\n+', '\n\n', text)
    
    return text.strip()


def extract_text_from_html(html_content: str) -> str:
    """
    Extract clean text from HTML content.
    Removes scripts, styles, and preserves semantic structure.
    """
    soup = BeautifulSoup(html_content, 'html.parser')

    # Remove common chrome/boilerplate before extracting text.
    for selector in BOILERPLATE_SELECTORS:
        for element in soup.select(selector):
            element.decompose()

    # Prefer the main article/content container when present.
    content_root = None
    for selector in CONTENT_SELECTORS:
        content_root = soup.select_one(selector)
        if content_root:
            break

    # Get text from the most relevant root.
    source = content_root if content_root else soup
    text = source.get_text(separator='\n', strip=True)

    # Remove obvious chrome before collapsing whitespace.
    text = remove_boilerplate_lines(text)

    # Additional cleaning
    text = clean_sinhala_text(text)
    
    return text


def remove_boilerplate_lines(text: str) -> str:
    """Remove obvious navigation and page-chrome lines from extracted text."""
    if not text:
        return ""

    lines = [line.strip() for line in text.splitlines()]
    cleaned_lines = []
    skip_patterns = [
        r'^home$',
        r'^main page$',
        r'^Address',
        r'^E-Mail',
        r'^Fax',
        r'^நில்ல் தமிழ்',
        r'^Telephone',
        r'^contact us$',
        r'^search$',
        r'^menu$',
        r'^skip to content$',
        r'^department of agriculture sri lanka$',
        r'^telephone\b',
        r'^email\b',
        r'^office address\b',
        r'^facebook\b',
        r'^twitter\b',
        r'^youtube\b',
        r'^instagram\b',
        r'^english$',
        r'^sinhala$',
        r'^tamil$',
    ]

    for line in lines:
        if not line:
            continue
        lowered = line.lower()
        if any(re.search(pattern, lowered, re.IGNORECASE) for pattern in skip_patterns):
            continue
        if len(line) <= 2:
            continue
        cleaned_lines.append(line)

    cleaned_text = "\n".join(cleaned_lines)
    cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)
    return cleaned_text.strip()


def load_web_content(urls: List[str], timeout: int = 10) -> List[Document]:
    """
    Load web content from URLs using WebBaseLoader.
    Handles multiple URLs with error handling.
    
    Args:
        urls: List of website URLs to load
        timeout: Request timeout in seconds
        
    Returns:
        List of Document objects with cleaned content
    """
    documents = []
    
    for url in urls:
        try:
            print(f"Loading: {url}")
            
            # Fetch content with headers to mimic browser
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            
            # Extract clean text from HTML
            clean_text = extract_text_from_html(response.content)
            
            if len(clean_text) > 50:  # Only include if substantial content
                doc = Document(
                    page_content=clean_text,
                    metadata={
                        "source": url,
                        "language": "mixed"  # Will contain both Sinhala and English
                    }
                )
                documents.append(doc)
                print(f"✓ Loaded {len(clean_text)} characters from {url}")
            else:
                print(f"⚠ Skipped {url} - insufficient content")
                
        except requests.exceptions.RequestException as e:
            print(f"✗ Error loading {url}: {str(e)}")
            continue
        except Exception as e:
            print(f"✗ Processing error for {url}: {str(e)}")
            continue
    
    return documents


def chunk_documents(documents: List[Document], 
                   chunk_size: int = 800, 
                   chunk_overlap: int = 200) -> List[Document]:
    """
    Split documents into chunks for embedding.
    Optimized for content with mixed Sinhala/English text.
    
    Args:
        documents: List of documents to chunk
        chunk_size: Size of each chunk
        chunk_overlap: Overlap between chunks
        
    Returns:
        List of chunked documents
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",      # Paragraph breaks (most important)
            "\n",        # Line breaks
            "။",        # Sinhala full stop
            ".",         # English full stop
            "? ",        # Questions
            "! ",        # Exclamation
            ", ",        # Commas
            " ",         # Words
            ""           # Characters as fallback
        ],
        length_function=len,
        is_separator_regex=False
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # Filter out very short chunks
    valid_chunks = [
        chunk for chunk in chunks 
        if len(chunk.page_content.strip()) > 30
    ]
    
    print(f"Created {len(valid_chunks)} chunks from {len(documents)} documents")
    
    return valid_chunks


# Example usage
if __name__ == "__main__":
    # Example websites for agricultural knowledge base
    urls = [
        "https://doa.gov.lk/field-crops-bigonion-si/",
        "https://doa.gov.lk/hordi-crop-tomato/",
    ]
    
    # Load and process
    documents = load_web_content(urls)
    chunks = chunk_documents(documents)
    print(f"Total chunks ready for translation and embedding: {len(chunks)}")
