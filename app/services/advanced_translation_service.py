
from typing import Optional
import os
import re
import unicodedata
from deep_translator import GoogleTranslator
from transformers import pipeline


MAX_TRANSLATION_CHARS = 4000


class SinhalaTranslator:
    """
    Advanced translator for Sinhala text with quality assurance.
    Handles text preprocessing and fallback mechanisms.
    """
    
    def __init__(self):
        """Initialize translator with fallback models."""
        self.google_translator = GoogleTranslator(source='si', target='en')
        self.huggingface_model_name = os.getenv("TRANSLATION_HF_MODEL", "Helsinki-NLP/opus-mt-si-en")
        self.huggingface_translator = None
        self.huggingface_load_failed = False

    def get_huggingface_translator(self):
        """Load the Hugging Face translator only when needed."""
        if self.huggingface_translator or self.huggingface_load_failed:
            return self.huggingface_translator

        try:
            self.huggingface_translator = pipeline(
                "translation",
                model=self.huggingface_model_name
            )
        except Exception as e:
            print(f"HuggingFace model not available: {e}")
            self.huggingface_load_failed = True
            self.huggingface_translator = None

        return self.huggingface_translator

    def split_text_for_translation(self, text: str, max_chars: int = MAX_TRANSLATION_CHARS) -> list:
        """Split long text into chunks that stay under common translation limits."""
        if not text:
            return []

        sentences = re.split(r'(?<=[.!?。！？])\s+|(?<=[\u0964\u0DF4])\s+|\n+', text)
        chunks = []
        current_chunk = ""

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if len(sentence) > max_chars:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""

                start = 0
                while start < len(sentence):
                    chunks.append(sentence[start:start + max_chars].strip())
                    start += max_chars
                continue

            candidate = f"{current_chunk} {sentence}".strip() if current_chunk else sentence
            if len(candidate) <= max_chars:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        return [chunk for chunk in chunks if chunk]

    def translate_text_in_chunks(self, text: str, translator_fn) -> Optional[str]:
        """Translate text chunk by chunk and merge the results."""
        chunks = self.split_text_for_translation(text)
        if not chunks:
            return None

        translated_chunks = []
        for chunk in chunks:
            translated_chunk = translator_fn(chunk)
            if not translated_chunk:
                return None
            translated_chunks.append(translated_chunk.strip())

        return " ".join(part for part in translated_chunks if part).strip()
    
    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text before translation.
        Fixes common Sinhala text issues.
        """
        if not text:
            return ""
        
        # Unicode normalization (CRITICAL for Sinhala)
        text = unicodedata.normalize("NFKC", text)
        
        # Remove invisible characters
        text = re.sub(r'[\u200B-\u200D\uFEFF]', '', text)
        
        # Fix spacing around punctuation
        text = re.sub(r'\s+([,.])', r'\1', text)
        text = re.sub(r'([,.])\s*', r'\1 ', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def is_sinhala_text(self, text: str) -> bool:
        """Check if text contains Sinhala characters."""
        sinhala_range = re.compile(r'[\u0D80-\u0DFF]')
        return bool(sinhala_range.search(text))
    
    def detect_language(self, text: str) -> str:
        """Detect language of text."""
        # Check for Sinhala characters
        if self.is_sinhala_text(text):
            return "sinhala"
        # Check for English (Latin characters)
        if re.search(r'[a-zA-Z]', text):
            return "english"
        return "unknown"
    
    def translate_with_google(self, text: str) -> Optional[str]:
        """Translate using Google Translator."""
        try:
            if len(text) <= MAX_TRANSLATION_CHARS:
                return self.google_translator.translate(text)

            return self.translate_text_in_chunks(text, self.google_translator.translate)
        except Exception as e:
            print(f"Google translation failed: {e}")
            return None
    
    def translate_with_huggingface(self, text: str) -> Optional[str]:
        """Translate using HuggingFace model (if available)."""
        translator = self.get_huggingface_translator()
        if not translator:
            return None
        
        try:
            # Split into sentences for better translation
            def translate_chunk(chunk: str) -> Optional[str]:
                result = translator(chunk, max_length=512)
                if result and isinstance(result, list) and len(result) > 0:
                    return result[0].get('translation_text', chunk)
                return None

            return self.translate_text_in_chunks(text, translate_chunk)
        except Exception as e:
            print(f"HuggingFace translation failed: {e}")
            return None
    
    def translate_to_english(self, text: str, use_fallback: bool = True) -> str:
        """
        Translate Sinhala text to English with quality assurance.
        
        Args:
            text: Input text to translate
            use_fallback: Use fallback translation method if primary fails
            
        Returns:
            Translated text or original if translation fails
        """
        if not text or len(text.strip()) < 3:
            return text
        
        # Preprocess
        preprocessed = self.preprocess_text(text)
        language = self.detect_language(preprocessed)
        
        # If already English, return as-is
        if language == "english":
            return preprocessed
        
        # If not Sinhala, return preprocessed
        if language != "sinhala":
            return preprocessed
        
        # Try primary translation (Google)
        translated = self.translate_with_google(preprocessed)
        
        if translated and len(translated.strip()) > 0:
            # Quality check: ensure translation happened
            if translated.lower() != preprocessed.lower():
                print(f"✓ Translated: {preprocessed[:50]}... → {translated[:50]}...")
                return translated
        
        # Fallback: Try HuggingFace model
        if use_fallback:
            translated = self.translate_with_huggingface(preprocessed)
            if translated and len(translated.strip()) > 0:
                print(f"✓ HF Translated: {preprocessed[:50]}... → {translated[:50]}...")
                return translated
        
        # Final fallback: return preprocessed text
        print(f"⚠ Translation failed, returning preprocessed text")
        return preprocessed
    
    def translate_to_sinhala(self, text: str) -> str:
   
        if not text or len(text.strip()) < 3:
            return text
        
        try:
            translated = GoogleTranslator(source='en', target='si').translate(text)
            if translated and len(translated.strip()) > 0:
                return translated
            return text
        except Exception as e:
            print(f"Google translation to Sinhala failed: {e}")
            return text
        
    
    def batch_translate(self, texts: list, max_batch_size: int = 10) -> list:
        """
        Translate multiple texts with error handling.
        
        Args:
            texts: List of texts to translate
            max_batch_size: Maximum texts to process together
            
        Returns:
            List of translated texts
        """
        translated = []
        
        for i, text in enumerate(texts):
            try:
                result = self.translate_to_english(text)
                translated.append(result)
                
                if (i + 1) % max_batch_size == 0:
                    print(f"Processed {i + 1}/{len(texts)} texts")
            except Exception as e:
                print(f"Error translating text {i}: {e}")
                translated.append(text)  # Keep original on error
        
        return translated


# Global translator instance
_translator = None

def get_translator() -> SinhalaTranslator:
    """Get or create the translator instance."""
    global _translator
    if _translator is None:
        _translator = SinhalaTranslator()
    return _translator


def translate_to_english(text: str) -> str:
    """Convenience function to translate text to English."""
    translator = get_translator()
    return translator.translate_to_english(text)


def translate_document_list(documents: list) -> list:
    """
    Translate a list of LangChain documents.
    
    Args:
        documents: List of Document objects with page_content
        
    Returns:
        List of documents with translated page_content
    """
    translator = get_translator()
    translated_docs = []
    
    for doc in documents:
        translated_content = translator.translate_to_english(doc.page_content)
        
        # Create new document with translated content
        from langchain_core.documents import Document
        translated_doc = Document(
            page_content=translated_content,
            metadata={
                **doc.metadata,
                "original_language": "sinhala" if translator.is_sinhala_text(doc.page_content) else "mixed",
                "translated": True
            }
        )
        translated_docs.append(translated_doc)
    
    return translated_docs


if __name__ == "__main__":
    # Test the translator
    translator = get_translator()
    
    test_sinhala = " මුහුදු මට්ටමේ සිට මීටර් 2000 දක්වා වූ ප‍්‍රදේශයන්හි වගා කළ හැකි බෝගයකි. නමුත් වගා කාල සීමාව තුල දී ලැබෙන වර්ෂාපතනය මි.මී. 750 ක් නොඉක්මවිය යුතුය. වගාවේ ආරම්භයේදී මෙන්ම අවසාන කාල සීමාවේදී ද තද වර්ෂාව පැවතීම සුදුසු නොවේ. වායුගෝලීය තෙතමනය 70% ට වඩා වැඩි වූ විට දිලීර රෝග වලින් වගාවට විශාල වශයෙන් හානි සිදු වේ."  # Example Sinhala text
    result = translator.translate_to_english(test_sinhala)
    #print(f"Original: {test_sinhala}")
    print(f"Translated: {result}")
