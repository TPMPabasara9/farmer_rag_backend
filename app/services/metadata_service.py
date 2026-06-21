
import hashlib
import uuid
from typing import List, Dict, Optional
from datetime import datetime
from urllib.parse import urlparse
from langchain_core.documents import Document


class MetadataEnricher:

    
    # Crop keywords mapping
    CROP_KEYWORDS = {
        'rice': ['rice', 'paddy', 'oryza'],
        'tomato': ['tomato', 'tomatoes', 'lycopersicon'],
        'carrot': ['carrot', 'carrots', 'daucus'],
        'onion': ['red-onion', 'onion', 'onions', 'allium'],
        'beet-root': ['beet', 'beetroot', 'beet-root', 'beta vulgaris'],
        'potato': ['potato', 'potatoes', 'solanum'],
        'chilli': ['chilli', 'chili', 'chillies', 'capsicum'],
        'cabbage': ['cabbage', 'brassica'],
        'lettuce': ['lettuce', 'lactuca'],
        'cucumber': ['cucumber', 'cucumbers', 'cucumis'],
        'squash': ['squash', 'pumpkin', 'cucurbita'],
        'beans': ['bean', 'beans', 'phaseolus'],
        'peas': ['pea', 'peas', 'pisum'],
        'corn': ['corn', 'maize', 'zea mays'],
        'groudnut':['groundnut'],
    }
    
    # Topic keywords mapping
    TOPIC_KEYWORDS = {
        'planting': ['plant', 'sow', 'sowing', 'seed', 'seeding', 'transplant', 'nursery'],
        'cultivation': ['cultivated','cultivate'],
        'pest_control': ['pest', 'insect', 'disease', 'fungal', 'bacterial', 'spray', 'pesticide', 'organic'],
        'harvesting': ['harvest', 'picking', 'collect', 'mature', 'ripening', 'yield'],
        'storage': ['storage', 'store', 'preservation', 'keeping', 'shelf life', 'post-harvest'],
        'fertilizer': ['fertilizer', 'manure', 'nitrogen', 'phosphorus', 'potassium', 'nutrient'],
        'irrigation': ['irrigation', 'water', 'watering', 'moisture', 'drainage'],
        'soil': ['soil', 'loam', 'clay', 'sandy', 'ph', 'compost', 'amendment'],
    }
    
    # Category mapping
    CATEGORY_KEYWORDS = {
        'crops': ['crop', 'cultivation', 'farming', 'planting', 'harvest', 'yield', 'variety', 'seed', 'plant'],
        'pest_management': ['pest', 'disease', 'insect', 'control', 'spray', 'organic', 'fungicide', 'pesticide'],
        'soil_health': ['soil', 'nutrient', 'fertilizer', 'manure', 'compost', 'amendment', 'ph'],
        'machinery': ['machine', 'equipment', 'tractor', 'tool', 'implement', 'mechanical'],
        'market': ['market', 'price', 'selling', 'buyer', 'export', 'trade', 'economic'],
        'water': ['water', 'irrigation', 'drainage', 'moisture', 'rainfall', 'canal'],
    }
    
    def __init__(self):
        """Initialize metadata enricher."""
        pass
    
    def enrich_documents(self, 
                        documents: List[Document],
                        source_type: str = "website") -> List[Document]:
        """
        Enrich documents with comprehensive metadata.
        
        Args:
            documents: List of Document objects to enrich
            source_type: Type of source ("website", "pdf", "document")
            
        Returns:
            List of documents with enriched metadata
        """
        enriched_docs = []
        
        for doc in documents:
            enriched_metadata = self._enrich_single_document(
                doc,
                source_type=source_type
            )
            doc.metadata.update(enriched_metadata)
            enriched_docs.append(doc)
        
        return enriched_docs
    
    def _enrich_single_document(self,
                               doc: Document,
                               source_type: str = "website") -> Dict:
        """
        Extract and enrich metadata for a single document.
        """
        enriched = {}
        
        # Source information
        if "source" in doc.metadata:
            enriched["source_type"] = source_type
            enriched["domain"] = self._extract_domain(doc.metadata["source"])
        else:
            enriched["source_type"] = source_type
            enriched["domain"] = "unknown"
        
        # Content classification
        content = doc.page_content.lower()
        enriched["category"] = self._classify_category(content)
        enriched["crop"] = self._identify_crop(content)
        enriched["topic"] = self._identify_topic(content)
        
        # Content metadata
        enriched["content_length"] = len(doc.page_content)
        enriched["language_original"] = doc.metadata.get("language", "mixed")
        enriched["translated"] = False  # Will be updated after translation
        enriched["confidence"] = 1.0  # Will be updated after translation
        
        # Processing metadata
        enriched["ingestion_date"] = datetime.utcnow().isoformat()
        enriched["document_id"] = str(uuid.uuid4())
        enriched["hash"] = self._compute_content_hash(doc.page_content)
        
        # Agricultural context (default values, can be enriched further)
        enriched["climate_zone"] = "tropical"  # Sri Lanka context
        enriched["season"] = ["wet", "dry"]
        # enriched["soil_type"] = ["loam", "clay", "sandy"]
        
        return enriched
    
    def enrich_chunks(self,
                     chunks: List[Document],
                     preserve_parent_metadata: bool = True) -> List[Document]:

        
        # Group chunks by source document
        chunks_by_source = {}
        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown")
            if source not in chunks_by_source:
                chunks_by_source[source] = []
            chunks_by_source[source].append(chunk)
        
        enriched_chunks = []
        
        for source, source_chunks in chunks_by_source.items():
            for idx, chunk in enumerate(source_chunks, 1):
                chunk.metadata["chunk_index"] = idx
                chunk.metadata["chunk_total"] = len(source_chunks)
                
                if not preserve_parent_metadata:
                    # Re-enrich each chunk
                    enriched_metadata = self._enrich_single_document(chunk)
                    chunk.metadata.update(enriched_metadata)
                
                enriched_chunks.append(chunk)
        
        return enriched_chunks
    
    def update_translation_metadata(self,
                                   chunks: List[Document],
                                   translated: bool = True,
                                   confidence: float = 0.95) -> List[Document]:

        for chunk in chunks:
            chunk.metadata["translated"] = translated
            chunk.metadata["confidence"] = confidence
        
        return chunks
    
    def _extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.replace("www.", "")
            return domain
        except:
            return "unknown"
    
    def _classify_category(self, content: str) -> str:
        """Classify document into main category."""
        max_matches = 0
        best_category = "crops"  # default
        
        for category, keywords in self.CATEGORY_KEYWORDS.items():
            matches = sum(1 for kw in keywords if kw in content)
            if matches > max_matches:
                max_matches = matches
                best_category = category
        
        return best_category
    
    def _identify_crop(self, content: str) -> Optional[str]:
        """Identify crop mentioned in content."""
        for crop, keywords in self.CROP_KEYWORDS.items():
            if any(kw in content for kw in keywords):
                return crop
        return None
    
    def _identify_topic(self, content: str) -> Optional[str]:
        """Identify main topic of content."""
        max_matches = 0
        best_topic = None
        
        for topic, keywords in self.TOPIC_KEYWORDS.items():
            matches = sum(1 for kw in keywords if kw in content)
            if matches > max_matches:
                max_matches = matches
                best_topic = topic
        
        return best_topic
    
    def _compute_content_hash(self, content: str) -> str:
        """Compute SHA-256 hash of content for deduplication."""
        return hashlib.sha256(content.encode()).hexdigest()


# Global enricher instance
_enricher = None

def get_metadata_enricher() -> MetadataEnricher:
    """Get or create the metadata enricher instance."""
    global _enricher
    if _enricher is None:
        _enricher = MetadataEnricher()
    return _enricher


def enrich_documents(documents: List[Document],
                    source_type: str = "website") -> List[Document]:
    """Convenience function to enrich documents."""
    enricher = get_metadata_enricher()
    return enricher.enrich_documents(documents, source_type=source_type)


def enrich_chunks(chunks: List[Document],
                 preserve_parent_metadata: bool = True) -> List[Document]:
    """Convenience function to enrich chunks."""
    enricher = get_metadata_enricher()
    return enricher.enrich_chunks(chunks, preserve_parent_metadata=preserve_parent_metadata)


def update_translation_metadata(chunks: List[Document],
                               translated: bool = True,
                               confidence: float = 0.95) -> List[Document]:
    """Convenience function to update translation metadata."""
    enricher = get_metadata_enricher()
    return enricher.update_translation_metadata(chunks, translated=translated, confidence=confidence)

if __name__ == "__main__":
    # Example usage
    sample_doc = Document(
        page_content=" Although bean is mainly cultivated in Up Country Intermediate Zone, it can also be cultivated in Up Country Wet Zone. Bean varieties can be categorized into two types based on their growth habit as vine types or “pole bean” and bush types or “Bush bean”. Vine types are the most popular among farmers and consumers as well. Pole bean varieties grow continuously and need supports (stakes) to grow upright. Pods are bigger in size and light in color. Bush beans doesn’t produce much yield and pods are dark green",
        metadata={"source": "https://example.com/rice-guide", "language": "english"}
    )
    
    enriched_docs = enrich_documents([sample_doc])
    print(enriched_docs[0].metadata)
