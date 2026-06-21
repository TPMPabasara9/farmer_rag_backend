"""
Knowledge Base Orchestration Service
Unified pipeline for web content → metadata enrichment → translation → embedding → storage
"""

from typing import List, Dict
from langchain_core.documents import Document
from app.services.web_content_service import load_web_content, chunk_documents
from app.services.metadata_service import (
    enrich_documents,
    enrich_chunks,
    update_translation_metadata
)
from app.services.advanced_translation_service import translate_document_list
from app.services.advanced_vector_service import get_vector_manager


class KnowledgeBaseOrchestrator:
    """
    Orchestrates the complete pipeline:
    1. Load web content
    2. Clean and normalize text
    3. Enrich with metadata
    4. Chunk documents
    5. Translate Sinhala → English
    6. Create embeddings
    7. Store in vector database
    """
    
    def __init__(self):
        """Initialize orchestrator with services."""
        self.vector_manager = get_vector_manager()
    
    def process_web_urls(self,
                        urls: List[str],
                        chunk_size: int = 800,
                        chunk_overlap: int = 200,
                        translate: bool = True) -> Dict:
        """
        Complete pipeline: Load URLs → Enrich Metadata → Chunk → Translate → Embed.
        
        Args:
            urls: List of URLs to process
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks
            translate: Whether to translate to English
        
        Returns:
            Dictionary with pipeline results and statistics
        """
        try:
            print("=" * 60)
            print("KNOWLEDGE BASE INGESTION PIPELINE")
            print("=" * 60)
            
            # Step 1: Load web content
            print("\n[1/5] Loading web content from URLs...")
            documents = load_web_content(urls)
            
            if not documents:
                return {
                    "status": "error",
                    "message": "No documents loaded from URLs",
                    "urls_processed": len(urls)
                }
            
            print(f"✓ Loaded {len(documents)} documents")
            
            # Step 2: Enrich documents with metadata
            print("\n[2/5] Enriching documents with metadata...")
            documents = enrich_documents(documents, source_type="website")
            print(f"✓ Enriched {len(documents)} documents with metadata")
            
            # Step 3: Chunk documents
            print("\n[3/5] Chunking documents...")
            chunks = chunk_documents(
                documents,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            
            if not chunks:
                return {
                    "status": "error",
                    "message": "No chunks created",
                    "documents_loaded": len(documents)
                }
            
            print(f"✓ Created {len(chunks)} chunks")
            
            # Step 4: Enrich chunks with indexing
            print("\n[4/5] Indexing chunks...")
            chunks = enrich_chunks(chunks, preserve_parent_metadata=True)
            print(f"✓ Indexed {len(chunks)} chunks")

            # Step 5: Translate chunks to English
            if translate:
                print("\n[5/5] Translating chunks to English...")
                chunks = translate_document_list(chunks)
                chunks = update_translation_metadata(chunks, translated=True, confidence=0.95)
                print(f"✓ Translated {len(chunks)} chunks")
            else:
                print("\n[5/5] Skipping translation (translate=False)")
            
            # Step 6: Store in vector database
            print("\n[6/6] Creating embeddings and storing in vector database...")
            result = self.vector_manager.add_documents(chunks)
            
            print("\n" + "=" * 60)
            if result["status"] == "success":
                print("✓ PIPELINE COMPLETED SUCCESSFULLY")
            else:
                print(f"✗ PIPELINE FAILED: {result.get('message', 'Unknown error')}")
            print("=" * 60)
            
            return {
                "status": "success",
                "pipeline_steps": {
                    "urls_loaded": len(urls),
                    "documents_loaded": len(documents),
                    "metadata_enriched": True,
                    "translated": translate,
                    "chunks_created": len(chunks),
                    "embeddings_stored": result.get("documents_added", 0)
                },
                "total_urls": len(urls),
                "total_chunks": len(chunks)
            }
            
        except Exception as e:
            import traceback
            print(f"\n✗ Pipeline error: {e}")
            print(traceback.format_exc())
            return {
                "status": "error",
                "message": str(e),
                "traceback": traceback.format_exc()
            }
    
    def process_documents(self,
                         documents: List[Document],
                         chunk_size: int = 800,
                         chunk_overlap: int = 200,
                         translate: bool = True,
                         source_type: str = "document") -> Dict:
        """
        Process pre-loaded documents (for PDFs or other sources).
        
        Args:
            documents: List of Document objects
            chunk_size: Size of document chunks
            chunk_overlap: Overlap between chunks
            translate: Whether to translate to English
            source_type: Type of source ("pdf", "document", etc.)
            
        Returns:
            Pipeline results
        """
        try:
            print("=" * 60)
            print("DOCUMENT PROCESSING PIPELINE")
            print("=" * 60)
            
            # Step 1: Enrich documents with metadata
            print("\n[1/4] Enriching documents with metadata...")
            documents = enrich_documents(documents, source_type=source_type)
            print(f"✓ Enriched {len(documents)} documents")
            
            # Step 2: Chunk documents
            print("\n[2/4] Chunking documents...")
            chunks = chunk_documents(
                documents,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            
            if not chunks:
                return {
                    "status": "error",
                    "message": "No chunks created"
                }
            
            print(f"✓ Created {len(chunks)} chunks")
            
            # Step 3: Enrich chunks with indexing
            print("\n[3/4] Indexing chunks...")
            chunks = enrich_chunks(chunks, preserve_parent_metadata=True)
            print(f"✓ Indexed {len(chunks)} chunks")

            # Step 4: Translate chunks
            if translate:
                print("\n[4/4] Translating to English...")
                chunks = translate_document_list(chunks)
                chunks = update_translation_metadata(chunks, translated=True, confidence=0.95)
                print(f"✓ Translated {len(chunks)} chunks")
            else:
                print("\n[4/4] Skipping translation (translate=False)")
            
            # Step 5: Store embeddings
            print("\n[5/5] Creating embeddings and storing...")
            result = self.vector_manager.add_documents(chunks)
            
            print("\n" + "=" * 60)
            if result["status"] == "success":
                print("✓ PIPELINE COMPLETED SUCCESSFULLY")
            else:
                print(f"✗ PIPELINE FAILED: {result.get('message', 'Unknown error')}")
            print("=" * 60)
            
            return {
                "status": "success",
                "pipeline_steps": {
                    "documents_processed": len(documents),
                    "metadata_enriched": True,
                    "translated": translate,
                    "chunks_created": len(chunks),
                    "embeddings_stored": result.get("documents_added", 0)
                }
            }
            
        except Exception as e:
            import traceback
            print(f"\n✗ Pipeline error: {e}")
            return {
                "status": "error",
                "message": str(e),
                "traceback": traceback.format_exc()
            }


# Global orchestrator instance
_orchestrator = None

def get_orchestrator() -> KnowledgeBaseOrchestrator:
    """Get or create orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = KnowledgeBaseOrchestrator()
    return _orchestrator


# Convenience functions
def ingest_web_urls(urls: List[str]) -> Dict:
    """Ingest web URLs into knowledge base."""
    orchestrator = get_orchestrator()
    return orchestrator.process_web_urls(urls)


def ingest_documents(documents: List[Document], source_type: str = "document") -> Dict:
    """Ingest pre-loaded documents into knowledge base."""
    orchestrator = get_orchestrator()
    return orchestrator.process_documents(documents, source_type=source_type)


if __name__ == "__main__":
    # Example usage
    urls = [
        "https://doa.gov.lk/hordi-crop-beet-root/",
        
    ]
    
    orchestrator = get_orchestrator()
    result = orchestrator.process_web_urls(urls)
    print("\nFinal Result:", result)
