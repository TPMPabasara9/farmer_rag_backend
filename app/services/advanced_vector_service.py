
from typing import List, Optional, Dict
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
import os


class VectorEmbeddingManager:
 
    
    def __init__(self, 
                 persist_directory: str = "app/chormadb",
                 model_name: str = "all-MiniLM-L6-v2",
                 device: str = "cpu"):
  
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize embedding model
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True}
        )
        
        # Initialize Chroma vector store
        self.vector_store = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embedding_model,
            collection_name="documents"
        )
    
    def add_documents(self, documents: List[Document], batch_size: int = 100) -> Dict:

        if not documents:
            return {"status": "error", "message": "No documents provided"}
        
        # Filter empty documents
        valid_docs = [
            doc for doc in documents
            if doc.page_content and len(doc.page_content.strip()) > 10
        ]
        
        if not valid_docs:
            return {"status": "error", "message": "All documents are empty"}
        
        try:
            # Add in batches to avoid memory issues
            added_count = 0
            for i in range(0, len(valid_docs), batch_size):
                batch = valid_docs[i:i + batch_size]
                self.vector_store.add_documents(batch)
                added_count += len(batch)
                print(f"Added {added_count}/{len(valid_docs)} documents")
            
            # Persist to disk
            self.vector_store.persist()
            
            return {
                "status": "success",
                "documents_added": added_count,
                "total_documents": len(valid_docs)
            }
        except Exception as e:
            print(f"Error adding documents: {e}")
            return {"status": "error", "message": str(e)}
    
    def search_semantic(self, 
                       query: str, 
                       k: int = 2,
                       ) -> List[Dict]:
  
        try:
            # Perform similarity search with scores
            results = self.vector_store.similarity_search_with_score(query, k=k)

            # Convert all results first, then apply the threshold.
            # Chroma returns distances, so lower is better.
            scored_results = [
                {
                    "doc_id": doc.metadata.get("id", None),
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score,
                    "relevance": "high" if score < 0.5 else "medium" if score < 0.7 else "low"
                }
                for doc, score in results
            ]

        

            if scored_results:
                return scored_results[:k]

        except Exception as e:
            print(f"Search error: {e}")
            return []
    
    def search_metadata(self, 
                       metadata_filter: Dict,
                       k: int = 10) -> List[Document]:
        """
        Search documents by metadata.
        
        Args:
            metadata_filter: Dictionary of metadata to filter by
            k: Maximum results to return
            
        Returns:
            List of documents matching metadata
        """
        try:
            # Use Chroma's metadata filter
            results = self.vector_store.get(
                where=metadata_filter,
                limit=k
            )
            
            documents = []
            for i, content in enumerate(results.get('documents', [])):
                doc = Document(
                    page_content=content,
                    metadata=results['metadatas'][i] if results.get('metadatas') else {}
                )
                documents.append(doc)
            
            return documents
        except Exception as e:
            print(f"Metadata search error: {e}")
            return []
    
    def hybrid_search(self, 
                     query: str,
                     metadata_filter: Optional[Dict] = None,
                     k: int = 5) -> List[Dict]:
        """
        Hybrid search combining semantic and metadata filtering.
        
        Args:
            query: Search query
            metadata_filter: Optional metadata to filter by
            k: Number of results
            
        Returns:
            List of relevant documents
        """
        try:
            if metadata_filter:
                results = self.vector_store.similarity_search_with_score(
                    query, 
                    k=k*2,  # Get more to filter
                    filter=metadata_filter
                )
            else:
                results = self.vector_store.similarity_search_with_score(query, k=k)
            
            return [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score
                }
                for doc, score in results[:k]
            ]
        except Exception as e:
            print(f"Hybrid search error: {e}")
            return []
        
    
    def search_by_crop(self,
                      crop: str,
                      k: int = 10) -> List[Dict]:
        """
        Search documents by crop type.
        
        Args:
            crop: Crop name (e.g., "rice", "tomato")
            k: Maximum results
            
        Returns:
            List of documents matching crop
        """
        try:
            results = self.vector_store.get(
                where={"crop": crop},
                limit=k
            )
            
            documents = []
            for i, content in enumerate(results.get('documents', [])):
                doc_info = {
                    "doc_id": results['ids'][i] if results.get('ids') else None,
                    "content": content,
                    "metadata": results['metadatas'][i] if results.get('metadatas') else {},
                    "crop": crop
                }
                documents.append(doc_info)
            
            return documents
        except Exception as e:
            print(f"Error searching by crop: {e}")
            return []
    
    def search_by_category(self,
                          category: str,
                          k: int = 10) -> List[Dict]:
        """
        Search documents by category.
        
        Args:
            category: Category name (crops, pest_management, soil_health, etc.)
            k: Maximum results
            
        Returns:
            List of documents in category
        """
        try:
            results = self.vector_store.get(
                where={"category": category},
                limit=k
            )
            
            documents = []
            for i, content in enumerate(results.get('documents', [])):
                doc_info = {
                    "doc_id": results['ids'][i] if results.get('ids') else None,
                    "content": content,
                    "metadata": results['metadatas'][i] if results.get('metadatas') else {},
                    "category": category
                }
                documents.append(doc_info)
            
            return documents
        except Exception as e:
            print(f"Error searching by category: {e}")
            return []
    
    def search_by_topic(self,
                       topic: str,
                       k: int = 10) -> List[Dict]:
        """
        Search documents by topic.
        
        Args:
            topic: Topic name (planting, pest_control, harvesting, etc.)
            k: Maximum results
            
        Returns:
            List of documents with topic
        """
        try:
            results = self.vector_store.get(
                where={"topic": topic},
                limit=k
            )
            
            documents = []
            for i, content in enumerate(results.get('documents', [])):
                doc_info = {
                    "doc_id": results['ids'][i] if results.get('ids') else None,
                    "content": content,
                    "metadata": results['metadatas'][i] if results.get('metadatas') else {},
                    "topic": topic
                }
                documents.append(doc_info)
            
            return documents
        except Exception as e:
            print(f"Error searching by topic: {e}")
            return []
    
    def search_by_domain(self,
                        domain: str,
                        k: int = 10) -> List[Dict]:
        """
        Search documents by source domain.
        
        Args:
            domain: Domain name (e.g., "doa.gov.lk")
            k: Maximum results
            
        Returns:
            List of documents from domain
        """
        try:
            results = self.vector_store.get(
                where={"domain": domain},
                limit=k
            )
            
            documents = []
            for i, content in enumerate(results.get('documents', [])):
                doc_info = {
                    "doc_id": results['ids'][i] if results.get('ids') else None,
                    "content": content,
                    "metadata": results['metadatas'][i] if results.get('metadatas') else {},
                    "domain": domain
                }
                documents.append(doc_info)
            
            return documents
        except Exception as e:
            print(f"Error searching by domain: {e}")
            return []
    
    def search_advanced(self,
                       query: Optional[str] = None,
                       crop: Optional[str] = None,
                       category: Optional[str] = None,
                       topic: Optional[str] = None,
                       domain: Optional[str] = None,
                       translated: Optional[bool] = None,
                       k: int = 10) -> List[Dict]:
        """
        Advanced search combining semantic and metadata filters.
        
        Args:
            query: Semantic search query
            crop: Filter by crop
            category: Filter by category
            topic: Filter by topic
            domain: Filter by source domain
            translated: Filter by translation status
            k: Number of results
            
        Returns:
            List of matching documents
        """
        try:
            # Build metadata filter dictionary
            where_filter = {}
            if crop:
                where_filter["crop"] = crop
            if category:
                where_filter["category"] = category
            if topic:
                where_filter["topic"] = topic
            if domain:
                where_filter["domain"] = domain
            if translated is not None:
                where_filter["translated"] = translated
            
            # If we have metadata filters but no query, do metadata-only search
            if where_filter and not query:
                results = self.vector_store.get(
                    where=where_filter,
                    limit=k
                )
                
                documents = []
                for i, content in enumerate(results.get('documents', [])):
                    doc_info = {
                        "doc_id": results['ids'][i] if results.get('ids') else None,
                        "content": content,
                        "metadata": results['metadatas'][i] if results.get('metadatas') else {},
                        "search_type": "metadata_only"
                    }
                    documents.append(doc_info)
                
                return documents
            
            # If we have a query, do semantic search with optional metadata filter
            if query:
                if where_filter:
                    results = self.vector_store.similarity_search_with_score(
                        query,
                        k=k*2,  # Get more to filter
                        filter=where_filter
                    )
                else:
                    results = self.vector_store.similarity_search_with_score(
                        query,
                        k=k
                    )
                
                return [
                    {
                        "doc_id": doc.metadata.get("id", None),
                        "content": doc.page_content,
                        "metadata": doc.metadata,
                        "score": score,
                        "relevance": "high" if score < 0.5 else "medium" if score < 0.7 else "low",
                        "search_type": "semantic_with_filter" if where_filter else "semantic"
                    }
                    for doc, score in results[:k]
                ]
            
            return []
            
        except Exception as e:
            print(f"Advanced search error: {e}")
            return []
    
    def get_document_by_url(self, url: str) -> List[Document]:
        """
        Retrieve documents by their source URL.
        Returns all chunks from the same source URL.
        
        Args:
            url: Source URL to search for
            
        Returns:
            List of Document objects from the URL
        """
        try:
            # Try direct Chroma query first with different filter formats
            # Get all documents and filter in Python for reliability
            all_results = self.vector_store.get()
            
            documents = []
            if all_results and all_results.get('documents'):
                for i, content in enumerate(all_results.get('documents', [])):
                    metadata = all_results['metadatas'][i] if all_results.get('metadatas') else {}
                    
                    # Match by source URL - handle various URL encodings/formats
                    source = metadata.get('source', '')
                    if source == url or source.rstrip('/') == url.rstrip('/'):
                        doc = Document(
                            page_content=content,
                            metadata=metadata
                        )
                        documents.append(doc)
            
            return documents
            
        except Exception as e:
            print(f"Error retrieving documents by URL: {e}")
            print(f"URL searched: {url}")
            return []


    def get_document_by_id(self, doc_id: str) -> Optional[Document]:
        """Retrieve a document by its ID."""
        try:
            result = self.vector_store.get(ids=[doc_id])
            if result and result.get('documents'):
                return Document(
                    page_content=result['documents'][0],
                    metadata=result['metadatas'][0] if result.get('metadatas') else {}
                )
            return None
        except Exception as e:
            print(f"Error retrieving document by ID: {e}")
            return None
        
    def get_details_of_all_documents(self) -> List[Dict]:
        """Get content and metadata of all documents in the vector store."""
        try:
            result = self.vector_store.get()
            documents = []
            for i, content in enumerate(result.get('documents', [])):
                doc_info = {
                    "doc_id": result['ids'][i] if result.get('ids') else None,
                    "content": content,
                    "metadata": result['metadatas'][i] if result.get('metadatas') else {}
                }
                documents.append(doc_info)
            return documents
        except Exception as e:
            print(f"Error getting all document details: {e}")
            return []
    
    def get_stats(self) -> Dict:
        """Get vector database statistics."""
        try:
            collection = self.vector_store._collection
            count = collection.count()
            
            return {
                "total_documents": count,
                "persist_directory": self.persist_directory,
                "embedding_model": "all-MiniLM-L6-v2",
                "vector_dimension": 384
            }
        except Exception as e:
            print(f"Error getting stats: {e}")
            return {}
    
    def delete_all(self) -> Dict:
        """Delete all documents from vector store (use with caution)."""
        try:
            # Get all document IDs
            all_docs = self.vector_store.get()
            ids = all_docs['ids']
            
            if ids:
                self.vector_store._collection.delete(ids=ids)
                self.vector_store.persist()
            
            return {"status": "success", "deleted_count": len(ids)}
        except Exception as e:
            print(f"Error deleting documents: {e}")
            return {"status": "error", "message": str(e)}


# Global manager instance
_manager = None

def get_vector_manager() -> VectorEmbeddingManager:
    """Get or create the vector manager instance."""
    global _manager
    if _manager is None:
        _manager = VectorEmbeddingManager()
    return _manager


def add_to_chroma(chunks: List[Document]) -> Dict:
    """Convenience function to add chunks to vector store."""
    manager = get_vector_manager()
    return manager.add_documents(chunks)


def search_knowledge_base(query: str, k: int = 2, threshold: float = 0.7) -> List[Dict]:
    """Search the knowledge base."""
    manager = get_vector_manager()
    return manager.search_semantic(query, k=k, threshold=threshold)

def hybrid_search_knowledge_base(query: str, metadata_filter: Optional[Dict] = None, k: int = 5) -> List[Dict]:
    """Perform a hybrid search on the knowledge base."""
    manager = get_vector_manager()
    return manager.hybrid_search(query, metadata_filter=metadata_filter, k=k)


def search_by_crop(crop: str, k: int = 10) -> List[Dict]:
    """Search documents by crop type."""
    manager = get_vector_manager()
    return manager.search_by_crop(crop, k=k)


def search_by_category(category: str, k: int = 10) -> List[Dict]:
    """Search documents by category."""
    manager = get_vector_manager()
    return manager.search_by_category(category, k=k)


def search_by_topic(topic: str, k: int = 10) -> List[Dict]:
    """Search documents by topic."""
    manager = get_vector_manager()
    return manager.search_by_topic(topic, k=k)


def search_by_domain(domain: str, k: int = 10) -> List[Dict]:
    """Search documents by source domain."""
    manager = get_vector_manager()
    return manager.search_by_domain(domain, k=k)


def advanced_search(query: Optional[str] = None,
                   crop: Optional[str] = None,
                   category: Optional[str] = None,
                   topic: Optional[str] = None,
                   domain: Optional[str] = None,
                   translated: Optional[bool] = None,
                   k: int = 10) -> List[Dict]:
    """Perform advanced search combining semantic and metadata filters."""
    manager = get_vector_manager()
    return manager.search_advanced(
        query=query,
        crop=crop,
        category=category,
        topic=topic,
        domain=domain,
        translated=translated,
        k=k
    )


def get_documents_by_url(source_url: str) -> List[Document]:
    """Retrieve all documents from a specific source URL."""
    manager = get_vector_manager()
    return manager.get_document_by_url(source_url)


if __name__ == "__main__":
    # Test the vector manager
    manager = get_vector_manager()
    stats = manager.get_stats()
    print("Vector Database Stats:", stats)
