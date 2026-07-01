
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, HttpUrl
from typing import List
from app.services.knowledge_base_orchestrator import ingest_web_urls
from app.services.advanced_vector_service import (
    get_vector_manager, 
    search_knowledge_base,
    
)
from app.services.advanced_vector_service import delete_documents_by_url

router = APIRouter(prefix="/api/knowledge-base", tags=["knowledge-base"])

# Pydantic models
class URLIngestionRequest(BaseModel):
    """Request model for ingesting web URLs."""
    urls: List[HttpUrl]
    chunk_size: int = 800
    chunk_overlap: int = 200
    translate: bool = True


class SearchQuery(BaseModel):
    """Request model for searching knowledge base."""
    query: str
    num_results: int = 5
    


class SearchResponse(BaseModel):
    """Response model for search results."""
    query: str
    results: List[dict]
    total_results: int


@router.post("/ingest-urls", summary="Ingest Web URLs into Knowledge Base")
async def ingest_urls(request: URLIngestionRequest, background_tasks: BackgroundTasks):
    """
    Ingest web URLs into the knowledge base.
    
    **Pipeline:**
    1. Load web content from URLs
    2. Clean and normalize text
    3. Translate Sinhala → English
    4. Chunk documents
    5. Create embeddings
    6. Store in vector database
    
    **Parameters:**
    - urls: List of website URLs to process
    - chunk_size: Size of document chunks (default: 800 chars)
    - chunk_overlap: Overlap between chunks (default: 200 chars)
    - translate: Whether to translate to English (default: true)
    
    **Returns:**
    - status: success/error
    - pipeline_steps: Details of each step
    - total_urls: Number of URLs processed
    - total_chunks: Total chunks created
    """
    try:
        if not request.urls:
            raise HTTPException(
                status_code=400,
                detail="No URLs provided"
            )
        
        # Convert HttpUrl to string
        urls = [str(url) for url in request.urls]
        
        # Process in background
        result = ingest_web_urls(urls)
        
        if result["status"] == "error":
            raise HTTPException(
                status_code=400,
                detail=result.get("message", "Ingestion failed")
            )
        
        return {
            "status": "success",
            "message": "URLs ingested successfully",
            "pipeline_results": result
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in ingest_urls: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Error ingesting URLs: {str(e)}"
        )


@router.post("/search", response_model=SearchResponse, summary="Search Knowledge Base")
async def search(request: SearchQuery):

    try:
        if not request.query or len(request.query.strip()) < 2:
            raise HTTPException(
                status_code=400,
                detail="Query must be at least 2 characters"
            )
        
        results = search_knowledge_base(
            query=request.query,
            k=request.num_results,
            
        )
        
        return SearchResponse(
            query=request.query,
            results=results,
            total_results=len(results)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in search: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(e)}"
        )


@router.get("/stats", summary="Get Knowledge Base Statistics")
async def get_stats():

    try:
        manager = get_vector_manager()
        stats = manager.get_stats()
        
        return {
            "status": "success",
            "statistics": stats
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving stats: {str(e)}"
        )

@router.get("/doc" ,summary = "Get Document by ID (for debugging)")
async def get_document_by_id(doc_id: str):

    manager = get_vector_manager()
    doc = manager.get_document_by_id(doc_id)
        
    if doc is None:
            raise HTTPException(
                status_code=404,
                detail="Document not found"
            )
        
    return {
            "status": "success",
            "document": {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
        }
@router.get("/doc-by-url", summary="Get Documents by Source URL (for debugging)")
async def get_document_by_url(source_url: str):

    try:
        if not source_url or len(source_url.strip()) < 5:
            raise HTTPException(
                status_code=400,
                detail="Invalid source_url: must be at least 5 characters"
            )
        
        # Normalize URL (remove trailing slash for comparison)
        source_url_normalized = source_url.rstrip('/')
        
        print(f"[DEBUG] Searching for documents with URL: {source_url_normalized}")
        
        manager = get_vector_manager()
        docs = manager.get_document_by_url(source_url_normalized)
        
        if not docs:
            # Return 404 with helpful debugging info
            # List all available URLs
            all_docs = manager.get_details_of_all_documents()
            available_urls = list(set(doc['metadata'].get('source', 'unknown') for doc in all_docs))
            
            raise HTTPException(
                status_code=404,
                detail={
                    "message": f"No documents found for URL: {source_url_normalized}",
                    "available_urls": available_urls[:10],  # Show first 10
                    "total_documents_in_db": len(all_docs)
                }
            )
        
        print(f"[DEBUG] Found {len(docs)} documents for URL: {source_url_normalized}")
        
        return {
            "status": "success",
            "source_url": source_url_normalized,
            "total_documents": len(docs),
            "documents": [
                {
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "content_length": len(doc.page_content),
                    "metadata": doc.metadata
                }
                for doc in docs
            ]
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error retrieving documents by URL: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving documents: {str(e)}"
        )

@router.get("/all-docs", summary="Get All Documents (for debugging)")
async def get_all_documents():

    manager = get_vector_manager()
    documents = manager.get_details_of_all_documents()
        
    return {
            "status": "success",
            "total_documents": len(documents),
            "documents": documents
        }

@router.delete("/clear-all", summary="Clear Knowledge Base (⚠️ Dangerous)")
async def clear_knowledge_base():

    try:
        manager = get_vector_manager()
        result = manager.delete_all()
        
        if result["status"] == "success":
            return {
                "status": "success",
                "message": "Knowledge base cleared",
                "deleted_count": result.get("deleted_count", 0)
            }
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to clear knowledge base"
            )
            
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error clearing knowledge base: {str(e)}"
        )

@router.delete("/delete-url", summary="Delete Documents by Source URL (⚠️ Dangerous)")
async def delete_document(source_url: str):
    try:
        result = delete_documents_by_url(source_url)
        
        if result["status"] == "success":
            return {
                "status": "success",
                "message": f"Documents deleted for URL: {source_url}",
                "deleted_count": result.get("deleted_count", 0)
            }
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to delete documents"
            )
            
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error deleting documents: {str(e)}"
        )
