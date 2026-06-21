"""
Complete End-to-End Example
Demonstrates the full pipeline from URLs to searchable knowledge base
"""

from typing import List
from app.services.knowledge_base_orchestrator import get_orchestrator
from app.services.advanced_vector_service import search_knowledge_base, get_vector_manager


def example_ingest_urls():
    """
    Example 1: Ingest web URLs into knowledge base
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: INGESTING WEB URLS")
    print("="*70)
    
    # Real URLs for agricultural/farming knowledge
    # Replace with actual URLs from your knowledge base
    urls = [
        "https://en.wikipedia.org/wiki/Agriculture",
        "https://en.wikipedia.org/wiki/Crop_rotation",
    ]
    
    orchestrator = get_orchestrator()
    result = orchestrator.process_web_urls(
        urls=urls,
        chunk_size=800,
        chunk_overlap=200,
        translate=True  # Will translate Sinhala to English
    )
    
    print("\n📊 INGESTION RESULTS:")
    print(f"Status: {result['status']}")
    if result['status'] == 'success':
        steps = result['pipeline_steps']
        print(f"URLs Processed: {steps['urls_loaded']}")
        print(f"Documents Loaded: {steps['documents_loaded']}")
        print(f"Translated: {steps['translated']}")
        print(f"Chunks Created: {steps['chunks_created']}")
        print(f"Embeddings Stored: {steps['embeddings_stored']}")
    else:
        print(f"Error: {result.get('message', 'Unknown error')}")
    
    return result


def example_search():
    """
    Example 2: Search the knowledge base
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: SEARCHING KNOWLEDGE BASE")
    print("="*70)
    
    queries = [
        "farming techniques",
        "crop diseases",
        "soil management",
    ]
    
    for query in queries:
        print(f"\n🔍 Searching for: '{query}'")
        print("-" * 50)
        
        results = search_knowledge_base(query, k=3)
        
        if results:
            for i, result in enumerate(results, 1):
                print(f"\n  Result {i} (Score: {result['score']:.3f}):")
                print(f"  Source: {result['metadata'].get('source', 'Unknown')}")
                content_preview = result['content'][:100].replace('\n', ' ')
                print(f"  Content: {content_preview}...")
        else:
            print("  No results found")


def example_statistics():
    """
    Example 3: Get knowledge base statistics
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: KNOWLEDGE BASE STATISTICS")
    print("="*70)
    
    manager = get_vector_manager()
    stats = manager.get_stats()
    
    print(f"\n📈 DATABASE STATISTICS:")
    print(f"Total Documents: {stats.get('total_documents', 0)}")
    print(f"Embedding Model: {stats.get('embedding_model', 'N/A')}")
    print(f"Vector Dimension: {stats.get('vector_dimension', 0)}")
    print(f"Storage Location: {stats.get('persist_directory', 'N/A')}")


def example_step_by_step():
    """
    Example 4: Manual step-by-step pipeline (for advanced usage)
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: MANUAL STEP-BY-STEP PIPELINE")
    print("="*70)
    
    # Step 1: Load web content
    print("\n[Step 1] Loading web content...")
    from app.services.web_content_service import load_web_content, chunk_documents
    
    urls = ["https://en.wikipedia.org/wiki/Agriculture"]
    documents = load_web_content(urls)
    print(f"✓ Loaded {len(documents)} documents")
    
    # Step 2: Translate to English
    print("\n[Step 2] Translating to English...")
    from app.services.advanced_translation_service import translate_document_list
    
    translated_docs = translate_document_list(documents)
    print(f"✓ Translated {len(translated_docs)} documents")
    
    # Step 3: Chunk documents
    print("\n[Step 3] Chunking documents...")
    chunks = chunk_documents(translated_docs, chunk_size=800, chunk_overlap=200)
    print(f"✓ Created {len(chunks)} chunks")
    
    # Step 4: Create embeddings
    print("\n[Step 4] Creating embeddings and storing...")
    from app.services.advanced_vector_service import get_vector_manager
    
    manager = get_vector_manager()
    result = manager.add_documents(chunks)
    print(f"✓ Stored {result.get('documents_added', 0)} documents")
    
    print("\n✅ Manual pipeline complete!")


def example_batch_ingestion():
    """
    Example 5: Batch ingestion of multiple sources
    """
    print("\n" + "="*70)
    print("EXAMPLE 5: BATCH INGESTION")
    print("="*70)
    
    # Multiple agriculture knowledge base URLs
    knowledge_base_urls = [
        "https://en.wikipedia.org/wiki/Organic_farming",
        "https://en.wikipedia.org/wiki/Sustainable_agriculture",
        "https://en.wikipedia.org/wiki/Crop_yield",
    ]
    
    orchestrator = get_orchestrator()
    
    print(f"\nIngesting {len(knowledge_base_urls)} URLs into knowledge base...\n")
    
    result = orchestrator.process_web_urls(
        urls=knowledge_base_urls,
        chunk_size=800,
        chunk_overlap=200,
        translate=True
    )
    
    if result['status'] == 'success':
        print("\n✅ All URLs successfully ingested!")
        print(f"Total chunks created: {result['total_chunks']}")
    else:
        print(f"\n❌ Ingestion failed: {result.get('message')}")


def example_hybrid_search():
    """
    Example 6: Advanced search with metadata filtering
    """
    print("\n" + "="*70)
    print("EXAMPLE 6: HYBRID SEARCH")
    print("="*70)
    
    from app.services.advanced_vector_service import get_vector_manager
    
    manager = get_vector_manager()
    
    # Simple semantic search
    query = "agricultural practices"
    print(f"\n🔍 Semantic Search: '{query}'")
    
    results = manager.search_semantic(query, k=3, threshold=0.5)
    
    if results:
        print(f"Found {len(results)} results:")
        for i, result in enumerate(results, 1):
            print(f"\n  {i}. Relevance: {result['relevance']} (Score: {result['score']:.3f})")
            print(f"     {result['content'][:80]}...")
    else:
        print("No results found")


def example_real_world_workflow():
    """
    Example 7: Real-world workflow - Complete application scenario
    """
    print("\n" + "="*70)
    print("EXAMPLE 7: REAL-WORLD WORKFLOW")
    print("="*70)
    
    print("""
    Scenario: Farmer wants to learn about crop diseases
    
    Step 1: Ingest agricultural knowledge base
    Step 2: Search for relevant information
    Step 3: Get actionable advice
    """)
    
    # First time setup - ingest URLs
    print("\n[Phase 1] Knowledge Base Setup")
    print("-" * 50)
    
    orchestrator = get_orchestrator()
    urls = ["https://en.wikipedia.org/wiki/Crop_disease"]
    
    result = orchestrator.process_web_urls(urls, translate=True)
    if result['status'] == 'success':
        print(f"✓ Knowledge base ready! ({result['total_chunks']} chunks)")
    
    # User asks questions
    print("\n[Phase 2] User Queries")
    print("-" * 50)
    
    user_questions = [
        "How to prevent crop diseases?",
        "What are common plant diseases?",
        "Best practices for disease management?",
    ]
    
    for question in user_questions:
        print(f"\n👨‍🌾 Farmer asks: '{question}'")
        
        results = search_knowledge_base(question, k=2)
        if results:
            print(f"   📚 Found {len(results)} relevant resources:")
            for result in results:
                print(f"      - Source: {result['metadata'].get('source', 'Unknown')}")
                print(f"        Score: {result['score']:.3f}")
        else:
            print("   ❌ No relevant information found")


def main():
    """
    Run all examples
    """
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*15 + "FARMER AI - KNOWLEDGE BASE EXAMPLES" + " "*19 + "║")
    print("╚" + "="*68 + "╝")
    
    examples = [
        ("Ingest URLs", example_ingest_urls),
        ("Search Knowledge Base", example_search),
        ("View Statistics", example_statistics),
        ("Step-by-Step Pipeline", example_step_by_step),
        ("Batch Ingestion", example_batch_ingestion),
        ("Hybrid Search", example_hybrid_search),
        ("Real-World Workflow", example_real_world_workflow),
    ]
    
    print("\n📚 Available Examples:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    
    # Run all or specific
    print("\n⚡ Running all examples...\n")
    
    for name, example_func in examples:
        try:
            example_func()
        except Exception as e:
            print(f"\n❌ Error in {name}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*70)
    print("✅ Examples completed!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
