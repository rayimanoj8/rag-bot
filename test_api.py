"""
Test script for RAG Ingestion API
"""

import httpx
import asyncio


async def test_ingestion():
    """Test the ingestion endpoint"""
    
    url = "http://localhost:8000/rag-ingest"
    
    # Sample document
    payload = {
        "name": "Test Document",
        "content": """
        This is a test document for the RAG ingestion system.
        
        The system will automatically chunk this text into smaller pieces,
        generate embeddings for each chunk using Ollama's nomic-embed-text model,
        and store everything in PostgreSQL.
        
        This allows for efficient retrieval-augmented generation (RAG) workflows
        where you can search for relevant document chunks based on semantic similarity.
        
        The chunking process uses overlapping windows to ensure that context
        is preserved across chunk boundaries. This is important for maintaining
        coherence when retrieving information.
        
        You can customize the chunk size and overlap parameters to suit your
        specific use case and model requirements.
        """
    }
    
    async with httpx.AsyncClient() as client:
        try:
            print("🚀 Sending ingestion request...")
            response = await client.post(url, json=payload, timeout=60.0)
            response.raise_for_status()
            
            result = response.json()
            print("✅ Success!")
            print(f"   Document ID: {result['document_id']}")
            print(f"   Chunks created: {result['chunks_created']}")
            
        except httpx.HTTPError as e:
            print(f"❌ Error: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"   Response: {e.response.text}")


async def test_health():
    """Test the health check endpoint"""
    
    url = "http://localhost:8000/health"
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url)
            response.raise_for_status()
            print("✅ Health check passed:", response.json())
        except httpx.HTTPError as e:
            print(f"❌ Health check failed: {e}")


if __name__ == "__main__":
    print("=" * 50)
    print("RAG Ingestion API Test")
    print("=" * 50)
    print()
    
    # Test health endpoint
    print("Testing health endpoint...")
    asyncio.run(test_health())
    print()
    
    # Test ingestion
    print("Testing document ingestion...")
    asyncio.run(test_ingestion())
    print()
    print("=" * 50)
