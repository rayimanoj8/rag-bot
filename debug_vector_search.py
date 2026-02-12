"""
Debug script to test vector search
"""

import asyncio
import asyncpg
import httpx


DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "database": "ragdb",
    "user": "postgres",
    "password": "postgres"
}

OLLAMA_URL = "http://127.0.0.1:11434/api"
EMBEDDING_MODEL = "nomic-embed-text:latest"


async def test_vector_search():
    """Test the vector search directly"""
    
    # Step 1: Get an embedding
    async with httpx.AsyncClient() as client:
        payload = {
            "model": EMBEDDING_MODEL,
            "prompt": "what is artificial intelligence"
        }
        
        response = await client.post(
            f"{OLLAMA_URL}/embeddings",
            json=payload,
            timeout=30.0
        )
        embedding = response.json()["embedding"]
        print(f"✅ Got embedding with {len(embedding)} dimensions")
    
    # Step 2: Convert to pgvector format
    embedding_str = '[' + ','.join(map(str, embedding)) + ']'
    print(f"✅ Converted to pgvector format (length: {len(embedding_str)} chars)")
    
    # Step 3: Test the query
    conn = await asyncpg.connect(**DB_CONFIG)
    
    try:
        # First, check how many chunks exist
        count = await conn.fetchval("SELECT COUNT(*) FROM chunks WHERE embedding IS NOT NULL")
        print(f"✅ Found {count} chunks with embeddings in database")
        
        # Check a sample chunk
        sample = await conn.fetchrow("SELECT id, LEFT(content, 30) as preview, pg_typeof(embedding) as type FROM chunks LIMIT 1")
        if sample:
            print(f"✅ Sample chunk: ID={sample['id']}, Type={sample['type']}, Preview={sample['preview']}")
        
        # Try a simple query without vector comparison first
        simple_rows = await conn.fetch("SELECT id, LEFT(content, 30) as preview FROM chunks LIMIT 3")
        print(f"✅ Simple query returned {len(simple_rows)} rows")
        
        # Try the vector search WITHOUT the WHERE clause
        query_no_where = """
            SELECT 
                c.id, 
                LEFT(c.content, 50) as content_preview,
                1 - (c.embedding <=> $1::vector) as similarity
            FROM chunks c
            ORDER BY c.embedding <=> $1::vector
            LIMIT 5
        """
        
        print(f"\n🔍 Running vector search (no WHERE clause)...")
        rows = await conn.fetch(query_no_where, embedding_str)
        
        print(f"✅ Found {len(rows)} results:")
        for row in rows:
            print(f"   ID: {row['id']}, Similarity: {row['similarity']:.4f}")
            print(f"   Content: {row['content_preview']}")
            print()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(test_vector_search())
