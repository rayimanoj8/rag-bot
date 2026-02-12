"""
Test if asyncpg parameter binding works with pgvector
"""

import asyncio
import asyncpg


DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "database": "ragdb",
    "user": "postgres",
    "password": "postgres"
}


async def test():
    conn = await asyncpg.connect(**DB_CONFIG)
    
    try:
        # Get an embedding from the database
        row = await conn.fetchrow("SELECT embedding FROM chunks WHERE id = 1")
        embedding_from_db = row['embedding']
        print(f"✅ Got embedding from database: type={type(embedding_from_db)}")
        
        # Try to use it in a query with parameter binding
        print("\n🔍 Test 1: Using embedding directly from database...")
        rows = await conn.fetch(
            "SELECT id, LEFT(content, 30) as preview FROM chunks ORDER BY embedding <=> $1 LIMIT 3",
            embedding_from_db
        )
        print(f"✅ Found {len(rows)} results")
        for row in rows:
            print(f"   ID: {row['id']}, Preview: {row['preview']}")
        
        # Now try with a string representation
        print("\n🔍 Test 2: Using string representation...")
        embedding_str = str(embedding_from_db)
        print(f"   String length: {len(embedding_str)}")
        rows2 = await conn.fetch(
            "SELECT id, LEFT(content, 30) as preview FROM chunks ORDER BY embedding <=> $1::vector LIMIT 3",
            embedding_str
        )
        print(f"✅ Found {len(rows2)} results")
        for row in rows2:
            print(f"   ID: {row['id']}, Preview: {row['preview']}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(test())
