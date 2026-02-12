"""
RAG Query API - Converted from n8n workflow
Fast implementation using FastAPI, asyncpg, and httpx for vector similarity search
"""

import time
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

import asyncpg
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Configuration
OLLAMA_URL = "http://127.0.0.1:11434/api"
EMBEDDING_MODEL = "nomic-embed-text:latest"
GENERATION_MODEL = "deepseek-r1:8b"
TOP_K_RESULTS = 5

# Database connection pool
db_pool = None


class QueryRequest(BaseModel):
    """Request model for RAG query"""
    question: str = Field(..., description="Question to answer using RAG")


class SearchResult(BaseModel):
    """Individual search result"""
    id: int
    content: str
    similarity: float


class QueryResponse(BaseModel):
    """Response model for RAG query"""
    response: str
    metadata: Optional[Dict[str, Any]] = None
    context_chunks: Optional[List[SearchResult]] = None


# Database configuration - UPDATE THESE VALUES
DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "database": "ragdb",
    "user": "postgres",
    "password": "postgres"
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage database connection pool lifecycle"""
    global db_pool
    # Startup: Create connection pool
    db_pool = await asyncpg.create_pool(**DB_CONFIG, min_size=2, max_size=10)
    yield
    # Shutdown: Close connection pool
    await db_pool.close()


app = FastAPI(
    title="RAG Query API",
    description="Fast RAG query system with vector similarity search and Ollama",
    version="1.0.0",
    lifespan=lifespan
)


async def embed_text(text: str, client: httpx.AsyncClient) -> List[float]:
    """
    Get embedding from Ollama API
    
    Args:
        text: Text to embed
        client: HTTP client
    
    Returns:
        Embedding vector as list of floats
    """
    payload = {
        "model": EMBEDDING_MODEL,
        "prompt": text
    }
    
    try:
        response = await client.post(
            f"{OLLAMA_URL}/embeddings",
            json=payload,
            timeout=30.0
        )
        response.raise_for_status()
        result = response.json()
        return result["embedding"]
    except httpx.HTTPError as e:
        raise HTTPException(status_code=500, detail=f"Ollama embedding error: {str(e)}")


async def vector_search(embedding: List[float], limit: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
    """
    Perform vector similarity search using pgvector
    
    Args:
        embedding: Query embedding vector
        limit: Maximum number of results to return
    
    Returns:
        List of search results with content and similarity scores
    """
    # Convert embedding to pgvector format
    embedding_str = '[' + ','.join(map(str, embedding)) + ']'
    
    try:
        async with db_pool.acquire() as conn:
            # Using cosine distance operator <=> from pgvector
            # 1 - distance gives us similarity score (higher is better)
            query = """
                SELECT 
                    c.id, 
                    c.content, 
                    1 - (c.embedding <=> $1::vector) as similarity
                FROM chunks c
                WHERE c.embedding IS NOT NULL
                ORDER BY c.embedding <=> $1::vector
                LIMIT $2
            """
            
            rows = await conn.fetch(query, embedding_str, limit)
            
            return [
                {
                    "id": row["id"],
                    "content": row["content"],
                    "similarity": float(row["similarity"])
                }
                for row in rows
            ]
    except Exception as e:
        print(f"Vector search error: {e}")
        print(f"Embedding length: {len(embedding)}")
        print(f"Embedding str preview: {embedding_str[:100]}...")
        raise HTTPException(status_code=500, detail=f"Vector search failed: {str(e)}")


async def generate_answer(question: str, context: str, client: httpx.AsyncClient) -> str:
    """
    Generate answer using Ollama with context
    
    Args:
        question: User's question
        context: Retrieved context from vector search
        client: HTTP client
    
    Returns:
        Generated answer
    """
    prompt = f"""Answer briefly using only this context:

{context}

Question: {question}"""
    
    payload = {
        "model": GENERATION_MODEL,
        "prompt": prompt,
        "stream": False
    }
    
    try:
        response = await client.post(
            f"{OLLAMA_URL}/generate",
            json=payload,
            timeout=120.0  # Longer timeout for generation
        )
        response.raise_for_status()
        result = response.json()
        return result["response"]
    except httpx.HTTPError as e:
        raise HTTPException(status_code=500, detail=f"Ollama generation error: {str(e)}")


@app.post("/rag-query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Query the RAG system with a question
    
    This endpoint:
    1. Validates the question
    2. Generates an embedding for the question
    3. Performs vector similarity search
    4. Formats context from top results
    5. Generates answer using Ollama
    6. Returns response with metadata
    """
    start_time = time.time()
    
    # Validate input
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question required")
    
    try:
        async with httpx.AsyncClient() as client:
            # Step 1: Embed the question
            embedding = await embed_text(question, client)
            
            # Step 2: Perform vector search
            search_results = await vector_search(embedding)
            
            # Step 3: Check if we have results
            if not search_results:
                return QueryResponse(
                    response="No relevant information found.",
                    metadata={
                        "total_time_ms": int((time.time() - start_time) * 1000),
                        "chunks_found": 0
                    }
                )
            
            # Step 4: Format context from search results
            context = "\n\n".join([
                f"[{i+1}] {result['content']}"
                for i, result in enumerate(search_results)
            ])
            
            # Step 5: Generate answer
            answer = await generate_answer(question, context, client)
            
            # Calculate total time
            total_time_ms = int((time.time() - start_time) * 1000)
            
            return QueryResponse(
                response=answer,
                metadata={
                    "total_time_ms": total_time_ms,
                    "chunks_found": len(search_results),
                    "avg_similarity": sum(r["similarity"] for r in search_results) / len(search_results)
                },
                context_chunks=[
                    SearchResult(**result) for result in search_results
                ]
            )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "rag-query"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
