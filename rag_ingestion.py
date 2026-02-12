"""
RAG Ingestion API - Converted from n8n workflow
Fast implementation using FastAPI, asyncpg, and httpx
"""

import asyncio
import json
from typing import List, Dict, Any
from contextlib import asynccontextmanager

import asyncpg
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Configuration
OLLAMA_URL = "http://127.0.0.1:11434/api/embeddings"
OLLAMA_MODEL = "nomic-embed-text"
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200

# Database connection pool
db_pool = None


class IngestRequest(BaseModel):
    """Request model for document ingestion"""
    name: str = Field(default="Untitled", description="Document name")
    content: str = Field(..., description="Document content to ingest")


class IngestResponse(BaseModel):
    """Response model for successful ingestion"""
    success: bool
    document_id: int = None
    chunks_created: int = None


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
    title="RAG Ingestion API",
    description="Fast RAG document ingestion with Ollama embeddings",
    version="1.0.0",
    lifespan=lifespan
)


def chunk_text(content: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into overlapping chunks
    
    Args:
        content: Text content to chunk
        chunk_size: Maximum size of each chunk
        overlap: Number of characters to overlap between chunks
    
    Returns:
        List of text chunks
    """
    chunks = []
    start = 0
    
    while start < len(content):
        end = min(start + chunk_size, len(content))
        chunk = content[start:end]
        chunks.append(chunk)
        
        if end >= len(content):
            break
            
        start = end - overlap
    
    return chunks


async def get_embedding(content: str, client: httpx.AsyncClient) -> List[float]:
    """
    Get embedding from Ollama API
    
    Args:
        content: Text to embed
        client: HTTP client
    
    Returns:
        Embedding vector as list of floats
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": content
    }
    
    try:
        response = await client.post(OLLAMA_URL, json=payload, timeout=30.0)
        response.raise_for_status()
        result = response.json()
        return result["embedding"]
    except httpx.HTTPError as e:
        raise HTTPException(status_code=500, detail=f"Ollama API error: {str(e)}")


async def create_document(name: str) -> int:
    """
    Create document record in database
    
    Args:
        name: Document name
    
    Returns:
        Document ID
    """
    async with db_pool.acquire() as conn:
        row = await conn.fetchrow(
            "INSERT INTO documents (name) VALUES ($1) RETURNING id",
            name
        )
        return row["id"]


async def insert_chunk(
    document_id: int,
    chunk_index: int,
    content: str,
    embedding: List[float]
) -> None:
    """
    Insert chunk with embedding into database
    
    Args:
        document_id: Parent document ID
        chunk_index: Index of chunk in document
        content: Chunk text content
        embedding: Embedding vector
    """
    async with db_pool.acquire() as conn:
        # Convert embedding list to PostgreSQL vector format string
        # pgvector expects format: '[1.0, 2.0, 3.0]'
        embedding_str = '[' + ','.join(map(str, embedding)) + ']'
        
        await conn.execute(
            """
            INSERT INTO chunks (content, embedding, document_id, chunk_index)
            VALUES ($1, $2::vector, $3, $4)
            """,
            content,
            embedding_str,
            document_id,
            chunk_index
        )


@app.post("/rag-ingest", response_model=IngestResponse)
async def ingest_document(request: IngestRequest):
    """
    Ingest a document: chunk text, generate embeddings, and store in database
    
    This endpoint:
    1. Validates input
    2. Creates document record
    3. Chunks the text with overlap
    4. Generates embeddings for each chunk using Ollama
    5. Stores chunks with embeddings in PostgreSQL
    """
    # Validate input
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Content required")
    
    try:
        # Create document record
        document_id = await create_document(request.name)
        
        # Chunk the text
        chunks = chunk_text(request.content)
        
        # Process chunks concurrently with rate limiting
        async with httpx.AsyncClient() as client:
            # Create tasks for embedding generation
            tasks = []
            for i, chunk in enumerate(chunks):
                tasks.append(process_chunk(document_id, i, chunk, client))
            
            # Execute all tasks concurrently
            await asyncio.gather(*tasks)
        
        return IngestResponse(
            success=True,
            document_id=document_id,
            chunks_created=len(chunks)
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


async def process_chunk(
    document_id: int,
    chunk_index: int,
    content: str,
    client: httpx.AsyncClient
) -> None:
    """
    Process a single chunk: get embedding and insert into database
    
    Args:
        document_id: Parent document ID
        chunk_index: Index of chunk
        content: Chunk content
        client: HTTP client for API calls
    """
    # Get embedding from Ollama
    embedding = await get_embedding(content, client)
    
    # Insert into database
    await insert_chunk(document_id, chunk_index, content, embedding)


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "rag-ingestion"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
