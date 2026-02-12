"""
Combined RAG System - Run both ingestion and query APIs
"""

import asyncio
import uvicorn
from multiprocessing import Process


def run_ingestion_api():
    """Run the ingestion API on port 8000"""
    from rag_ingestion import app
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


def run_query_api():
    """Run the query API on port 8001"""
    from rag_query import app
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")


if __name__ == "__main__":
    print("=" * 70)
    print("🚀 Starting RAG System")
    print("=" * 70)
    print()
    print("📥 Ingestion API: http://localhost:8000")
    print("   - Endpoint: POST /rag-ingest")
    print("   - Docs: http://localhost:8000/docs")
    print()
    print("🔍 Query API: http://localhost:8001")
    print("   - Endpoint: POST /rag-query")
    print("   - Docs: http://localhost:8001/docs")
    print()
    print("=" * 70)
    print()
    
    # Start both APIs in separate processes
    ingestion_process = Process(target=run_ingestion_api)
    query_process = Process(target=run_query_api)
    
    try:
        ingestion_process.start()
        query_process.start()
        
        # Wait for both processes
        ingestion_process.join()
        query_process.join()
        
    except KeyboardInterrupt:
        print("\n\n🛑 Shutting down RAG system...")
        ingestion_process.terminate()
        query_process.terminate()
        ingestion_process.join()
        query_process.join()
        print("✅ Shutdown complete")
