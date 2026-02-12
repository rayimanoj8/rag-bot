"""
End-to-End RAG System Demo
Demonstrates ingestion and querying workflow
"""

import httpx
import asyncio
import time


INGESTION_URL = "http://localhost:8000/rag-ingest"
QUERY_URL = "http://localhost:8001/rag-query"


async def ingest_document(name: str, content: str):
    """Ingest a document into the RAG system"""
    
    payload = {
        "name": name,
        "content": content
    }
    
    async with httpx.AsyncClient() as client:
        try:
            print(f"📥 Ingesting document: {name}")
            response = await client.post(INGESTION_URL, json=payload, timeout=60.0)
            response.raise_for_status()
            
            result = response.json()
            print(f"   ✅ Document ID: {result['document_id']}")
            print(f"   ✅ Chunks created: {result['chunks_created']}")
            return result
            
        except httpx.HTTPError as e:
            print(f"   ❌ Error: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"   Response: {e.response.text}")
            return None


async def query_rag(question: str):
    """Query the RAG system"""
    
    payload = {
        "question": question
    }
    
    async with httpx.AsyncClient() as client:
        try:
            print(f"\n🔍 Question: {question}")
            response = await client.post(QUERY_URL, json=payload, timeout=120.0)
            response.raise_for_status()
            
            result = response.json()
            print(f"   💡 Answer: {result['response']}")
            
            if result.get('metadata'):
                print(f"   ⏱️  Time: {result['metadata']['total_time_ms']}ms")
                print(f"   📊 Chunks: {result['metadata']['chunks_found']}")
                if 'avg_similarity' in result['metadata']:
                    print(f"   🎯 Avg Similarity: {result['metadata']['avg_similarity']:.4f}")
            
            return result
            
        except httpx.HTTPError as e:
            print(f"   ❌ Error: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"   Response: {e.response.text}")
            return None


async def demo():
    """Run end-to-end demo"""
    
    print("=" * 70)
    print("🎯 RAG System End-to-End Demo")
    print("=" * 70)
    print()
    
    # Sample document about Python
    document = {
        "name": "Python Programming Guide",
        "content": """
        Python is a high-level, interpreted programming language known for its simplicity and readability.
        
        Key Features of Python:
        1. Easy to Learn: Python has a simple syntax that makes it accessible to beginners.
        2. Versatile: Used for web development, data science, automation, and more.
        3. Large Ecosystem: Extensive libraries like NumPy, Pandas, and Django.
        4. Dynamic Typing: Variables don't need explicit type declarations.
        5. Object-Oriented: Supports OOP principles like inheritance and encapsulation.
        
        Python is widely used in:
        - Web Development: Frameworks like Django and Flask
        - Data Science: Libraries like Pandas, NumPy, and Scikit-learn
        - Machine Learning: TensorFlow, PyTorch, and Keras
        - Automation: Scripting and task automation
        - Scientific Computing: SciPy and Matplotlib
        
        Popular Python frameworks:
        - Django: Full-featured web framework
        - Flask: Lightweight web framework
        - FastAPI: Modern, fast web framework for building APIs
        - Pandas: Data manipulation and analysis
        - NumPy: Numerical computing
        
        Python's philosophy emphasizes code readability and simplicity, following the principle
        that "There should be one-- and preferably only one --obvious way to do it."
        """
    }
    
    # Step 1: Ingest the document
    print("STEP 1: Document Ingestion")
    print("-" * 70)
    result = await ingest_document(document["name"], document["content"])
    
    if not result:
        print("\n❌ Ingestion failed. Make sure the ingestion API is running on port 8000")
        return
    
    print("\n⏳ Waiting 2 seconds for embeddings to be indexed...")
    await asyncio.sleep(2)
    
    # Step 2: Query the system
    print("\n" + "=" * 70)
    print("STEP 2: Querying the RAG System")
    print("-" * 70)
    
    questions = [
        "What is Python?",
        "What are the key features of Python?",
        "Which frameworks are used for web development in Python?",
        "What is Python used for in data science?",
        "What is Python's philosophy?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n[Query {i}/{len(questions)}]")
        await query_rag(question)
        
        if i < len(questions):
            await asyncio.sleep(1)  # Small delay between queries
    
    print("\n" + "=" * 70)
    print("✅ Demo Complete!")
    print("=" * 70)
    print()
    print("💡 Tips:")
    print("   - Try your own questions at http://localhost:8001/docs")
    print("   - Ingest more documents at http://localhost:8000/docs")
    print("   - Check the API documentation for more details")
    print()


if __name__ == "__main__":
    try:
        asyncio.run(demo())
    except KeyboardInterrupt:
        print("\n\n🛑 Demo interrupted")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("\nMake sure both APIs are running:")
        print("   python run_rag_system.py")
