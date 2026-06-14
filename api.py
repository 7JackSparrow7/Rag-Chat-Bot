from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
import shutil
import os
import traceback
from pathlib import Path

from src.rag_engine import RAGEngine
from src.llm_client import LLMClient
from src.token_tracker import TokenLimitExceeded

app = FastAPI(
    title="RAG Chat API",
    version="1.0.0",
    description="Gemini Powered RAG Chatbot"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = "upload/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

engine = RAGEngine()
llm = LLMClient()


class ChatRequest(BaseModel):
    question: str
    top_k: int = 5
    filename: str | None = None
    source_type: str | None = None


class UrlRequest(BaseModel):
    url: str


@app.get("/")
def home():
    return {
        "status": "running",
        "message": "RAG Chat API",
        "llm": "Gemini",
    }


@app.get("/health")
def health():
    return {
        "status": "ok"
    }

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):

    try:

        ext = Path(file.filename).suffix.lower()

        if ext not in [".pdf", ".docx", ".txt", ".md"]:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type."
            )

        save_path = os.path.join(
            UPLOAD_FOLDER,
            file.filename
        )

        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        chunks = engine.ingest(save_path)

        return {
            "success": True,
            "filename": file.filename,
            "chunks": chunks
        }

    except Exception as e:

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

@app.post("/url")
def upload_url(request: UrlRequest):

    try:

        chunks = engine.ingest(request.url)

        return {
            "success": True,
            "url": request.url,
            "chunks": chunks
        }

    except Exception as e:

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

@app.post("/chat")
def chat(request: ChatRequest):

    try:

        chunks = engine.retrieve(
            query=request.question,
            k=request.top_k,
            filename_filter=request.filename,
            source_type_filter=request.source_type
        )

        if len(chunks) == 0:
            return {
                "success": False,
                "answer": "No relevant information found.",
                "sources": []
            }

        answer = llm.answer(
            question=request.question,
            chunks=chunks,
            history=[],
            user="web-user"
        )

        return {
            "success": True,
            "answer": answer,
            "sources": chunks
        }

    except TokenLimitExceeded as e:

        return JSONResponse(
            status_code=403,
            content={
                "success": False,
                "error": str(e)
            }
        )

    except Exception as e:

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

@app.get("/documents")
def list_documents():

    try:

        docs = engine.list_documents()

        return {
            "success": True,
            "count": len(docs),
            "documents": docs
        }

    except Exception as e:

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

@app.delete("/documents/{filename}")
def delete_document(filename: str):

    try:

        deleted = engine.remove_document(filename)

        file_path = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        if os.path.exists(file_path):
            os.remove(file_path)

        return {
            "success": True,
            "deleted_chunks": deleted,
            "filename": filename
        }

    except Exception as e:

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

@app.delete("/clear")
def clear_database():

    try:

        engine.clear_all()

        for file in os.listdir(UPLOAD_FOLDER):

            path = os.path.join(
                UPLOAD_FOLDER,
                file
            )

            if os.path.isfile(path):
                os.remove(path)

        return {
            "success": True,
            "message": "Knowledge base cleared."
        }

    except Exception as e:

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

@app.get("/search")
def search(query: str, top_k: int = 5):

    try:

        chunks = engine.retrieve(
            query=query,
            k=top_k
        )

        return {
            "success": True,
            "count": len(chunks),
            "results": chunks
        }

    except Exception as e:

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

@app.get("/usage")
def usage():

    try:

        summary = llm.tracker.summary("web-user")

        return {
            "success": True,
            "usage": summary
        }

    except Exception as e:

        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

@app.get("/info")
def info():

    return {
        "project": "RAG Chatbot",
        "backend": "FastAPI",
        "llm": "Gemini 2.5 Flash",
        "vector_database": "ChromaDB",
        "embedding_model": "all-MiniLM-L6-v2",
        "status": "Running"
    }

@app.on_event("startup")
def startup():

    print("=" * 60)
    print("RAG Chat API Started")
    print("Gemini Model :", llm.MODEL if hasattr(llm, "MODEL") else "gemini-2.5-flash")
    print("Upload Folder:", UPLOAD_FOLDER)
    print("Vector DB    : ./.rag_db")
    print("=" * 60)


@app.on_event("shutdown")
def shutdown():

    print("\nStopping RAG Chat API...\n")

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )