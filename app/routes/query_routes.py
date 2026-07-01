from fastapi import APIRouter
from pydantic import BaseModel
from app.services.rag_service import ask_question

router =  APIRouter(prefix="/query", tags=["Query"])

class QueryRequest(BaseModel):
    question: str
    
@router.post("/")
async def query_rag(request: QueryRequest):
    response =  ask_question(request.question)
    return {
        "question": request.question,
            "answer": response["answer"]
            }

