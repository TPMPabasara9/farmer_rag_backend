from fastapi import FastAPI
from app.routes.upload_routes import router as upload_router
from app.routes.query_routes import router as query_router
from app.routes.knowledge_base_routes import router as knowledge_base_router
from app.routes.translate_routes import router as translate_router

app = FastAPI(title="Farmer AI Rag App")

app.include_router(upload_router)
app.include_router(query_router)
app.include_router(knowledge_base_router)
app.include_router(translate_router)

@app.get("/")
def read_root():
    return {"message": "Welcome to the FastAPI application!"}
