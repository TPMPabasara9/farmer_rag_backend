from fastapi import APIRouter, UploadFile, File
from app.services.pdf_services import process_pdf



router=APIRouter(prefix="/upload", tags=["Upload"])

@router.post("/")
async def upload_pdf(file: UploadFile = File(...)):
    result = await process_pdf(file)

    return {"message": "PDF processed successfully", "result": result}