from fastapi import APIRouter
from app.services.advanced_translation_service import translate_to_english

router = APIRouter(prefix="/api/translate", tags=["Translate"])

class Translation:
    @router.post("/sinhala-to-english")
    async def translate(request: dict):
        text = request.get("text", "")
        translated = translate_to_english(text)
        return {
        "original": text,
        "translated": translated
    }
