import re

from app.services.advanced_translation_service import translate_to_english
from app.services.advanced_translation_service import SinhalaTranslator
from app.services.vector_services import vector_store
from app.services.llm_service import llm
from app.services.advanced_vector_service import get_vector_manager

translator = SinhalaTranslator()

def ask_question(question):

    # If the question is sinhala based then translate it to English
    if translator.is_sinhala_text(question):
        question = translate_to_english(question)
    else:
        question = question

    vector_manager = get_vector_manager()
    docs = vector_manager.search_advanced(question, k=2)
    print(type(docs[0]))
    # STEP 3: Build context manually
    context = "\n\n".join([doc["content"] for doc in docs])

    # STEP 4: Prompt engineering (VERY IMPORTANT FOR SINHALA)
    prompt = f"""
You are an expert agricultural assistant for Sri Lankan farmers.

Use ONLY the context below to answer the question.
Summarize the information naturally.
Give related additional information if possible.
Avoid copying long sentences from the context.
Answer in this format
Main Answer:
<one or two sentences>

Additional Information:
• ...
• ...

Recommendations (if available):
• ...
If the answer is not in the context, say "No relevant information found".

Context:
{context}

Question:
{question}

Answer:
"""

    # STEP 5: Generate response
    response = llm.invoke(prompt)
    if re.search(r'[a-zA-Z]', response.content):
        translated_response = translator.translate_to_sinhala(response.content)
        response.content = translated_response

    else:
        response.content = response.content
         
    if response is None:
        return {
            "original_question": question,
            "answer": "No relevant information found",
            "source_documents": []
        }

    return {
        "original_question": question,
        "answer": response.content,
        "source_documents": [
            {
                "content": doc["content"],
                "metadata": doc["metadata"]
            }
            for doc in docs
        ]
    }

def main():
    test_question = "What is the climatic requirments for the Groundnuts?"
    result = ask_question(test_question)
    print(result)

if __name__ == "__main__":
   main()
