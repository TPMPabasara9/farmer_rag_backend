from app.services.vector_services import vector_store
from app.services.llm_service import llm
from app.services.advanced_vector_service import get_vector_manager



def ask_question(question):

    # STEP 1: Rewrite query (VERY IMPORTANT)
    #optimized_query = rewrite_query(question)

    # STEP 2: Manual retrieval (FULL CONTROL)
    vector_manager = get_vector_manager()
    docs = vector_manager.search_semantic(question, k=2)
    print(type(docs[0]))
    # STEP 3: Build context manually
    context = "\n\n".join([doc["content"] for doc in docs])

    # STEP 4: Prompt engineering (VERY IMPORTANT FOR SINHALA)
    prompt = f"""
You are an expert agricultural assistant for Sri Lankan farmers.

Use ONLY the context below to answer the question.
If the answer is not in the context, say "No relevant information found".

Context:
{context}

Question:
{question}

Answer:
"""

    # STEP 5: Generate response
    response = llm.invoke(prompt)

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

if __name__ == "__main__":
    test_question = "What is the climatic requirments for the Groundnuts?"
    result = ask_question(test_question)
    print(result)