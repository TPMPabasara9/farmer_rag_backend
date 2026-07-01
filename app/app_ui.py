import streamlit as st
import requests

API_URL = "http://localhost:8000"
QUERY_ENDPOINT = f"{API_URL}/query"  # update if prefix differs, e.g. /query/

st.set_page_config(page_title="🌾 Farmer AI Assistant", layout="centered")

st.title("🌾 Farmer AI Assistant")
st.caption("AI-powered agricultural recommendations for Sri Lankan farmers — built on a RAG pipeline over Department of Agriculture data.")

with st.sidebar:
    st.header("About")
    st.markdown(
        "This assistant retrieves answers from a knowledge base built on "
        "Sri Lanka's Department of Agriculture data, using a RAG "
        "(Retrieval-Augmented Generation) pipeline with vector search."
    )

if "history" not in st.session_state:
    st.session_state.history = []

for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask about crops, soil, pests, harvesting...")

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching agricultural knowledge base..."):
            try:
                resp = requests.post(
                    QUERY_ENDPOINT,
                    json={"question": question},
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
                #print(f"Response from backend: {data}")  # Debugging line
                content = data.get("answer")
                st.markdown(content)
                st.session_state.history.append({"role": "assistant", "content": content})
            except requests.exceptions.ConnectionError:
                st.error("Couldn't reach the backend. Is the FastAPI server running on port 8000?")
            except Exception as e:
                st.error(f"Error: {e}")