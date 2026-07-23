"""
streamlit_app.py
Streamlit frontend for the HAWC AI Chemistry Tutor.
Talks to the FastAPI backend over HTTP.
"""

import uuid
import requests
import streamlit as st

from config import BACKEND_URL

st.set_page_config(page_title="HAWC AI Chemistry Tutor", layout="wide")
st.title("HAWC AI Chemistry Tutor")

if "session_id" not in st.session_state:
    st.session_state["session_id"] = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state["messages"] = []

with st.sidebar:
    st.subheader("Knowledge Base")
    if st.button("Ingest / Re-ingest documents"):
        with st.spinner("Reading, chunking and embedding documents..."):
            try:
                resp = requests.post(f"{BACKEND_URL}/ingest", timeout=600)
                if resp.ok:
                    st.success(f"Stored {resp.json()['chunks_stored']} chunks.")
                else:
                    st.error(resp.json().get("detail", "Ingestion failed."))
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the backend. Is `uvicorn app:app` running?")
            except requests.exceptions.ReadTimeout:
                st.error("The backend is taking too long to ingest documents (ReadTimeout).")
                
    st.divider()
    st.subheader("Session")
    if st.button("Clear Chat & Memory"):
        try:
            requests.post(f"{BACKEND_URL}/clear_memory", json={"session_id": st.session_state["session_id"]})
        except:
            pass
        st.session_state["messages"] = []
        st.session_state["session_id"] = str(uuid.uuid4())
        st.success("Session cleared.")

# Display chat history
for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a chemistry question...")

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/ask", 
                    json={"session_id": st.session_state["session_id"], "question": question}, 
                    timeout=120
                )
                if resp.ok:
                    data = resp.json()
                    answer = data["answer"]
                    sources = data.get("sources", [])
                    related_topics = data.get("related_topics", [])

                    st.markdown(f"**Answer**\n----------------\n{answer}")

                    if sources:
                        st.markdown("**Source**\n----------------")
                        for src in sources:
                            st.markdown(f"**Document:**\n{src['document']}\n")
                            st.markdown(f"**Page:**\n{src['page']}\n")
                            st.markdown(f"**Header:**\n{src['header']}\n")
                            st.markdown(f"**Matched Paragraph:**\n\"{src['text']}\"\n\n---")
                    
                    if related_topics:
                        st.markdown("**Related Topics**\n----------------")
                        for topic in related_topics:
                            st.markdown(f"• {topic}")

                    # Save assistant message to state (simplistic saving just the answer text)
                    st.session_state["messages"].append({"role": "assistant", "content": answer})
                else:
                    err_msg = resp.json().get("detail", "Request failed.")
                    st.error(err_msg)
                    st.session_state["messages"].append({"role": "assistant", "content": f"Error: {err_msg}"})
            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the backend. Is `uvicorn app:app` running?")
            except requests.exceptions.ReadTimeout:
                st.error("The backend took too long to respond (ReadTimeout).")
