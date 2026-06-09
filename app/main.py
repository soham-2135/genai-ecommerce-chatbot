import streamlit as st
# from faq import ingest_faq_data, faq_chain
# from sql import sql_chain
# from pathlib import Path
# from router import router
import requests



# faqs_path = Path(__file__).parent / "resources/faq_data.csv"
# ingest_faq_data(faqs_path)

import os

API_URL = os.getenv("API_URL")

def ask(query):
    try:
        response = requests.post(API_URL, json={"query": query})
        if response.status_code == 200:
            data = response.json()
            return data.get("answer", "No response from API")
        else:
            return f"API Error: {response.status_code}"
    except Exception as e:
        return f"Error: {str(e)}"

st.title("E-commerce Bot")

query = st.chat_input("Write your query")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for message in st.session_state.messages:
    with st.chat_message(message['role']):
        st.markdown(message['content'])

if query:
    with st.chat_message("user"):
        st.markdown(query)
    st.session_state.messages.append({"role":"user", "content":query})

    response = ask(query)
    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})
