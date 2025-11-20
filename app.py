import os
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

# ---------------------------
# SETUP API KEY
# ---------------------------
load_dotenv()

hf_token = os.getenv("GOOGLE-API-KEY")
os.environ["GOOGLE-API-KEY"] = hf_token
# ---------------------------
# LOAD DOCUMENT
# ---------------------------
with open("systemverilog_text.txt", "r", encoding="utf-8") as f:
    pdf_text = f.read()

# ---------------------------
# SPLIT INTO CHUNKS
# ---------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=400)
chunks = splitter.split_text(pdf_text)

# ---------------------------
# EMBEDDINGS + CHROMA DB
# ---------------------------
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

if not os.path.exists("chroma_db"):
    db = Chroma(
        collection_name="SystemVerilog_Database",
        embedding_function=embedding_model,
        persist_directory="chroma_db")
    db.add_texts(chunks)
    db.persist()
else:
    db = Chroma(
        collection_name="SystemVerilog_Database",
        embedding_function=embedding_model,
        persist_directory="chroma_db")

# ---------------------------
# CHAT UI SETUP
# ---------------------------
st.set_page_config(page_title="SV Q&A", layout="centered")
st.title("🔧 SystemVerilog Q&A Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_chunks" not in st.session_state:
    st.session_state.last_chunks = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ---------------------------
# CHAT INPUT
# ---------------------------
user_query = st.chat_input("Ask your SystemVerilog question...")

if user_query:
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    # Retrieve chunks
    results = db.similarity_search(user_query, k=3)
    context = " ".join([r.page_content for r in results])
    st.session_state.last_chunks = results

    # LLM Model
    chat_model = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.3,
        google_api_key=os.environ["GOOGLE-API-KEY"])

    # Prompt Template
    prompt_template = ChatPromptTemplate(
        messages=[("system","""You are an expert in SystemVerilog.
        Use ONLY the given {context} to answer the question {user_query}.
        First summarize the relevant context, then give a structured final answer.
        Stay precise, factual, and aligned only with the given document."""),
        ("human", "{user_query}")])

    chain = prompt_template | chat_model | StrOutputParser()
    response = chain.invoke({"context": context, "user_query": user_query})

    # Show assistant message
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.write(response)

# ---------------------------
# CHUNK VIEW SECTION
# ---------------------------
st.write("---")
st.subheader("🔍 Retrieved Chunk Details")

if st.button("Show Chunk Info"):
    if len(st.session_state.last_chunks) == 0:
        st.warning("Ask a question.")
    else:
        for i, doc in enumerate(st.session_state.last_chunks):
            st.markdown(f"#### Chunk {i+1}")
            st.code(doc.page_content)
            st.write("---")
