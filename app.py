import streamlit as st
import requests
import pandas as pd
import time

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="RAG Chat",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

header{
visibility:hidden;
}

.stApp{
background:#0f172a;
color:white;
}

.block-container{
padding-top:1rem;
padding-bottom:1rem;
padding-left:2rem;
padding-right:2rem;
}

.title{
font-size:38px;
font-weight:700;
color:white;
}

.subtitle{
color:#94a3b8;
font-size:16px;
margin-bottom:20px;
}

.chat-user{
background:#1e293b;
padding:15px;
border-radius:10px;
margin-top:10px;
margin-bottom:10px;
}

.chat-bot{
background:#111827;
padding:15px;
border-radius:10px;
margin-top:10px;
margin-bottom:10px;
border-left:4px solid #22c55e;
}

.source-card{
background:#1e293b;
padding:10px;
border-radius:8px;
margin-bottom:8px;
}

.sidebar-title{
font-size:20px;
font-weight:bold;
}

hr{
border:1px solid #334155;
}

/* Buttons */
.stButton > button{
    width:100%;
    background:#2563eb;
    color:white;
    border:none;
    border-radius:10px;
    padding:12px;
    font-weight:bold;
    transition:0.3s;
}

.stButton > button:hover{
    background:#1d4ed8;
    color:white;
}

/* Secondary buttons */
button[kind="secondary"]{
    background:#1e293b !important;
    color:white !important;
}

/* Text inputs */
.stTextInput input{
    border-radius:10px;
    border:1px solid #444;
}

/* File uploader */
[data-testid="stFileUploader"]{
    border:2px dashed #2563eb;
    border-radius:12px;
    padding:20px;
}

/* Chat input */
.stChatInput textarea{
    background:#111827;
    color:white;
}
            
</style>
""",unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages=[]

if "documents" not in st.session_state:
    st.session_state.documents=[]

if "usage" not in st.session_state:
    st.session_state.usage={}

def health():

    try:
        return requests.get(
            f"{API_URL}/health",
            timeout=5
        ).json()

    except:
        return None


def get_documents():

    try:

        r = requests.get(
            f"{API_URL}/documents"
        )

        if r.status_code == 200:
            return r.json()["documents"]

    except:
        pass

    return []


def get_usage():

    try:

        r = requests.get(
            f"{API_URL}/usage"
        )

        if r.status_code == 200:
            return r.json()["usage"]

    except:
        pass

    return {}


def upload_document(file):

    files = {
        "file": (
            file.name,
            file,
            file.type
        )
    }

    r = requests.post(
        f"{API_URL}/upload",
        files=files
    )

    return r.json()


def upload_url(url):

    r = requests.post(
        f"{API_URL}/url",
        json={
            "url": url
        }
    )

    return r.json()


def ask(question):

    r = requests.post(
        f"{API_URL}/chat",
        json={
            "question": question,
            "top_k": 5
        }
    )

    return r.json()


def delete_document(filename):

    r = requests.delete(
        f"{API_URL}/documents/{filename}"
    )

    return r.json()


def clear_database():

    r = requests.delete(
        f"{API_URL}/clear"
    )

    return r.json()

status = health()

st.session_state.documents = get_documents()
st.session_state.usage = get_usage()

col1, col2 = st.columns([5,1])

with col1:

    st.markdown(
        "<div class='title'>🤖 RAG Chatbot</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>Gemini Powered Retrieval-Augmented Generation</div>",
        unsafe_allow_html=True
    )

with col2:

    if status:

        st.success("🟢 Online")

    else:

        st.error("🔴 Offline")

st.divider()

with st.sidebar:

    st.markdown(
        "<div class='sidebar-title'>📂 Knowledge Base</div>",
        unsafe_allow_html=True
    )

    st.write("")

    uploaded_file = st.file_uploader(
        "Upload Document",
        type=[
            "pdf",
            "docx",
            "txt",
            "md"
        ]
    )

    if uploaded_file is not None:

        if st.button("⬆ Upload", use_container_width=True):

            with st.spinner("Uploading..."):

                result = upload_document(uploaded_file)

            if result["success"]:

                st.success("Indexed Successfully")

                st.rerun()

            else:

                st.error(result["error"])

    st.write("")

    url = st.text_input(
        "Website URL"
    )

    if st.button(
        "🌐 Ingest URL",
        use_container_width=True
    ):

        if url != "":

            with st.spinner("Reading Website..."):

                result = upload_url(url)

            if result["success"]:

                st.success("Website Indexed")

                st.rerun()

            else:

                st.error(result["error"])

    st.divider()

    st.subheader("Indexed Documents")

    if len(st.session_state.documents) == 0:

        st.info("No documents indexed.")

    else:

        for doc in st.session_state.documents:

            c1, c2 = st.columns([4,1])

            with c1:

                st.write(
                    f"📁 {doc['name']}"
                )

            with c2:

                if st.button(
                    "🗑",
                    key=doc["name"]
                ):

                    delete_document(
                        doc["name"]
                    )

                    st.rerun()

    st.divider()

    st.subheader("📊 Token Usage")

    if st.session_state.usage:

        used = st.session_state.usage["used"]
        limit = st.session_state.usage["limit"]

        st.progress(
            used / limit
        )

        st.write(
            f"**{used:,} / {limit:,}**"
        )

    st.divider()

    if st.button(
        "🗑 Clear Knowledge Base",
        use_container_width=True
    ):

        clear_database()

        st.session_state.messages=[]

        st.rerun()

st.subheader("Chat")

for message in st.session_state.messages:

    if message["role"] == "user":

        st.markdown(
            f"""
            <div class="chat-user">
            <b>You</b><br><br>
            {message["content"]}
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"""
            <div class="chat-bot">
            <b>🤖 Assistant</b><br><br>
            {message["content"]}
            </div>
            """,
            unsafe_allow_html=True
        )

        if "sources" in message:

            with st.expander("📚 Sources Used"):

                for source in message["sources"]:

                    st.markdown(
                        f"""
                        <div class="source-card">

                        <b>{source['filename']}</b>

                        Section : {source['page']}

                        Similarity : {source['score']:.2%}

                        <hr>

                        {source['text'][:350]}...

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

st.write("")
st.write("")

question = st.chat_input(
    "Ask anything about your documents..."
)

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.spinner("Thinking..."):

        result = ask(question)

    if result["success"]:

        answer = result["answer"]
        sources = result["sources"]

    else:

        answer = result.get(
            "error",
            "Something went wrong."
        )

        sources = []

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources
        }
    )

    st.rerun()

st.divider()

c1, c2, c3 = st.columns(3)

with c1:

    if st.button(
        "🧹 Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()

with c2:

    st.download_button(
        "⬇ Download Chat",
        data="\n\n".join(
            [
                f"{m['role'].upper()}:\n{m['content']}"
                for m in st.session_state.messages
            ]
        ),
        file_name="chat_history.txt",
        mime="text/plain",
        use_container_width=True
    )

with c3:

    st.write("")

