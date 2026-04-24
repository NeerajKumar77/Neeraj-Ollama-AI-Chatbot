# integrated_frontend.py
"""
Frontend chat UI that mirrors chatbot.py behavior,
while reusing the same OCR + Ollama streaming logic patterns
from neww.py (kept functionally equivalent).

NOTE: neww.py remains unchanged on disk per your request.
"""

import streamlit as st
import time
import ollama
import pytesseract
from PIL import Image, ImageEnhance
import PyPDF2
import io
import platform
import numpy as np
import cv2
from io import BytesIO
import base64

# -------------------------
# If on Windows, point pytesseract to tesseract.exe (same as neww.py)
# -------------------------
if platform.system() == "Windows":
    pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"

# -------------------------
# Page config & CSS (dark theme)
# -------------------------
st.set_page_config(
    page_title="Neeraj Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    body, .stApp { background-color: #121421 !important; color: #e0e0e0 !important; font-family: Arial, sans-serif; }
    .stChatMessage { padding: 1.5rem !important; border-radius: 8px; margin-bottom: 1rem; }
    [data-testid="stSidebar"] { background-color: #111127; color: #e0e0e0; padding: 1rem; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] .stInfo, [data-testid="stSidebar"] label { color: #e0e0e0; }
    [data-testid="stSidebar"] .stButton button { background-color: #111127; color: #e0e0e0; border: 1px solid #303063; width: 100%; border-radius: 8px; padding: 0.5rem 1rem; transition: all 0.2s; }
    [data-testid="stSidebar"] .stButton button:hover { background-color: #1c1c3f; border-color: #8b94a3; }
    #MainMenu, footer {visibility: hidden;}
    .user-bubble { background-color:#1e1e2f; color:#e0e0e0; padding:8px 12px; border-radius:10px; margin:8px 0; text-align:right; }
    .ai-bubble { background-color:#2a2a4f; color:#e0e0e0; padding:8px 12px; border-radius:10px; margin:8px 0; text-align:left; }
    .small-preview { max-width: 220px; border-radius:8px; border:1px solid #3a3a5f; padding:2px; }
</style>
""", unsafe_allow_html=True)

# -------------------------
# Session state
# -------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # each chat: {"title":..., "messages":[{role,content,files?}]}
if "active_chat_index" not in st.session_state:
    st.session_state.active_chat_index = -1
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "temp_ocr_text" not in st.session_state:
    st.session_state.temp_ocr_text = ""

MODEL_NAME = "gemma:2b"  # same model name

# -------------------------
# Backend helper functions (functionally same as neww.py backend logic)
# -------------------------
def extract_text_from_image_pil(image: Image.Image) -> str:
    """OCR with preprocessing — functionally equivalent to neww.py's image OCR block."""
    try:
        image_for_ocr = image.convert("L")
        width, height = image_for_ocr.size
        if width < 1000:
            image_for_ocr = image_for_ocr.resize((width * 2, height * 2))
        enhancer = ImageEnhance.Contrast(image_for_ocr)
        image_for_ocr = enhancer.enhance(2)
        img_array = np.array(image_for_ocr)
        _, img_array = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        image_for_ocr = Image.fromarray(img_array)
        text = pytesseract.image_to_string(image_for_ocr, lang='eng', config='--oem 3 --psm 6')
        return text.strip()
    except Exception as e:
        return f"[OCR Error] {e}"

def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text from a PDF (same approach used in chatbot.py earlier)."""
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for p in reader.pages:
            txt = p.extract_text()
            if txt:
                pages.append(txt)
        return "\n".join(pages).strip()
    except Exception as e:
        return f"[PDF Error] {e}"

def image_to_thumbnail_b64(pil_image: Image.Image, max_size=220) -> str:
    thumb = pil_image.copy()
    thumb.thumbnail((max_size, max_size))
    buf = BytesIO()
    thumb.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def prepare_file_context_message(files_data):
    """Create a system-style message summarizing uploaded files (keeps behavior similar to create_file_context_message)."""
    context = "You are a helpful AI assistant. The user has provided the following files:\n\n"
    for fd in files_data:
        context += f"--- FILE: {fd.get('name')} ({fd.get('type')}) ---\n"
        content_preview = fd.get('content', '')
        if len(content_preview) > 2000:
            content_preview = content_preview[:2000] + "\n...[truncated]\n"
        context += content_preview + "\n--- END OF FILE ---\n\n"
    context += "Use the information from these files to answer the user's questions accurately."
    return {"role": "system", "content": context}

def prepare_messages_for_ollama(messages):
    """Strip UI-only keys and return list of {'role','content'} for the model."""
    out = []
    for m in messages:
        if not m.get("content") and m.get("role") != "system":
            continue
        out.append({"role": m["role"], "content": m.get("content", "")})
    return out

def stream_ollama_response(messages_for_model):
    """Stream generator for Ollama responses (same usage as in neww.py)."""
    try:
        stream = ollama.chat(model=MODEL_NAME, messages=messages_for_model, stream=True)
        for chunk in stream:
            if "message" in chunk and "content" in chunk["message"]:
                yield chunk["message"]["content"]
    except Exception as e:
        err = str(e)
        if "pull model" in err:
            yield f"Error: Model '{MODEL_NAME}' not found. Run: ollama pull {MODEL_NAME}"
        elif "connection refused" in err:
            yield "Error: Connection refused. Is the Ollama service running?"
        else:
            yield f"Error: {err}"

# -------------------------
# Sidebar: chats (same as chatbot.py)
# -------------------------
with st.sidebar:
    st.title("💬 Conversations")
    if st.button("➕ New Chat", use_container_width=True):
        st.session_state.active_chat_index = -1
        st.session_state.uploader_key += 1
        st.rerun()
    st.divider()
    search_query = st.text_input("🔍 Search chats", placeholder="Search...")
    st.divider()
    if not st.session_state.chat_history:
        st.info("No conversations yet. Start a new chat!")
    else:
        st.subheader("Recent Chats")
        for i, chat in reversed(list(enumerate(st.session_state.chat_history))):
            if search_query and search_query.lower() not in chat["title"].lower():
                continue
            col1, col2 = st.columns([4, 1])
            with col1:
                if st.button(f" {chat['title']}", key=f"chat_{i}", use_container_width=True):
                    st.session_state.active_chat_index = i
                    st.session_state.uploader_key += 1
                    st.rerun()
            with col2:
                if st.button("🗑", key=f"delete_{i}"):
                    st.session_state.chat_history.pop(i)
                    if st.session_state.active_chat_index == i:
                        st.session_state.active_chat_index = -1
                    elif st.session_state.active_chat_index > i:
                        st.session_state.active_chat_index -= 1
                    st.rerun()

# -------------------------
# Main Area: display chat or welcome
# -------------------------
st.title(" Neeraj Chatbot")
st.caption("Powered by Ollama & Gemma | Supports Images, PDFs, and Text Files")

chat_container = st.container()
with chat_container:
    if st.session_state.active_chat_index == -1:
        st.markdown("""
        <div style='text-align: center; padding: 50px 20px;'>
            <h1 style='color: #cde7ff;'>How can i help you?</h1>
            <p style='font-size: 1.1em; color: #9fb7cb;'>Upload files, images, or PDFs to get started. You can talk about the uploaded image in the chat.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        chat = st.session_state.chat_history[st.session_state.active_chat_index]
        st.subheader(chat["title"])
        for msg in chat["messages"]:
            role = msg.get("role")
            if role == "system":
                msg_content = msg.get("content", "")
                preview = msg_content[:240].replace("\n", " ")
                st.markdown(f"<small style='color:#7f9fb3'>[system] {preview}...</small>", unsafe_allow_html=True)
                continue
            # display user bubble with only images
            if role == "user" and msg.get("files"):
                file_html = ""
                for f in msg["files"]:
                    if f.get("type","").startswith("image"):
                        file_html += f"<br><img class='small-preview' src='data:image/png;base64,{f.get('image_b64')}'/>"
                st.markdown(f"<div class='user-bubble'><b>You:</b> {file_html}</div>", unsafe_allow_html=True)
            elif role == "user":
                st.markdown(f"<div class='user-bubble'><b>You:</b> {msg.get('content','')}</div>", unsafe_allow_html=True)
            elif role == "assistant":
                st.markdown(f"<div class='ai-bubble'><b>AI:</b> {msg.get('content','')}</div>", unsafe_allow_html=True)

# -------------------------
# File uploader + input
# -------------------------
st.divider()
col1, col2 = st.columns([1, 5])

with col1:
    uploaded_files = st.file_uploader(
        "📎",
        type=["jpg", "jpeg", "png", "pdf", "txt", "md"],
        accept_multiple_files=True,
        key=f"file_uploader_{st.session_state.uploader_key}",
        label_visibility="collapsed"
    )
with col2:
    prompt = st.chat_input("Message Neeraj Chatbot...")

# -------------------------
# Handling new message + files
# -------------------------
if prompt or uploaded_files:
    # 1. Process uploaded files
    processed_files = []
    if uploaded_files:
        for f in uploaded_files:
            fname = f.name
            ftype = f.type
            try:
                if ftype.startswith("image/"):
                    img_bytes = f.getvalue()
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    ocr_text = extract_text_from_image_pil(pil_img)
                    preview_b64 = image_to_thumbnail_b64(pil_img)
                    processed_files.append({
                        "type": "image",
                        "name": fname,
                        "content": ocr_text,
                        "image_bytes": img_bytes,
                        "image_b64": preview_b64
                    })
                elif ftype == "application/pdf":
                    pdf_bytes = f.getvalue()
                    pdf_text = extract_text_from_pdf_bytes(pdf_bytes)
                    processed_files.append({
                        "type": "pdf",
                        "name": fname,
                        "content": pdf_text
                    })
                elif ftype.startswith("text/") or fname.lower().endswith((".txt", ".md")):
                    text_content = f.getvalue().decode("utf-8", errors="ignore")
                    processed_files.append({
                        "type": "text",
                        "name": fname,
                        "content": text_content
                    })
                else:
                    processed_files.append({
                        "type": "unknown",
                        "name": fname,
                        "content": "[unsupported file type]"
                    })
            except Exception as e:
                processed_files.append({
                    "type": "error",
                    "name": fname,
                    "content": f"[file processing error] {e}"
                })

    # 2. User message content
    user_text = prompt if prompt else "I've uploaded files. Please analyze them."
    user_msg = {"role": "user", "content": user_text}
    if processed_files:
        user_msg["files"] = processed_files

    # 3. New chat vs existing
    if st.session_state.active_chat_index == -1:
        chat_title = user_text[:40] + ("..." if len(user_text) > 40 else "")
        new_chat = {"title": chat_title, "messages": []}
        if processed_files:
            new_chat["messages"].append(prepare_file_context_message(processed_files))
        new_chat["messages"].append(user_msg)
        st.session_state.chat_history.append(new_chat)
        st.session_state.active_chat_index = len(st.session_state.chat_history) - 1
    else:
        current = st.session_state.chat_history[st.session_state.active_chat_index]
        if processed_files:
            current["messages"].append(prepare_file_context_message(processed_files))
        current["messages"].append(user_msg)

    st.session_state.temp_ocr_text = ""  # reset

    # 4. Prepare messages for model and stream response
    messages_for_model = prepare_messages_for_ollama(st.session_state.chat_history[st.session_state.active_chat_index]["messages"])

    # add placeholder assistant message
    st.session_state.chat_history[st.session_state.active_chat_index]["messages"].append({"role": "assistant", "content": ""})
    assistant_index = len(st.session_state.chat_history[st.session_state.active_chat_index]["messages"]) - 1

    placeholder = st.empty()
    accumulated = ""
    try:
        for chunk in stream_ollama_response(messages_for_model):
            accumulated += chunk
            st.session_state.chat_history[st.session_state.active_chat_index]["messages"][assistant_index]["content"] = accumulated
            placeholder.markdown(f"<div class='ai-bubble'><b>AI:</b> {accumulated}</div>", unsafe_allow_html=True)
            time.sleep(0.02)
    except Exception as e:
        err = f"[Streaming Error] {e}"
        st.session_state.chat_history[st.session_state.active_chat_index]["messages"][assistant_index]["content"] = err
        placeholder.markdown(f"<div class='ai-bubble'><b>AI:</b> {err}</div>", unsafe_allow_html=True)

    # finalize title and reset uploader
    final_user_text = user_text
    st.session_state.chat_history[st.session_state.active_chat_index]["title"] = final_user_text[:40] + ("..." if len(final_user_text) > 40 else "")
    st.session_state.uploader_key += 1
    st.rerun()
