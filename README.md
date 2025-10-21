# Neeraj-Ollama-AI-Chatbot
Neeraj-Ollama-AI-Chatbot
Neeraj Chatbot - Streamlit Frontend
Overview

Neeraj Chatbot is a Streamlit-based AI chatbot interface that integrates Ollama language model streaming and OCR (Optical Character Recognition) for text extraction from images and PDFs.

This frontend mirrors the behavior of chatbot.py while reusing the same file-processing and streaming logic from neww.py without modifying it. Users can chat with the AI, upload files (images, PDFs, text), and receive intelligent responses based on the uploaded content.

Features

AI Chat Interface

Streamlit chat layout with user and AI bubbles.

Dark theme with modern UI customization.

Multiple chat sessions with search and delete functionality.

File Upload and Analysis

Supports image (jpg, jpeg, png) uploads and OCR text extraction.

PDF text extraction using PyPDF2.

Text files (txt, md) support.

Preview of uploaded images as thumbnails.

Streaming Responses

Responses are streamed from Ollama (gemma:2b) for real-time AI feedback.

Handles model errors gracefully with clear messages.

Session Management

Keeps chat history per session.

Supports multiple conversations.

New chats are automatically titled based on user input.

Installation

Clone the repository

git clone git@github.com:NeerajKumar77/Ollama-Neeraj-AI-chatbot.git
cd Ollama-Neeraj-AI-chatbot


Create a virtual environment (optional but recommended)

python3 -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows


Install dependencies

pip install -r requirements.txt


Install Tesseract OCR

Windows: Install Tesseract and ensure the path is updated:

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


macOS/Linux: Install via Homebrew or package manager:

brew install tesseract

Usage

Run the Streamlit app:

streamlit run integrated_frontend.py


Upload images, PDFs, or text files using the sidebar.

Type messages to chat with the AI.

Uploaded files are processed and summarized for AI responses.

Multiple conversations can be managed from the sidebar.

File Handling Logic

Images: Converted to grayscale, enhanced contrast, and OCR extracted using pytesseract.

PDFs: Text is extracted page by page using PyPDF2.

Text/Markdown: Content is read and added to chat messages.

Thumbnails: Images are converted to Base64 for preview in the chat interface.

Customization

Dark Theme: Can be modified in the st.markdown CSS block.

Model: Change MODEL_NAME = "gemma:2b" to use a different Ollama model.

Chat Bubbles: CSS classes .user-bubble and .ai-bubble for styling.

Dependencies

streamlit

ollama

pytesseract

Pillow

PyPDF2

numpy

opencv-python
