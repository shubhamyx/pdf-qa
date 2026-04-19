import gradio as gr
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

chain = None

def process_pdf(pdf_file):
    global chain
    
    loader = PyPDFLoader(pdf_file.name)
    docs = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    
    vectorstore = Chroma.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the context below.
If the answer is not in the context, say "I couldn't find that in the PDF."

Context: {context}
Question: {question}
""")
    
    def format_docs(docs):
        return "\n".join([d.page_content for d in docs])
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return f"PDF loaded. {len(chunks)} chunks created. Ask your questions."

def answer_question(question, history):
    global chain
    if chain is None:
        return "Please upload a PDF first."
    return chain.invoke(question)

with gr.Blocks(title="PDF Q&A") as app:
    gr.Markdown("# PDF Q&A Assistant")
    gr.Markdown("Upload a PDF and ask questions about it.")
    
    with gr.Row():
        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
    
    status = gr.Textbox(label="Status", interactive=False)
    
    pdf_input.change(process_pdf, inputs=[pdf_input], outputs=[status])
    
    chatbot = gr.ChatInterface(
        fn=answer_question,
        chatbot=gr.Chatbot(height=400),
        textbox=gr.Textbox(placeholder="Ask a question about the PDF..."),
    )

app.launch()