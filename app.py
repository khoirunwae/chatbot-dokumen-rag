import os
import tempfile
import time
import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader, Docx2txtLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# ==============================================================================
# KONFIGURASI HALAMAN WEB
# ==============================================================================
st.set_page_config(
    page_title="AI Document Q&A (Online RAG)",
    page_icon="☁️",
    layout="wide"
)

st.title("☁️ Sistem Tanya Jawab Dokumen (Cloud RAG)")
st.markdown("""
Arsitektur **Retrieval-Augmented Generation (RAG)** ringan berbasis **PyMuPDF**, **FAISS**, 
dan **Gemini API** untuk analisis dokumen Bahasa Indonesia maupun Inggris secara instan.
""")

# ==============================================================================
# AMBIL API KEY (DARI SECRETS STREAMLIT CLOUD ATAU INPUT SIDEBAR)
# ==============================================================================
default_api_key = ""
try:
    if "GEMINI_API_KEY" in st.secrets:
        default_api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

# ==============================================================================
# PEMROSESAN DOKUMEN CEPAT (PYMUPDF, DOCX, TXT)
# ==============================================================================
def process_uploaded_files(uploaded_files):
    all_documents = []

    for uploaded_file in uploaded_files:
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_file_path = tmp_file.name

        try:
            if file_extension == ".pdf":
                loader = PyMuPDFLoader(tmp_file_path)
            elif file_extension == ".docx":
                loader = Docx2txtLoader(tmp_file_path)
            elif file_extension == ".txt":
                loader = TextLoader(tmp_file_path, encoding="utf-8")
            else:
                st.warning(f"Format file {uploaded_file.name} tidak didukung.")
                continue

            docs = loader.load()
            for doc in docs:
                doc.page_content = " ".join(doc.page_content.split())
                doc.metadata["source"] = uploaded_file.name
                if "page" in doc.metadata:
                    doc.metadata["page"] = doc.metadata["page"] + 1
            all_documents.extend(docs)

        finally:
            if os.path.exists(tmp_file_path):
                os.remove(tmp_file_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(all_documents)
    chunks = [c for c in chunks if len(c.page_content.strip()) > 30]
    return chunks

# ==============================================================================
# SIDEBAR PENGATURAN & UNGGAH DOKUMEN
# ==============================================================================
with st.sidebar:
    st.header("1. Konfigurasi API")
    if default_api_key:
        api_key = default_api_key
        st.success("API Key terhubung dari Secrets.")
    else:
        api_key = st.text_input(
            "Masukkan Gemini API Key",
            type="password",
            help="Dapatkan API Key gratis di aistudio.google.com"
        )

    st.divider()
    st.header("2. Unggah Dokumen")
    uploaded_files = st.file_uploader(
        "Pilih file referensi (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    process_btn = st.button("Proses Dokumen", type="primary", use_container_width=True)

    if st.button("Reset Percakapan", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()
    st.markdown("### Parameter Pencarian")
    top_k = st.slider(
        "Jumlah Potongan Konteks (Top-K)",
        min_value=1, max_value=8, value=4,
        help="Jumlah bagian dokumen paling relevan yang dibaca AI sebelum menjawab."
    )

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if process_btn:
    if not api_key:
        st.sidebar.error("Masukkan Gemini API Key terlebih dahulu.")
    elif not uploaded_files:
        st.sidebar.error("Silakan unggah minimal satu dokumen terlebih dahulu.")
    else:
        start_time = time.time()
        with st.spinner("Mengekstrak teks & membuat indeks vektor..."):
            try:
                chunks = process_uploaded_files(uploaded_files)
                if not chunks:
                    st.sidebar.error("Teks tidak terbaca. Pastikan PDF bukan hasil scan gambar murni.")
                else:
                    embeddings = GoogleGenerativeAIEmbeddings(
                        model="models/gemini-embedding-001",
                        google_api_key=api_key
                    )

                    # Proses bertahap maksimal 80 chunk per menit agar aman dari limit 429
                    batch_size = 80
                    vector_store = None
                    progress_bar = st.sidebar.progress(0)
                    status_text = st.sidebar.empty()
                    total_batches = (len(chunks) + batch_size - 1) // batch_size

                    for i in range(0, len(chunks), batch_size):
                        batch = chunks[i:i + batch_size]
                        if vector_store is None:
                            vector_store = FAISS.from_documents(batch, embeddings)
                        else:
                            vector_store.add_documents(batch)

                        current_batch = (i // batch_size) + 1
                        progress_bar.progress(current_batch / total_batches)

                        # Jeda hanya jika masih ada sisa batch berikutnya
                        if i + batch_size < len(chunks):
                            status_text.info(f"Jeda 65 detik (reset kuota gratis) untuk bagian {current_batch + 1}/{total_batches}...")
                            time.sleep(65)

                    progress_bar.empty()
                    status_text.empty()
                    st.session_state.vector_store = vector_store
                    st.session_state.chat_history = []
                    elapsed = time.time() - start_time
                    st.sidebar.success(
                        f"Selesai dalam {elapsed:.1f} detik! ({len(chunks)} bagian teks dari {len(uploaded_files)} file)"
                    )
            except Exception as e:
                st.sidebar.error(f"Terjadi kesalahan: {e}")

# ==============================================================================
# AREA TANYA JAWAB
# ==============================================================================
st.header("3. Ajukan Pertanyaan ke Dokumen")

if st.session_state.vector_store is None:
    st.info("👈 Masukkan API Key (jika belum diatur), unggah dokumen di panel kiri, lalu klik **Proses Dokumen**.")
else:
    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.markdown(chat["content"])
            if "sources" in chat:
                with st.expander("Lihat Sumber Kutipan Dokumen"):
                    for idx, src in enumerate(chat["sources"]):
                        page_info = f" | Halaman {src.metadata['page']}" if "page" in src.metadata else ""
                        st.markdown(f"**Kutipan {idx+1}** (`{src.metadata.get('source', 'Dokumen')}`{page_info}):")
                        st.caption(src.page_content)

    user_question = st.chat_input("Tanyakan isi dokumen Anda...")

    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Membaca dokumen & menyusun jawaban..."):
                try:
                    llm = ChatGoogleGenerativeAI(
                        model="gemini-3.5-flash-lite",
                        google_api_key=api_key,
                        temperature=0.2
                    )

                    prompt_template = """Anda adalah asisten analisis dokumen yang akurat dan objektif.
Jawab pertanyaan pengguna HANYA berdasarkan konteks dokumen di bawah ini.

Aturan wajib:
1. Gunakan bahasa yang sama dengan bahasa pertanyaan pengguna.
2. Jawab dengan struktur yang jelas, rapi, dan mudah dibaca (gunakan poin-poin jika perlu).
3. Jika informasi tidak ditemukan di dalam konteks, katakan: "Informasi tersebut tidak ditemukan di dalam dokumen." Jangan mengarang jawaban.

Konteks Dokumen:
{context}

Pertanyaan: {question}
Jawaban:"""
                    PROMPT = PromptTemplate(
                        template=prompt_template, input_variables=["context", "question"]
                    )

                    qa_chain = RetrievalQA.from_chain_type(
                        llm=llm,
                        chain_type="stuff",
                        retriever=st.session_state.vector_store.as_retriever(search_kwargs={"k": top_k}),
                        return_source_documents=True,
                        chain_type_kwargs={"prompt": PROMPT}
                    )

                    response = qa_chain.invoke({"query": user_question})
                    answer = response["result"]
                    source_docs = response["source_documents"]

                    st.markdown(answer)

                    with st.expander("Lihat Sumber Kutipan Dokumen"):
                        for idx, src in enumerate(source_docs):
                            page_info = f" | Halaman {src.metadata['page']}" if "page" in src.metadata else ""
                            st.markdown(f"**Kutipan {idx+1}** (`{src.metadata.get('source', 'Dokumen')}`{page_info}):")
                            st.caption(src.page_content)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_docs
                    })
                except Exception as e:
                    st.error(f"Gagal memproses jawaban: {e}")
