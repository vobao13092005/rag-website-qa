import re
import requests
from bs4 import BeautifulSoup

from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.schema import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

headers = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;"
        "q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9,vi;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "DNT": "1",
    "Referer": "https://www.google.com/",
}

def load_document(url):
    try:
        response = requests.get(url, timeout=10, headers=headers)
        response.raise_for_status()
        html = response.text

        soup = BeautifulSoup(html, "html.parser")

        for tag in soup(["script", "style"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)

        text = re.sub(r"\n{2,}", "\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = text.strip()

        return [Document(page_content=text, metadata={"source": url})]
    
    except requests.exceptions.RequestException as e:
        print(f"Lỗi khi tải URL {url}: {e}")
        return []

def split_documents(docs, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    text_chunks = splitter.split_documents(docs)
    return text_chunks

def create_vectorstore(chunks):
    try:
        embeddings = OllamaEmbeddings(model="bge-m3:567m", base_url="http://127.0.0.1:11434")
        vectordb = Chroma.from_documents(chunks, embeddings)
        return vectordb
    except Exception as e:
        print(f"Lỗi khi tạo vector store (hãy kiểm tra Ollama server): {e}")
        return None

def setup_qa_chain():
    prompt = PromptTemplate(
        template="""
Bối cảnh: Bạn là một trợ lý AI chuyên về phân tích và trích xuất thông tin. Nhiệm vụ của bạn là đọc một văn bản được cung cấp và trả lời một câu hỏi liên quan đến văn bản đó.

Quy tắc BẮT BUỘC:

- Chỉ dựa vào văn bản: Bạn TUYỆT ĐỐI chỉ được sử dụng thông tin có trong `<văn_bản>` để trả lời.
- Không suy diễn hoặc dùng kiến thức ngoài: Không được thêm bất kỳ thông tin, giả định, hoặc kiến thức bên ngoài nào không được nêu rõ trong văn bản.
- Ngôn ngữ: Câu trả lời phải bằng Tiếng Việt.

Yêu cầu về chất lượng câu trả lời:

- Chính xác: Trích xuất và trình bày lại thông tin một cách chính xác như trong văn bản.
- Toàn diện: Đảm bảo câu trả lời bao gồm tất cả các chi tiết liên quan từ văn bản để trả lời đầy đủ cho câu hỏi (nếu có).
- Rõ ràng: Viết rành mạch, súc tích và dễ hiểu.

---

Đầu vào:

<văn_bản>
{text}
</văn_bản>

<câu_hỏi>
{question}
</câu_hỏi>

Trả lời:
        """,
        input_variables=["text", "question"]
    )
    llm = ChatOllama(model="gemma3:4b", base_url="http://127.0.0.1:11434")
    pipeline = prompt | llm
    return pipeline

def ask_question(retriever, qa_chain, question):
    """
    Sử dụng retriever (EnsembleRetriever) để lấy văn bản
    và đưa vào QA chain.
    """
    print("Đang tìm kiếm tài liệu...")
    docs = retriever.invoke(question)
    
    if not docs:
        print("Không tìm thấy tài liệu liên quan.")
        return "Không tìm thấy thông tin liên quan trong văn bản được cung cấp."

    context = "\n\n".join([doc.page_content for doc in docs])
    
    print("Đang tạo câu trả lời...")
    answer = qa_chain.invoke({"text": context, "question": question})
    return answer.content

if __name__ == "__main__":
    url = "https://vnexpress.net/ceo-trung-quoc-gia-ngheo-di-xem-mat-4964182.html"
    question = "Đối tượng trong bài báo sở hữu những doanh nghiệp nào?"
    
    docs = load_document(url)
    if not docs:
        print("Không thể tải hoặc xử lý tài liệu. Kết thúc chương trình.")
        exit()
        
    chunks = split_documents(docs)
    if not chunks:
        print("Không thể chia nhỏ tài liệu. Kết thúc chương trình.")
        exit()

    print(f"Đã tải và chia nhỏ tài liệu thành {len(chunks)} chunks.")

    vectordb = create_vectorstore(chunks)
    if not vectordb:
        exit()
        
    semantic_retriever = vectordb.as_retriever(search_kwargs={"k": 5})
    print("Đã tạo Semantic Retriever (Chroma + BGE-M3).")

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = 5
    print("Đã tạo Keyword Retriever (BM25).")

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, semantic_retriever],
        weights=[0.5, 0.5] 
    )
    print("Đã tạo Ensemble Retriever (Hybrid Search).")

    qa_chain = setup_qa_chain()
    
    print(f"\nCâu hỏi: {question}")
    
    answer = ask_question(ensemble_retriever, qa_chain, question)
    
    print("\n--- Câu trả lời ---")
    print(answer)
    print("--------------------")