from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.schema import Document
import re
import requests
from bs4 import BeautifulSoup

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
    response = requests.get(url, timeout=10, headers = headers)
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

def split_documents(docs, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,

    )
    text_chunks = splitter.split_documents(docs)
    return text_chunks

def create_vectorstore(chunks):
    embeddings = OllamaEmbeddings(model="bge-m3:567m", base_url="http://127.0.0.1:11434")
    vectordb = Chroma.from_documents(chunks, embeddings)
    return vectordb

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

def ask_question(vectordb, qa_chain, question, top_k=5):
    docs = vectordb.similarity_search(question, k=top_k)
    context = "\n\n".join([doc.page_content for doc in docs])
    answer = qa_chain.invoke({"text": context, "question": question})
    return answer


if __name__ == "__main__":
    url = "http://localhost/index.php?act=quy&id=13"
    docs = load_document(url)
    chunks = split_documents(docs)
    vectordb = create_vectorstore(chunks)
    qa_chain = setup_qa_chain()
    question = "Quỹ D&TAlert là gì?"
    answer = ask_question(vectordb, qa_chain, question)
    print(answer.content)
