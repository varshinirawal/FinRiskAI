from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI
from dotenv import load_dotenv
import os
def load_knowledge():
    with open('knowledge.txt','r',encoding='utf-8') as file :
        text=file.read()
        total_characters=len(text)
        total_words=len(text.split())
        data_type=type(text)
        return text,total_characters,total_words, data_type
# data,len_of_data,words_count,dtype = load_knowledge()
# print(data[:200])
# print(len_of_data,'\n',words_count,'\n',dtype)

def chunking(text,chunk_size=150,overlap=25):
    words=text.split()
    chunk=[]
    step=chunk_size - overlap
    for i in range(0,len(words),step):
        selected_words=words[i : i+chunk_size]
        chunk_text=" ".join(selected_words)
        chunk.append(chunk_text)

        if i+chunk_size >= len(words):
            break
    total_chunks=len(chunk)
    return chunk ,total_chunks

# result,length=chunking(data)
# print(length,result[:2])
# print(result[0].split()[-25:])
# print(result[1].split()[:25])

model=SentenceTransformer("all-MiniLM-L6-v2")
def generate_embeddings(chunks):
    embeddings=model.encode(chunks,show_progress_bar=True)
    return embeddings

# emd=generate_embeddings(result)
# print(emd,type(emd),emd.shape)


def store_embeddings(chunks,embeddings):
    client=chromadb.PersistentClient(path='chroma_db')
    collection =client.get_collection(name="basel_framework")
    ids=[f"chunk[{i}]" for i in range(len(embeddings))]
    collection.upsert(ids=ids,documents=chunks,embeddings=embeddings)
    count=collection.count()
    return collection ,count

# store,ct=store_embeddings(result,emd)
# print(store,ct)

def semantic_search(query,collection):
    embedded_query=generate_embeddings(query)
    search_result=collection.query(query_embeddings=embedded_query,n_results=3,include=["documents", "distances"])
    return search_result['documents'][0]

# user_query=input("Enter your financial question : ")
# search,docs=semantic_search(user_query,store)
# print(search,docs)
client = chromadb.PersistentClient(path="chroma_db")
store = client.get_collection(name="basel_framework")
ct = store.count()

# print(store, ct)
# def generate_answer(query,documents):
# output=semantic_search(user_query,store)


load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OpenRouter API key not found")

api_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)

def generate_answer(query, documents):

    context = "\n\n".join(documents)

    system_prompt = """
    You are FinRiskAI, a banking risk and regulatory assistant.

    Answer questions using only the provided Basel Framework context.
    Explain financial concepts clearly and accurately.
    Include relevant formulas when supported by the context.

    If the context contains insufficient information,
    explicitly state that the available information is insufficient.

    Do not invent financial figures or regulatory requirements.
    """

    user_prompt = f"""
    Context:
    {context}

    Question:
    {query}
    """

    response = api_client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2,
        max_tokens=1500
    )

    answer = response.choices[0].message.content
    print("Model:", response.model)
    print("Finish reason:", response.choices[0].finish_reason)
    print("Message:", response.choices[0].message)
    print("Token usage:", response.usage)
    if not answer:
        return "The model returned an empty response. Please try again."

    return answer



#
# docs = semantic_search(user_query, store)
#
# answer = generate_answer(user_query, docs)

# print("\nFinRiskAI:\n")
# print(answer)

if __name__ == "__main__":
    user_query = input("Enter your financial question: ")
    docs = semantic_search(user_query, store)
    answer = generate_answer(user_query, docs)
    print(answer)