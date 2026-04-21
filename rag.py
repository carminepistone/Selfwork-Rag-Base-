import os
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions

from dotenv import load_dotenv
import os

load_dotenv()
OPENAI_KEY = os.environ["OPENAI_API_KEY"]


documents_dir = "resumes"
documents, metadatas, ids = [], [], []
id = 0

for filename in os.listdir(documents_dir):
    if filename.endswith(".txt"):
        with open(os.path.join(documents_dir, filename), 'r') as file:
            chunks = file.read().replace('\n', '.').split('### ')
            for chunk in chunks:
                if not chunk.isspace() and chunk != "":
                    documents.append(chunk)
                    metadatas.append({"source": filename, "info": chunks[1]})
                    ids.append(str(id))
                    id += 1


openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key=OPENAI_KEY,
    model_name="text-embedding-3-small"
)

chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection(
    name="CVs",
    embedding_function=openai_ef
)
collection.add(documents=documents, metadatas=metadatas, ids=ids)


user_question = "mi serve qualcuno per promuovere il mio prodotto"

results = collection.query(query_texts=[user_question], n_results=1)


context = (
    f"CONTESTO: nome file {results['metadatas'][0][0]['source']} "
    f"ecco il paragrafo più significativo: {results['documents'][0][0]} "
    f"ricorda sempre di menzionare il candidato all'inizio e i dati personali alla fine: "
    f"{results['metadatas'][0][0]['info']}"
)

prompt = (
    f"Dato il seguente contesto {context} "
    f"rispondi alla domanda dell'utente: {user_question}\n"
    f"spiegando che nel file individuato c'è il profilo più adatto.\n"
    f"Argomenta la scelta utilizzando il contenuto del testo.\n"
)


client = OpenAI(api_key=OPENAI_KEY)
completion = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "developer", "content": "Sei un assistente HR, specializzato nella ricerca di profili professionali"},
        {"role": "user", "content": prompt}
    ]
)

print(completion.choices[0].message.content)