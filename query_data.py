import argparse
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    pipeline,
)
from sentence_transformers import SentenceTransformer
import torch

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Responde la pregunta basándote únicamente en el siguiente contexto y asegúrate de responder en español:

{context}

---

Pregunta: {question}

NOTA: Responde siempre en español.
"""


# PROMPT_TEMPLATE = """
# Answer the question based only on the following context:
#
# {context}
#
# ---
#
# Answer the question based on the above context: {question}
# """

# Clase personalizada que encapsula el modelo de embeddings
class EmbeddingFunction:
    def __init__(self, model):
        self.model = model

    def embed_query(self, text):
        # Generar embeddings para una consulta dada
        return self.model.encode(text, convert_to_tensor=True).cpu().numpy().tolist()


def main():
    # Crear CLI.
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    # Inicializar el modelo de embeddings para que use la GPU
    embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"  # El modelo usado en create_database.py
    embedding_model = SentenceTransformer(embedding_model_name, device='cuda')  # Configura el modelo para usar GPU
    embedding_function = EmbeddingFunction(embedding_model)  # Usar la clase personalizada

    # Preparar la base de datos con la clase de embeddings
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Realizar la búsqueda en la base de datos
    results = db.similarity_search_with_relevance_scores(query_text, k=3)
    if len(results) == 0 or results[0][1] < 0.4:  # Umbral ajustado a 0.5 para obtener más coincidencias
        print(f"Unable to find matching results.")
        return

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print(prompt)

    # Cargar el modelo de lenguaje Llama 2 para la generación de respuestas
    model_name = "meta-llama/Llama-2-7b-chat-hf"  # Asegúrate de tener permisos para usar este modelo.
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"  # Configurado para asignación automática de dispositivos
    )

    # Generar respuesta usando el modelo de lenguaje
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        torch_dtype=torch.float16  # Optimización para GPU
    )
    # Aumentar `max_new_tokens` para generar respuestas más largas
    response = generator(prompt, max_new_tokens=700, num_return_sequences=1, temperature=0.7, top_p=0.9)
    response_text = response[0]['generated_text']

    sources = [doc.metadata.get("source", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)


if __name__ == "__main__":
    main()