import argparse
import os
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
OUT_PATH = "out"  # Directorio de salida para guardar los resultados

PROMPT_TEMPLATE = """
Responde la pregunta basándote únicamente en el siguiente contexto y asegúrate de responder en español:

{context}

---

Pregunta: {question}

NOTA: Responde siempre en español.
"""


# Clase personalizada que encapsula el modelo de embeddings
class EmbeddingFunction:
    def __init__(self, model):
        self.model = model

    def embed_query(self, text):
        # Generar embeddings para una consulta dada
        return self.model.encode(text, convert_to_tensor=True).cpu().numpy().tolist()


def save_output_to_file(file_path, content):
    """Guarda el contenido en un archivo txt."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)  # Asegura que el directorio exista
    with open(file_path, "w", encoding="utf-8") as file:
        file.write(content)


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
        save_output_to_file(os.path.join(OUT_PATH, "output.txt"), "Unable to find matching results.")
        return

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    print(prompt)

    # Cargar el modelo de lenguaje DeepSeek-R1-Distill-Qwen-14B para la generación de respuestas
    model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")  # Reemplaza con tu token

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=token)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,  # Optimización para GPUs
        device_map="auto",         # Asignación automática a CPU/GPU
        use_auth_token=token       # Token de autenticación para acceso al modelo
    )

    # Generar respuesta usando el modelo de lenguaje
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        torch_dtype=torch.float16  # Optimización para GPU
    )

    # Configuración para respuestas largas
    response = generator(
        prompt,
        max_new_tokens=2048,  # Permitir respuestas más largas
        num_return_sequences=1,
        temperature=0.5,
        top_p=0.9
    )
    response_text = response[0]['generated_text']

    # Manejo de respuesta larga
    if len(response_text) > 1024:  # Dividir respuesta si es necesario
        chunks = [response_text[i:i+1024] for i in range(0, len(response_text), 1024)]
        response_text = "\n\n".join(chunks)

    sources = [doc.metadata.get("source", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)

    # Guardar la salida en un archivo dentro del directorio "out"
    save_output_to_file(os.path.join(OUT_PATH, "output.txt"), formatted_response)


if __name__ == "__main__":
    main()