import torch
from sentence_transformers import SentenceTransformer, util

# Configuración del modelo y verificación del dispositivo
model_name = "sentence-transformers/all-MiniLM-L6-v2"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SentenceTransformer(model_name).to(device)

print(f"Modelo cargado en: {device}")


# Función para generar y mostrar los embeddings
def generate_embedding(word):
    # Generar embeddings y convertirlos a tensor para la comparación
    embedding = model.encode(word, convert_to_tensor=True)
    print(f"Vector para '{word}': {embedding[:10]}...")  # Muestra los primeros 10 valores del vector
    print(f"Longitud del vector: {len(embedding)}")
    return embedding


# Comparar dos palabras y calcular la similitud coseno
def compare_words(word1, word2):
    embedding1 = generate_embedding(word1)
    embedding2 = generate_embedding(word2)

    # Calcular la similitud coseno
    cosine_similarity = util.pytorch_cos_sim(embedding1, embedding2).item()
    print(f"Comparando ('{word1}', '{word2}'): Similitud coseno: {cosine_similarity}")


# Pruebas con ejemplos
compare_words('apple', 'iphone')
compare_words('banana', 'fruit')
compare_words('teacher', 'educator')
compare_words('dog', 'cat')
compare_words('car', 'vehicle')

# Puedes añadir más palabras para probar la efectividad de los embeddings