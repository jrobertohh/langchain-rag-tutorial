import os
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def download_model():
    # Dirección del modelo en Hugging Face
    model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

    # Tu token personal de Hugging Face
    token = os.getenv("HUGGINGFACEHUB_API_TOKEN")  # Reemplaza con tu token

    try:
        print("Descargando el tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=token)

        print("Descargando el modelo...")
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,  # Optimizado para GPUs
            device_map="auto",          # Asignación automática de CPU/GPU
            use_auth_token=token        # Autenticación con tu token
        )

        print("Modelo y tokenizer descargados correctamente.")
        return tokenizer, model

    except Exception as e:
        print(f"Error al descargar el modelo o tokenizer: {e}")
        print("Verifica que el modelo exista y que tienes acceso a él.")
        return None, None

if __name__ == "__main__":
    tokenizer, model = download_model()