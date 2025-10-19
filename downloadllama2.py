from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

def download_model():
    # Nombre del modelo Llama 2 de 7B
    model_name = "meta-llama/Llama-2-7b-chat-hf"

    # Descarga del tokenizer
    print("Descargando el tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)

    # Descarga del modelo con asignación automática de dispositivos
    print("Descargando el modelo Llama 2 de 7B...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,  # Optimización para GPUs
        device_map="auto"  # Asignación automática a dispositivos disponibles
    )

    print("Modelo y tokenizer descargados correctamente.")

if __name__ == "__main__":
    download_model()