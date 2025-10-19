from transformers import AutoTokenizer, AutoModelForCausalLM

# Especifica el nombre del modelo que deseas descargar
model_name = "meta-llama/Llama-2-13b-chat-hf"

# Cargar el tokenizer y el modelo desde Hugging Face
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

print("Modelo y tokenizer descargados correctamente.")