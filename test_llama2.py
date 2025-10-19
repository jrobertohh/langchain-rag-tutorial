from transformers import LlamaForCausalLM, LlamaTokenizer
import torch

# Nombre del modelo (asegúrate de tener acceso a este modelo)
model_name = "meta-llama/Llama-2-13b-chat-hf"

# Cargar el tokenizador y el modelo
print("Cargando el modelo y el tokenizador...")
tokenizer = LlamaTokenizer.from_pretrained(model_name)
model = LlamaForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16)

# Frase de prueba para la generación de texto
input_text = "Describe the advantages of using Llama 2 for natural language processing tasks."

# Tokenización de la entrada
inputs = tokenizer(input_text, return_tensors="pt").to("cuda")

# Generar texto
print("Generando respuesta...")
output = model.generate(**inputs, max_length=150, do_sample=True, top_p=0.95, temperature=0.7)

# Decodificar y mostrar la salida
generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print("\nRespuesta generada:")
print(generated_text)