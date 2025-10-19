# Usa la imagen base de Python 3.9 slim para minimizar el tamaño del contenedor
FROM python:3.9-slim

# Establece el directorio de trabajo dentro del contenedor
WORKDIR /app

# Instala algunas dependencias básicas del sistema que podrían ser necesarias
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copia el archivo de requerimientos al contenedor
COPY requirements.txt .

# Instala las dependencias de Python desde requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copia todos los archivos de tu proyecto al directorio de trabajo del contenedor
COPY . .

# Corre el script principal o ajusta este comando si tienes uno específico
# Asegúrate de ajustar esto para que coincida con tu script principal o entrada deseada
CMD ["python", "create_database.py"]