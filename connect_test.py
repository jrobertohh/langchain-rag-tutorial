import requests


def verificar_conexion():
    LM_STUDIO_URL = "http://localhost:1234"  # Cambia a 'localhost' para verificar
    try:
        # Verificar si el servidor está disponible
        response = requests.get(f"{LM_STUDIO_URL}/v1/models", timeout=5)
        response.raise_for_status()

        modelos = response.json().get("data", [])
        if modelos:
            print(f"Conexión con el servidor establecida.")
            print(f"Modelo '{modelos[0]['id']}' está cargado en LM Studio.")
        else:
            print("No se encontró ningún modelo cargado en LM Studio.")
    except requests.exceptions.ConnectionError as e:
        print(f"Error de conexión: {e}")
    except requests.exceptions.Timeout as e:
        print(f"Error de tiempo de espera: {e}")
    except requests.exceptions.HTTPError as e:
        print(f"Error HTTP: {e.response.status_code} - {e.response.json()}")
    except Exception as e:
        print(f"Ocurrió un error: {e}")


if __name__ == "__main__":
    verificar_conexion()