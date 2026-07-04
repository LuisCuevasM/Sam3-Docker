"""
Cliente para llamar a la API de SAM3 desde Grassogen (u otro servicio).

Uso:
    from sam3_client import Sam3Client

    client = Sam3Client("http://sam3:5000")
    mask_image = client.segment(image_path="tabla.png", text="cup")
    mask_image.save("mask.png")
"""
import io
import os
import requests
from PIL import Image

_DEFAULT_URL = os.environ.get("SAM3_URL", "http://sam3:5000")


class Sam3Client:
    def __init__(self, base_url: str = _DEFAULT_URL, timeout: int = 60):
        self.base_url = base_url.rstrip("/")
        self.timeout  = timeout

    def segment(self, image_path: str, text: str) -> Image.Image:
        """
        Envía imagen + texto, recibe recorte RGBA (fondo transparente).
        Lanza requests.HTTPError si el servidor responde con error.
        """
        with open(image_path, "rb") as f:
            response = requests.post(
                f"{self.base_url}/segment",
                files={"image": f},
                data={"text": text},
                timeout=self.timeout,
            )
        response.raise_for_status()
        score = response.headers.get("X-Score", "?")
        print(f"[SAM3] '{text}' — score: {score}")
        return Image.open(io.BytesIO(response.content))

    def segment_mask(self, image_path: str, text: str) -> Image.Image:
        """
        Igual que segment() pero devuelve máscara binaria en escala de grises.
        """
        with open(image_path, "rb") as f:
            response = requests.post(
                f"{self.base_url}/segment/mask",
                files={"image": f},
                data={"text": text},
                timeout=self.timeout,
            )
        response.raise_for_status()
        score = response.headers.get("X-Score", "?")
        print(f"[SAM3] '{text}' mask — score: {score}")
        return Image.open(io.BytesIO(response.content))


# ── Ejemplo de uso directo ───────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    image_file = sys.argv[1] if len(sys.argv) > 1 else "/workspace/image.png"
    object_text = sys.argv[2] if len(sys.argv) > 2 else "object"

    client = Sam3Client("http://localhost:5000")

    cutout = client.segment(image_file, object_text)
    cutout.save(f"/workspace/cutout_{object_text.replace(' ', '_')}.png")
    print(f"Guardado: cutout_{object_text.replace(' ', '_')}.png")

    mask = client.segment_mask(image_file, object_text)
    mask.save(f"/workspace/mask_{object_text.replace(' ', '_')}.png")
    print(f"Guardado: mask_{object_text.replace(' ', '_')}.png")
