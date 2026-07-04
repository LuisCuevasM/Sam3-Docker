"""
SAM3 Flask API
POST /segment      — imagen + texto  → PNG del objeto (RGBA)
POST /segment/mask — imagen + texto  → PNG máscara binaria
POST /segment/all  — solo imagen     → JSON con todos los objetos detectados
"""
import sys
sys.path.insert(0, "/workspace/sam3")

import base64
import io
import os
import numpy as np
import torch
from PIL import Image
from flask import Flask, request, send_file, jsonify

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# ── Configuración ────────────────────────────────────────────────────────────
SAM3_ROOT       = "/workspace/sam3"
CHECKPOINT_PATH = f"{SAM3_ROOT}/checkpoints/sam3.1_multiplex.pt"
BPE_PATH        = f"{SAM3_ROOT}/sam3/assets/bpe_simple_vocab_16e6.txt.gz"

app = Flask(__name__)

# ── Carga del modelo al iniciar (una sola vez) ───────────────────────────────
print("Cargando modelo SAM3.1...")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

_model = build_sam3_image_model(
    bpe_path=BPE_PATH,
    checkpoint_path=CHECKPOINT_PATH,
    load_from_HF=False,
)
print("Modelo listo.")


def _run_inference(image: Image.Image, text: str):
    """Devuelve (máscara bool [H,W], score) del objeto con mayor score."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        processor = Sam3Processor(_model, confidence_threshold=0.0)
        state = processor.set_image(image)
        processor.reset_all_prompts(state)
        state = processor.set_text_prompt(state=state, prompt=text)

    masks  = state["masks"]   # [N, 1, H, W]
    scores = state["scores"]  # [N]

    best   = int(scores.argmax())
    mask   = masks[best, 0].cpu().numpy() > 0   # bool [H, W]
    score  = float(scores[best])
    return mask, score


def _run_inference_all(image: Image.Image, text: str = "object"):
    """Devuelve todas las máscaras detectadas como lista de dicts."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        processor = Sam3Processor(_model, confidence_threshold=0.0)
        state = processor.set_image(image)
        processor.reset_all_prompts(state)
        state = processor.set_text_prompt(state=state, prompt=text)

    masks  = state["masks"].cpu().numpy()   # [N, 1, H, W]
    scores = state["scores"].cpu().float().numpy()
    boxes  = state["boxes"].cpu().float().numpy()   # [N, 4] x0 y0 x1 y1

    objects = []
    for i in range(masks.shape[0]):
        m = masks[i, 0] > 0   # bool [H, W]
        score = float(scores[i])

        # centroide
        ys, xs = np.where(m)
        if len(xs) == 0:
            continue
        cx, cy = int(xs.mean()), int(ys.mean())

        # máscara binaria como PNG base64
        mask_img = Image.fromarray((m * 255).astype(np.uint8), mode="L")
        buf = io.BytesIO()
        mask_img.save(buf, format="PNG")
        mask_b64 = base64.b64encode(buf.getvalue()).decode()

        x0, y0, x1, y1 = boxes[i].tolist()
        objects.append({
            "id":       i,
            "score":    round(score, 4),
            "centroid": {"x": cx, "y": cy},
            "bbox":     {"x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1)},
            "mask_png": mask_b64,   # decodificar con base64.b64decode(...)
        })

    # ordenar por score descendente
    objects.sort(key=lambda o: o["score"], reverse=True)
    return objects


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/segment", methods=["POST"])
def segment():
    """
    Multipart form:
      - image : archivo de imagen (PNG/JPG/…)
      - text  : nombre del objeto a segmentar

    Respuesta:
      - Content-Type: image/png
      - PNG con fondo transparente (RGBA), solo el objeto visible
      - Header  X-Score: score de la predicción
      - Header  X-Text:  texto recibido
    """
    if "image" not in request.files:
        return jsonify({"error": "campo 'image' requerido"}), 400
    if "text" not in request.form:
        return jsonify({"error": "campo 'text' requerido"}), 400

    text  = request.form["text"].strip()
    image = Image.open(request.files["image"].stream).convert("RGB")

    mask, score = _run_inference(image, text)

    # Recorte con fondo transparente
    img_np = np.array(image)
    rgba   = np.zeros((*img_np.shape[:2], 4), dtype=np.uint8)
    rgba[..., :3] = img_np
    rgba[..., 3]  = (mask * 255).astype(np.uint8)
    cutout = Image.fromarray(rgba, mode="RGBA")

    buf = io.BytesIO()
    cutout.save(buf, format="PNG")
    buf.seek(0)

    return send_file(
        buf,
        mimetype="image/png",
        as_attachment=False,
        download_name=f"mask_{text.replace(' ', '_')}.png",
    ), 200, {
        "X-Score": f"{score:.4f}",
        "X-Text":  text,
    }


@app.route("/segment/mask", methods=["POST"])
def segment_mask():
    """
    Igual que /segment pero devuelve la máscara binaria (L, 8-bit).
    Blanco = objeto, negro = fondo.
    """
    if "image" not in request.files:
        return jsonify({"error": "campo 'image' requerido"}), 400
    if "text" not in request.form:
        return jsonify({"error": "campo 'text' requerido"}), 400

    text  = request.form["text"].strip()
    image = Image.open(request.files["image"].stream).convert("RGB")

    mask, score = _run_inference(image, text)

    mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
    buf = io.BytesIO()
    mask_img.save(buf, format="PNG")
    buf.seek(0)

    return send_file(
        buf,
        mimetype="image/png",
        as_attachment=False,
        download_name=f"binary_mask_{text.replace(' ', '_')}.png",
    ), 200, {
        "X-Score": f"{score:.4f}",
        "X-Text":  text,
    }


@app.route("/segment/all", methods=["POST"])
def segment_all():
    """
    Detecta TODOS los objetos en la imagen sin necesidad de nombrarlos.

    Multipart form:
      - image : archivo de imagen de la mesa
      - text  : (opcional) prompt genérico, por defecto "object"

    Respuesta JSON:
      {
        "count": N,
        "prompt": "object",
        "objects": [
          {
            "id": 0,
            "score": 0.92,
            "centroid": {"x": 320, "y": 240},
            "bbox":     {"x0": 100, "y0": 80, "x1": 540, "y1": 400},
            "mask_png": "<base64 PNG binario>"
          },
          ...
        ]
      }
    """
    if "image" not in request.files:
        return jsonify({"error": "campo 'image' requerido"}), 400

    text  = request.form.get("text", "object").strip()
    image = Image.open(request.files["image"].stream).convert("RGB")

    objects = _run_inference_all(image, text)

    return jsonify({
        "count":   len(objects),
        "prompt":  text,
        "objects": objects,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
