import sys
sys.path.insert(0, "/workspace/sam3")

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def show_masks(ax, masks_tensor, scores, threshold=0.0, color=(1, 0, 0)):
    """Superpone todas las máscaras con score > threshold."""
    n = masks_tensor.shape[0]
    for i in range(n):
        if scores[i] <= threshold:
            continue
        m = masks_tensor[i, 0].cpu().numpy() > 0
        h, w = m.shape
        rgba = np.zeros((h, w, 4), dtype=np.float32)
        rgba[m] = [*color, 0.5]
        ax.imshow(rgba)


# ── setup ──────────────────────────────────────────────────────────────────
sam3_root = "/workspace/sam3"
checkpoint_path = f"{sam3_root}/checkpoints/sam3.1_multiplex.pt"
bpe_path = f"{sam3_root}/sam3/assets/bpe_simple_vocab_16e6.txt.gz"
image_path = "/workspace/image.png"

text_prompt = sys.argv[1] if len(sys.argv) > 1 else input("Objeto a buscar: ")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print("Cargando modelo SAM 3.1...")
with torch.autocast("cuda", dtype=torch.bfloat16):

    model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=checkpoint_path,
        load_from_HF=False,
    )
    print("Modelo cargado.")

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    print(f"Imagen: {width}x{height}")

    # confidence_threshold=0.0 para ver todas las predicciones
    processor = Sam3Processor(model, confidence_threshold=0.0)
    inference_state = processor.set_image(image)

    # ── Texto prompt ────────────────────────────────────────────────────────
    print(f"\n[Texto] Buscando: '{text_prompt}'")
    processor.reset_all_prompts(inference_state)
    inference_state = processor.set_text_prompt(state=inference_state, prompt=text_prompt)

    masks = inference_state["masks"]        # [N, 1, H, W]
    scores = inference_state["scores"]      # [N]
    boxes = inference_state["boxes"]        # [N, 4]
    print(f"  Predicciones: {masks.shape[0]}, scores: {scores.cpu().float().numpy().round(3)}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(image); axes[0].set_title("Original"); axes[0].axis("off")
    axes[1].imshow(image); axes[1].set_title(f"SAM 3.1 - texto: '{text_prompt}'"); axes[1].axis("off")

    colors = plt.cm.Set1(np.linspace(0, 1, masks.shape[0]))
    for i in range(masks.shape[0]):
        m = masks[i, 0].cpu().numpy() > 0
        rgba = np.zeros((*m.shape, 4), dtype=np.float32)
        rgba[m] = [*colors[i][:3], 0.5]
        axes[1].imshow(rgba)
        # dibuja score
        if m.any():
            ys, xs = np.where(m)
            axes[1].text(xs.mean(), ys.min() - 3, f"{scores[i]:.2f}",
                         color="white", fontsize=7, ha="center",
                         bbox=dict(facecolor="black", alpha=0.5, pad=1))

    plt.tight_layout()
    plt.savefig("/workspace/result_text_prompt.png", dpi=150, bbox_inches="tight")
    print("  Guardado: /workspace/result_text_prompt.png")
    plt.close()

    # ── Test 2: bounding box centrado ───────────────────────────────────────
    print("\n[Test 2] Bounding box (50% centro de la imagen)")
    bw, bh = width * 0.5, height * 0.5
    x0, y0 = (width - bw) / 2, (height - bh) / 2
    box_xywh = torch.tensor([[x0, y0, bw, bh]])
    box_cxcywh = box_xywh_to_cxcywh(box_xywh)
    norm_box = normalize_bbox(box_cxcywh, width, height).flatten().tolist()

    processor.reset_all_prompts(inference_state)
    inference_state = processor.add_geometric_prompt(
        state=inference_state, box=norm_box, label=True
    )

    masks_box = inference_state["masks"]
    scores_box = inference_state["scores"]
    print(f"  Predicciones: {masks_box.shape[0]}, scores: {scores_box.cpu().float().numpy().round(3)}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(image)
    axes[0].add_patch(patches.Rectangle((x0, y0), bw, bh, lw=2, edgecolor="lime", facecolor="none"))
    axes[0].set_title("Bbox prompt (verde)"); axes[0].axis("off")
    axes[1].imshow(image); axes[1].set_title("SAM 3.1 - bbox"); axes[1].axis("off")

    colors2 = plt.cm.Set2(np.linspace(0, 1, masks_box.shape[0]))
    for i in range(masks_box.shape[0]):
        m = masks_box[i, 0].cpu().numpy() > 0
        rgba = np.zeros((*m.shape, 4), dtype=np.float32)
        rgba[m] = [*colors2[i][:3], 0.5]
        axes[1].imshow(rgba)
        if m.any():
            ys, xs = np.where(m)
            axes[1].text(xs.mean(), ys.min() - 3, f"{scores_box[i]:.2f}",
                         color="white", fontsize=7, ha="center",
                         bbox=dict(facecolor="black", alpha=0.5, pad=1))

    plt.tight_layout()
    plt.savefig("/workspace/result_bbox_prompt.png", dpi=150, bbox_inches="tight")
    print("  Guardado: /workspace/result_bbox_prompt.png")
    plt.close()

print("\nPrueba completada. Resultados en /workspace/")
