# Integración SAM3 → GRASPGEN

## Arquitectura

```
GRASPGEN Docker                        SAM3 Docker
──────────────────                     ──────────────────────
1. Captura imagen cámara
2. Define objeto a buscar
3. POST imagen + texto     ──────────► /segment/mask
                           ◄──────────  PNG máscara binaria
4. Procesa máscara


---

## API SAM3

| Campo      | Valor |
|------------|-------|
| URL        | `http://sam3:5000/segment/mask` |
| Método     | `POST` |
| Body       | `multipart/form-data` |
| `image`    | archivo PNG/JPG de la mesa |
| `text`     | nombre del objeto a segmentar |
| Respuesta  | PNG binario — blanco=objeto, negro=fondo |
| `X-Score`  | header con confianza de la predicción (0.0–1.0) |

---

## Implementación en GRASPGEN

### Paso 1 — Capturar imagen

```python
# desde ROS topic
import rospy
from sensor_msgs.msg import Image as RosImage
from cv_bridge import CvBridge
import cv2

bridge = CvBridge()

def get_camera_frame(topic="/camera/rgb/image_raw"):
    msg = rospy.wait_for_message(topic, RosImage)
    cv_img = bridge.imgmsg_to_cv2(msg, "bgr8")
    _, buf = cv2.imencode(".png", cv_img)
    return buf.tobytes()

# o desde archivo directo
def get_camera_frame_file(path):
    with open(path, "rb") as f:
        return f.read()
```

### Paso 2 — Llamar a SAM3

```python
import io
import requests
from PIL import Image

SAM3_URL = "http://sam3:5000/segment/mask"
SCORE_THRESHOLD = 0.5

def get_mask(image_bytes: bytes, object_text: str):
    response = requests.post(
        SAM3_URL,
        files={"image": ("image.png", image_bytes, "image/png")},
        data={"text": object_text},
        timeout=30,
    )
    response.raise_for_status()

    score = float(response.headers.get("X-Score", 0))
    if score < SCORE_THRESHOLD:
        raise ValueError(f"Score bajo ({score:.2f}) para '{object_text}'")

    mask = Image.open(io.BytesIO(response.content))
    return mask, score
```

---
```

Si GRASPGEN ya corre, conectar SAM3 a su red:

```bash
# ver red de graspgen
docker inspect graspgen --format '{{json .NetworkSettings.Networks}}'

# unir sam3 a esa red
docker network connect <nombre-red> sam3
```

---

## Test rápido desde este docker de GRASPGEN

```bash
curl -s -X POST http://sam3:5000/segment/mask \
  -F "image=@imagen_mesa.png" \
  -F "text=red toy" \
  -o mask.png \
  -w "HTTP %{http_code} | Score: %header{x-score}\n"
```

---

## Checklist de integración

- [ ] SAM3 Docker corriendo en `http://sam3:5000`
- [ ] Ambos contenedores en la misma red Docker
- [ ] `get_camera_frame()` conectado a la cámara real
- [ ] Manejo de error si objeto no está en escena
