
# ============================================================
# UIII - ACT 9
# PROCESAMIENTO DE IMAGENES CON OPENCV Y PYTHON
# Nombre: Valeria Yaretzi Lopez Martinez
# Matricula: 1341
# Numero de lista: 36
# ============================================================

import cv2
import numpy as np
from pathlib import Path

# ============================================================
# 1. CONFIGURACION DE CARPETAS
# ============================================================

CARPETA_BASE = Path(__file__).parent

CARPETA_ORIGINALES = CARPETA_BASE / "imagenes-originales-1341"
CARPETA_RESULTADOS = CARPETA_BASE / "resultados-img-1341"

CARPETA_RESULTADOS.mkdir(exist_ok=True)

RUTA_ORIGINAL = CARPETA_ORIGINALES / "madonna.webp"
RUTA_SECUNDARIA = CARPETA_ORIGINALES / "madonna-secundaria.webp"

# ============================================================
# 2. CARGAR IMAGENES
# ============================================================

imagen_original = cv2.imread(str(RUTA_ORIGINAL))
imagen_secundaria = cv2.imread(str(RUTA_SECUNDARIA))

if imagen_original is None:
    raise FileNotFoundError(
        f"No se encontro la imagen principal: {RUTA_ORIGINAL}"
    )

if imagen_secundaria is None:
    raise FileNotFoundError(
        f"No se encontro la imagen secundaria: {RUTA_SECUNDARIA}"
    )

# Ajustar la imagen secundaria al mismo tamaño
alto, ancho = imagen_original.shape[:2]

imagen_secundaria = cv2.resize(
    imagen_secundaria,
    (ancho, alto)
)

# ============================================================
# 3. FUNCION PARA GUARDAR Y MOSTRAR IMAGENES
# ============================================================

def guardar_mostrar(nombre, imagen):

    ruta = CARPETA_RESULTADOS / nombre

    # Guardar imagen con su tamaño original
    cv2.imwrite(str(ruta), imagen)

    # Obtener dimensiones
    alto, ancho = imagen.shape[:2]

    # Reducir solamente para mostrar en pantalla
    escala = min(800 / ancho, 600 / alto, 1)

    nuevo_ancho = max(1, int(ancho * escala))
    nuevo_alto = max(1, int(alto * escala))

    imagen_mostrar = cv2.resize(
        imagen,
        (nuevo_ancho, nuevo_alto),
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow(nombre, imagen_mostrar)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ============================================================
# 4. IMAGEN ORIGINAL Y SECUNDARIA
# ============================================================

print("Iniciando procesamiento de imagenes...")

guardar_mostrar("00-imagen-original.jpg", imagen_original)

guardar_mostrar("01-imagen-secundaria.jpg", imagen_secundaria)

# ============================================================
# 5. TRASLACION
# ============================================================

matriz_traslacion = np.float32([
    [1, 0, 100],
    [0, 1, 50]
])

imagen_trasladada = cv2.warpAffine(
    imagen_original,
    matriz_traslacion,
    (ancho, alto)
)

guardar_mostrar("02-traslacion.jpg", imagen_trasladada)

# ============================================================
# 6. ROTACIONES
# ============================================================

centro = (ancho // 2, alto // 2)

for angulo in [30, 45, 75]:

    matriz_rotacion = cv2.getRotationMatrix2D(
        centro,
        angulo,
        1.0
    )

    imagen_rotada = cv2.warpAffine(
        imagen_original,
        matriz_rotacion,
        (ancho, alto)
    )

    guardar_mostrar(
        f"03-rotacion-{angulo}.jpg",
        imagen_rotada
    )

# ============================================================
# 7. REFLEJO HORIZONTAL
# ============================================================

imagen_reflejo_horizontal = cv2.flip(
    imagen_original,
    1
)

guardar_mostrar(
    "04-reflejo-horizontal.jpg",
    imagen_reflejo_horizontal
)

# ============================================================
# 8. REFLEJO VERTICAL
# ============================================================

imagen_reflejo_vertical = cv2.flip(
    imagen_original,
    0
)

guardar_mostrar(
    "05-reflejo-vertical.jpg",
    imagen_reflejo_vertical
)

# ============================================================
# 9. DEFORMACION HORIZONTAL
# ============================================================

matriz_horizontal = np.float32([
    [1, 0.3, 0],
    [0, 1, 0]
])

imagen_horizontal = cv2.warpAffine(
    imagen_original,
    matriz_horizontal,
    (ancho, alto)
)

guardar_mostrar(
    "06-deformacion-horizontal.jpg",
    imagen_horizontal
)

# ============================================================
# 10. DEFORMACION VERTICAL
# ============================================================

matriz_vertical = np.float32([
    [1, 0, 0],
    [0.3, 1, 0]
])

imagen_vertical = cv2.warpAffine(
    imagen_original,
    matriz_vertical,
    (ancho, alto)
)

guardar_mostrar(
    "07-deformacion-vertical.jpg",
    imagen_vertical
)

# ============================================================
# 11. ZOOM DE ACERCAMIENTO
# ============================================================

imagen_zoom = cv2.resize(
    imagen_original,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_CUBIC
)

alto_zoom, ancho_zoom = imagen_zoom.shape[:2]

inicio_x = (ancho_zoom - ancho) // 2
inicio_y = (alto_zoom - alto) // 2

imagen_zoom = imagen_zoom[
    inicio_y:inicio_y + alto,
    inicio_x:inicio_x + ancho
]

guardar_mostrar(
    "08-zoom-acercamiento.jpg",
    imagen_zoom
)

# ============================================================
# 12. ZOOM DE ALEJAMIENTO
# ============================================================

imagen_reducida = cv2.resize(
    imagen_original,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA
)

imagen_zoom_alejamiento = np.zeros_like(imagen_original)

alto_reducido, ancho_reducido = imagen_reducida.shape[:2]

inicio_x = (ancho - ancho_reducido) // 2
inicio_y = (alto - alto_reducido) // 2

imagen_zoom_alejamiento[
    inicio_y:inicio_y + alto_reducido,
    inicio_x:inicio_x + ancho_reducido
] = imagen_reducida

guardar_mostrar(
    "09-zoom-alejamiento.jpg",
    imagen_zoom_alejamiento
)

# ============================================================
# 13. SUMA DE IMAGENES
# ============================================================

imagen_suma = cv2.add(
    imagen_original,
    imagen_secundaria
)

guardar_mostrar(
    "10-suma.jpg",
    imagen_suma
)

# ============================================================
# 14. RESTA DE IMAGENES
# ============================================================

imagen_resta = cv2.subtract(
    imagen_original,
    imagen_secundaria
)

guardar_mostrar(
    "11-resta.jpg",
    imagen_resta
)

# ============================================================
# 15. MULTIPLICACION DE IMAGENES
# ============================================================

imagen_multiplicacion = cv2.multiply(
    imagen_original,
    imagen_secundaria,
    scale=1 / 255
)

guardar_mostrar(
    "12-multiplicacion.jpg",
    imagen_multiplicacion
)

# ============================================================
# 16. DIVISION DE IMAGENES
# ============================================================

imagen_secundaria_segura = np.where(
    imagen_secundaria == 0,
    1,
    imagen_secundaria
).astype(np.uint8)

imagen_division = cv2.divide(
    imagen_original,
    imagen_secundaria_segura,
    scale=255
)

guardar_mostrar(
    "13-division.jpg",
    imagen_division
)

# ============================================================
# 17. MASCARA CIRCULAR
# ============================================================

mascara = np.zeros(
    (alto, ancho),
    dtype=np.uint8
)

cv2.circle(
    mascara,
    (ancho // 2, alto // 2),
    min(ancho, alto) // 3,
    255,
    -1
)

imagen_mascara = cv2.bitwise_and(
    imagen_original,
    imagen_original,
    mask=mascara
)

guardar_mostrar(
    "14-mascara-circular.jpg",
    imagen_mascara
)

# ============================================================
# 18. FUSION DE IMAGENES
# ============================================================

imagen_fusion = cv2.addWeighted(
    imagen_original,
    0.5,
    imagen_secundaria,
    0.5,
    0
)

guardar_mostrar(
    "15-fusion.jpg",
    imagen_fusion
)

# ============================================================
# 19. FINALIZAR
# ============================================================

print("----------------------------------")
print("PROCESAMIENTO TERMINADO")
print("Todos los resultados estan en:")
print(CARPETA_RESULTADOS)
print("Valeria Yaretzi Lopez Martinez")
print("Matricula: 1341")
print("Numero de lista: 36")
print("----------------------------------")
