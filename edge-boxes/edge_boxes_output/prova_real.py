import cv2
import numpy as np

N_boxes = 10

# 1. Carrega a imagem e converte para RGB normalizado [0, 1] em float32
img = cv2.imread("../images/balloons.jpg")
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

# 2. Seção 3: Extrai o mapa de bordas (Structured Edge), orientações e NMS ortogonal
edge_detector = cv2.ximgproc.createStructuredEdgeDetection("model.yml.gz")
edges = edge_detector.detectEdges(rgb_img)            # Magnitudes m_p
orimap = edge_detector.computeOrientation(edges)      # Orientações theta_p
edges = edge_detector.edgesNms(edges, orimap)         # Afinamento (NMS)

# 3. Seções 3.1 a 3.4: Cria o Edge Boxes (ex: configuração Edge Boxes 70)
edge_boxes = cv2.ximgproc.createEdgeBoxes(
    alpha=0.65,      # Passo da janela deslizante (Seção 3.4)
    beta=0.75,       # Limiar do NMS final (Seção 3.4)
    maxBoxes=100     # Quantidade máxima de propostas retornadas
)

# 4. Executa agrupamento, afinidades, busca e pontuação
boxes, scores = edge_boxes.getBoundingBoxes(edges, orimap)

# 5. Desenha as n melhores caixas (boxes vem no formato [x, y, largura, altura])
for (x, y, w, h), score in zip(boxes[:N_boxes], scores[:N_boxes]):
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

cv2.imshow("Edge Boxes", img)
cv2.waitKey(0)