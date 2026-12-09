import cv2
import numpy as np


def detect_sparse_edges(img, model_path="model.yml.gz", mag_threshold=0.1):
    """
    Seção 3 do artigo: extrai o mapa esparso de bordas com magnitude e orientação.
    Retorna:
        edge_magnitude: matriz 2D (float32) com a força m_p de cada pixel de borda (> mag_threshold).
        orimap: matriz 2D (float32) com o ângulo tangente theta_p (em radianos) de cada borda.
    """
    # O OpenCV carrega imagens em BGR, mas a floresta estruturada espera RGB normalizado em [0.0, 1.0].
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Carrega o modelo pré-treinado de Structured Edge Detection (Dollár & Zitnick).
    edge_detector = cv2.ximgproc.createStructuredEdgeDetection(model_path)

    # Prediz o mapa denso de probabilidade de bordas para cada pixel da imagem.
    edges = edge_detector.detectEdges(rgb_img)

    # Calcula o mapa de orientações locais (theta_p) a partir da resposta das bordas.
    orimap = edge_detector.computeOrientation(edges)

    # Supressão Não-Máxima (NMS) ortogonal à borda: afina cristas largas para linhas de 1 pixel.
    edges = edge_detector.edgesNms(edges, orimap)

    # Zera bordas muito fracas (m_p <= 0.1) para reduzir ruído e acelerar o agrupamento seguinte.
    edge_magnitude = np.where(edges > mag_threshold, edges, 0.0).astype(np.float32)

    return edge_magnitude, orimap