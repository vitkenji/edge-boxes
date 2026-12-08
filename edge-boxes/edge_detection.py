import cv2
import numpy as np


def detect_sparse_edges(img, model_path="model.yml.gz", mag_threshold=0.1):
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    edge_detector = cv2.ximgproc.createStructuredEdgeDetection(model_path)
    edges = edge_detector.detectEdges(rgb_img)
    orimap = edge_detector.computeOrientation(edges)
    edges = edge_detector.edgesNms(edges, orimap)
    edge_magnitude = np.where(edges > mag_threshold, edges, 0.0).astype(np.float32)
    return edge_magnitude, orimap