import os
import cv2
from box_scoring import build_boundary_lookup, build_integral_maps, score_box
from edge_detection import detect_sparse_edges
from edge_grouping import build_edge_groups, compute_group_affinities, compute_group_properties
from proposal_search import generate_sliding_windows, non_maximal_suppression, refine_proposals
from visualization import (
    render_edge_map,
    render_group_map,
    render_proposals,
    render_sample_box,
    save_and_show_grid,
)


def main():
    """Orquestra todas as etapas do algoritmo Edge Boxes e exibe o grid de resultados."""
    # Número máximo de propostas finais retornadas após o NMS.
    N_boxes = 23

    # Diretório onde os painéis individuais em PNG serão gravados.
    output_dir = "edge_boxes_output"
    os.makedirs(output_dir, exist_ok=True)

    img = cv2.imread("../images/blackdog.jpg")

    # Etapa 1 (Seção 3): detecção de bordas esparsas e mapa de orientações.
    edge_magnitude, orimap = detect_sparse_edges(img, model_path="model.yml.gz", mag_threshold=0.1)
    height, width = edge_magnitude.shape
    print(f"height:{height}")
    print(f"width:{width}")

    # Etapa 2 (Seção 3.1): agrupamento guloso de pixels e construção do grafo de afinidades.
    group_map, clean_groups, edge_rows, edge_cols = build_edge_groups(
        edge_magnitude, orimap, mag_threshold=0.1, min_group_size=3
    )
    print(f"edge rows:{edge_rows}")
    print(f"edge cols:{edge_cols}")

    num_groups, mean_x, mean_y, mean_theta, group_mag, rep_r, rep_c = compute_group_properties(
        clean_groups, edge_magnitude, orimap
    )
    adj = compute_group_affinities(
        group_map, edge_rows, edge_cols, num_groups, mean_x, mean_y, mean_theta, aff_threshold=0.05
    )

    # Etapa 3 (Seções 3.2 e 3.3): estruturas auxiliares para consulta rápida de bordas e somas.
    row_L, row_K, col_L, col_K = build_boundary_lookup(group_map)
    int_group_mag, int_edge_mag = build_integral_maps(
        edge_magnitude, num_groups, rep_r, rep_c, group_mag
    )

    # Hiperparâmetros da busca (Seção 3.4):
    # alpha: IoU alvo entre janelas vizinhas na varredura inicial (0.65 é o padrão do artigo).
    # beta: limiar máximo de IoU permitido no NMS final.
    # min_area: área mínima (em pixels) das janelas candidatas.
    # max_ar: razão de aspecto máxima (tau = 3.0 -> varia de 1/3 até 3).
    alpha = 0.65
    beta = 0.6
    min_area = 2000.0
    max_ar = 3.0

    # Etapa 4 (Seção 3.4): geração de janelas, refinamento coarse-to-fine e NMS.
    sw_boxes = generate_sliding_windows(
        height, width, alpha=alpha, min_area=min_area, max_ar=max_ar
    )
    score_fn = lambda box: score_box(
        box, row_L, row_K, col_L, col_K, adj, int_group_mag, int_edge_mag, rep_r, rep_c, group_mag
    )
    refined_boxes, _ = refine_proposals(sw_boxes, height, width, alpha=alpha, score_fn=score_fn)
    final_boxes = non_maximal_suppression(refined_boxes, beta=beta, max_boxes=N_boxes)

    # Etapa 5: renderização dos painéis, demonstração da caixa de exemplo e exibição do grid.
    edge_vis = render_edge_map(edge_magnitude)
    group_vis = render_group_map(group_map, num_groups)
    step3_vis = render_proposals(img, final_boxes)

    # Caixa central de demonstração (28% a 72% das dimensões) para visualizar contornos internos vs. cruzados.
    sample_box = (
        int(round(height * 0.28)),
        int(round(width * 0.28)),
        int(round(height * 0.72)),
        int(round(width * 0.72)),
    )
    sample_vis, sample_score = render_sample_box(
        sample_box,
        group_map,
        row_L,
        row_K,
        col_L,
        col_K,
        adj,
        int_group_mag,
        int_edge_mag,
        rep_r,
        rep_c,
        group_mag,
    )

    save_and_show_grid(output_dir, img, edge_vis, group_vis, step3_vis, sample_vis, sample_score)


if __name__ == "__main__":
    main()