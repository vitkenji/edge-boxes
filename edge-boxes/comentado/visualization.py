import os
import cv2
import numpy as np
from box_scoring import find_boundary_groups, propagate_boundary_affinities, score_box


def render_edge_map(edge_magnitude):
    """Gera a visualização do Passo 1 (bordas escuras sobre fundo branco)."""
    inv_edges = ((1.0 - edge_magnitude) * 255).astype(np.uint8)
    return cv2.cvtColor(inv_edges, cv2.COLOR_GRAY2BGR)


def render_group_map(group_map, num_groups):
    """Gera a visualização do Passo 2 colorindo cada grupo s_i com uma cor distinta."""
    # Semente fixa (42) garante reprodutibilidade das cores entre execuções.
    rng = np.random.default_rng(42)
    palette = rng.integers(30, 230, size=(num_groups + 1, 3), dtype=np.uint8)
    palette[0] = [255, 255, 255]
    return palette[group_map]


def render_proposals(img, final_boxes):
    """Gera a visualização do Passo 3 desenhando as top N_boxes propostas sobre a imagem."""
    step3_vis = img.copy()
    # Desenha em ordem reversa para que as caixas mais bem pontuadas fiquem por cima.
    for idx in range(len(final_boxes) - 1, -1, -1):
        _, (r0, c0, r1, c1) = final_boxes[idx]
        cv2.rectangle(step3_vis, (c0, r0), (c1, r1), (255, 140, 0), 2)
    return step3_vis


def render_sample_box(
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
):
    """
    Ilustra a Figura 1 (linhas 4-5) para uma caixa de referência: pinta em verde os contornos
    totalmente contidos (w_b = 1) e em vermelho os contornos que cruzam a fronteira (w_b = 0).
    """
    height, width = group_map.shape
    r0, c0, r1, c1 = sample_box

    b_groups = find_boundary_groups(sample_box, row_L, row_K, col_L, col_K)
    vis_aff = propagate_boundary_affinities(b_groups, adj)
    sample_score = score_box(
        sample_box, row_L, row_K, col_L, col_K, adj, int_group_mag, int_edge_mag, rep_r, rep_c, group_mag
    )

    # Fundo branco com bordas externas à caixa em cinza claro.
    sample_vis = np.full((height, width, 3), 255, dtype=np.uint8)
    sample_vis[group_map > 0] = [210, 210, 210]

    # Dentro da caixa, interpola entre vermelho (w_b = 0) e verde (w_b = 1) em BGR.
    sub_map = group_map[r0 : r1 + 1, c0 : c1 + 1]
    for gid in np.unique(sub_map):
        if gid == 0:
            continue
        w_val = 1.0 - vis_aff.get(int(gid), 0.0)
        color = [0, int(190 * w_val), int(220 * (1.0 - w_val))]
        sample_vis[r0 : r1 + 1, c0 : c1 + 1][sub_map == gid] = color

    cv2.rectangle(sample_vis, (c0, r0), (c1, r1), (220, 60, 20), 2)
    return sample_vis, sample_score


def save_and_show_grid(output_dir, img, edge_vis, group_vis, step3_vis, sample_vis, sample_score):
    """Salva os painéis individuais em disco e monta o grid 2x3 para exibição na tela."""
    height, width = img.shape[:2]

    # Painel neutro usado para preencher o 6º espaço do grid 2x3.
    empty_vis = np.full((height, width, 3), 245, dtype=np.uint8)

    export_panels = [img, edge_vis, group_vis, step3_vis, sample_vis]
    filenames = [
        "01_original.png",
        "02_step1_edges.png",
        "03_step2_groups.png",
        "04_step3_proposals.png",
        f"05_sample_box_{sample_score:.3f}.png",
    ]
    for fname, panel in zip(filenames, export_panels):
        cv2.imwrite(os.path.join(output_dir, fname), panel)

    # Escala proporcional para que o grid caiba confortavelmente em uma janela 1500x850.
    scale = min(1500 / (width * 3), 850 / (height * 2), 1.0)
    raw_panels = [img, edge_vis, group_vis, step3_vis, sample_vis, empty_vis]
    titles = [
        "original",
        "step 1",
        "step 2",
        "step 3",
        f"sample box ({sample_score:.3f})",
        "",
    ]

    grid_panels = []
    header_h = 34
    for title, raw in zip(titles, raw_panels):
        resized = cv2.resize(raw, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ph, pw = resized.shape[:2]
        header = np.full((header_h, pw, 3), 235, dtype=np.uint8)
        cv2.putText(header, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
        titled = np.vstack((header, resized))
        bordered = cv2.copyMakeBorder(titled, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(40, 40, 40))
        grid_panels.append(bordered)

    top_row = np.hstack(grid_panels[:3])
    bottom_row = np.hstack(grid_panels[3:])
    combined_vis = np.vstack((top_row, bottom_row))

    cv2.imshow("Edge Boxes", combined_vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()