import os
import cv2
import numpy as np
from box_scoring import find_boundary_groups, propagate_boundary_affinities, score_box
from proposal_search import generate_sliding_windows


def render_edge_map(edge_magnitude):
    inv_edges = ((1.0 - edge_magnitude) * 255).astype(np.uint8)
    return cv2.cvtColor(inv_edges, cv2.COLOR_GRAY2BGR)


def render_group_map(group_map, num_groups):
    rng = np.random.default_rng(42)
    palette = rng.integers(30, 230, size=(num_groups + 1, 3), dtype=np.uint8)
    palette[0] = [255, 255, 255]
    return palette[group_map]


def render_sliding_windows(img, sw_boxes, max_boxes=55, seed=42):
    sw_vis = img.copy()
    boxes = sorted(sw_boxes)
    if not boxes:
        return sw_vis

    rng = np.random.default_rng(seed)
    areas = np.array([(r1 - r0) * (c1 - c0) for r0, c0, r1, c1 in boxes], dtype=np.float64)
    scale_edges = np.quantile(areas, [0.0, 0.25, 0.5, 0.75, 1.0])

    sampled = []
    per_bin = max(1, max_boxes // 4)
    for i in range(4):
        if i < 3:
            idx = np.where((areas >= scale_edges[i]) & (areas < scale_edges[i + 1]))[0]
        else:
            idx = np.where((areas >= scale_edges[i]) & (areas <= scale_edges[i + 1]))[0]
        if len(idx) == 0:
            continue
        ars = np.array([(boxes[j][3] - boxes[j][1]) / max(1.0, float(boxes[j][2] - boxes[j][0])) for j in idx])
        order = idx[np.argsort(ars)]
        k = min(per_bin, len(order))
        strata = np.array_split(order, k)
        for group in strata:
            chosen = int(rng.choice(group))
            sampled.append(boxes[chosen])

    sampled = list(dict.fromkeys(sampled))
    sampled.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

    for r0, c0, r1, c1 in sampled:
        cv2.rectangle(sw_vis, (c0, r0), (c1, r1), (210, 90, 20), 1)

    return sw_vis


def render_proposals(img, final_boxes):
    step3_vis = img.copy()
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
    height, width = group_map.shape
    r0, c0, r1, c1 = sample_box

    b_groups = find_boundary_groups(sample_box, row_L, row_K, col_L, col_K)
    vis_aff = propagate_boundary_affinities(b_groups, adj)
    sample_score = score_box(
        sample_box, row_L, row_K, col_L, col_K, adj, int_group_mag, int_edge_mag, rep_r, rep_c, group_mag
    )

    sample_vis = np.full((height, width, 3), 255, dtype=np.uint8)
    sample_vis[group_map > 0] = [210, 210, 210]
    sub_map = group_map[r0 : r1 + 1, c0 : c1 + 1]
    for gid in np.unique(sub_map):
        if gid == 0:
            continue
        w_val = 1.0 - vis_aff.get(int(gid), 0.0)
        color = [0, int(190 * w_val), int(220 * (1.0 - w_val))]
        sample_vis[r0 : r1 + 1, c0 : c1 + 1][sub_map == gid] = color
    cv2.rectangle(sample_vis, (c0, r0), (c1, r1), (220, 60, 20), 2)

    return sample_vis, sample_score


def save_and_show_grid(output_dir, img, edge_vis, group_vis, step3_vis, sample_vis, sample_score, sw_vis=None):
    height, width = img.shape[:2]
    if sw_vis is None:
        sw_boxes = generate_sliding_windows(height, width)
        sw_vis = render_sliding_windows(img, sw_boxes)

    export_panels = [img, edge_vis, group_vis, sw_vis, sample_vis, step3_vis]
    filenames = [
        "01_original.png",
        "02_step1_edges.png",
        "03_step2_groups.png",
        "04_step3_sliding_windows.png",
        f"05_sample_box_{sample_score:.3f}.png",
        "06_step4_proposals.png",
    ]
    for fname, panel in zip(filenames, export_panels):
        cv2.imwrite(os.path.join(output_dir, fname), panel)

    scale = min(1500 / (width * 3), 850 / (height * 2), 1.0)
    raw_panels = [img, edge_vis, group_vis, sw_vis, sample_vis, step3_vis]
    titles = [
        "original",
        "step 1",
        "step 2",
        "step 3",
        "sample box",
        "step 4",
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

    cv2.imshow("", combined_vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()