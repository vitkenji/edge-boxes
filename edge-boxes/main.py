import heapq
import os
import cv2
import numpy as np

N_boxes = 23
output_dir = "edge_boxes_output"
os.makedirs(output_dir, exist_ok=True)

img = cv2.imread("../images/car.jpg")
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

edge_detector = cv2.ximgproc.createStructuredEdgeDetection("model.yml.gz")
edges = edge_detector.detectEdges(rgb_img)
orimap = edge_detector.computeOrientation(edges)
edges = edge_detector.edgesNms(edges, orimap)

edge_magnitude = np.where(edges > 0.1, edges, 0.0).astype(np.float32)

height, width = edge_magnitude.shape
group_map = np.zeros((height, width), dtype=np.int32)
group_pixels = {}
group_id = 0
neighbor_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

edge_rows, edge_cols = np.where(edge_magnitude > 0.1)
for start_r, start_c in zip(edge_rows, edge_cols):
    if group_map[start_r, start_c] != 0:
        continue
    group_id += 1
    group_map[start_r, start_c] = group_id
    pixels = [(start_r, start_c)]
    angle_sum = 0.0
    curr_r, curr_c = start_r, start_c
    while True:
        best_diff = np.pi
        best_r, best_c = -1, -1
        curr_theta = orimap[curr_r, curr_c] % np.pi
        for dr, dc in neighbor_offsets:
            nr, nc = curr_r + dr, curr_c + dc
            if 0 <= nr < height and 0 <= nc < width:
                if edge_magnitude[nr, nc] > 0.1 and group_map[nr, nc] == 0:
                    diff = abs(curr_theta - (orimap[nr, nc] % np.pi))
                    if diff > np.pi / 2:
                        diff = np.pi - diff
                    if diff < best_diff:
                        best_diff = diff
                        best_r, best_c = nr, nc
        if best_r == -1 or angle_sum + best_diff > np.pi / 2:
            break
        angle_sum += best_diff
        group_map[best_r, best_c] = group_id
        pixels.append((best_r, best_c))
        curr_r, curr_c = best_r, best_c
    group_pixels[group_id] = pixels

for gid in list(group_pixels.keys()):
    if len(group_pixels[gid]) < 3:
        target_id = 0
        for r, c in group_pixels[gid]:
            for dr, dc in neighbor_offsets:
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    other_id = group_map[nr, nc]
                    if other_id > 0 and other_id != gid:
                        target_id = other_id
                        break
            if target_id != 0:
                break
        if target_id != 0:
            for r, c in group_pixels[gid]:
                group_map[r, c] = target_id
            group_pixels[target_id].extend(group_pixels[gid])
            del group_pixels[gid]

clean_groups = {}
group_map.fill(0)
for new_id, (_, pixels) in enumerate(group_pixels.items(), start=1):
    clean_groups[new_id] = pixels
    for r, c in pixels:
        group_map[r, c] = new_id
num_groups = len(clean_groups)

mean_x = np.zeros(num_groups + 1, dtype=np.float32)
mean_y = np.zeros(num_groups + 1, dtype=np.float32)
mean_theta = np.zeros(num_groups + 1, dtype=np.float32)
group_mag = np.zeros(num_groups + 1, dtype=np.float32)
rep_r = np.zeros(num_groups + 1, dtype=np.int32)
rep_c = np.zeros(num_groups + 1, dtype=np.int32)

for gid, pixels in clean_groups.items():
    coords = np.array(pixels)
    rs = coords[:, 0]
    cs = coords[:, 1]
    mean_y[gid] = np.mean(rs)
    mean_x[gid] = np.mean(cs)
    rep_r[gid] = int(rs[0])
    rep_c[gid] = int(cs[0])
    group_mag[gid] = np.sum(edge_magnitude[rs, cs])
    angles = orimap[rs, cs]
    mean_theta[gid] = (0.5 * np.arctan2(np.sum(np.sin(2.0 * angles)), np.sum(np.cos(2.0 * angles)))) % np.pi

neighbor_pairs = set()
for r, c in zip(edge_rows, edge_cols):
    g1 = int(group_map[r, c])
    if g1 == 0:
        continue
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width:
                g2 = int(group_map[nr, nc])
                if g2 > g1:
                    neighbor_pairs.add((g1, g2))

adj = [[] for _ in range(num_groups + 1)]
for g1, g2 in neighbor_pairs:
    theta_ij = np.arctan2(mean_y[g2] - mean_y[g1], mean_x[g2] - mean_x[g1]) % np.pi
    aff = float((abs(np.cos(mean_theta[g1] - theta_ij) * np.cos(mean_theta[g2] - theta_ij))) ** 2)
    if aff > 0.05:
        adj[g1].append((g2, aff))
        adj[g2].append((g1, aff))

row_L = []
row_K = np.zeros((height, width), dtype=np.int32)
for r in range(height):
    curr_L = []
    prev_g = -1
    for c in range(width):
        g = int(group_map[r, c])
        if g != prev_g:
            curr_L.append(g)
            prev_g = g
        row_K[r, c] = len(curr_L) - 1
    row_L.append(curr_L)

col_L = []
col_K = np.zeros((width, height), dtype=np.int32)
for c in range(width):
    curr_L = []
    prev_g = -1
    for r in range(height):
        g = int(group_map[r, c])
        if g != prev_g:
            curr_L.append(g)
            prev_g = g
        col_K[c, r] = len(curr_L) - 1
    col_L.append(curr_L)

group_mag_map = np.zeros((height, width), dtype=np.float32)
for gid in range(1, num_groups + 1):
    group_mag_map[rep_r[gid], rep_c[gid]] += group_mag[gid]

int_group_mag = cv2.integral(group_mag_map)
int_edge_mag = cv2.integral(edge_magnitude)

alpha = 0.65
beta = 0.6
min_area = 2000.0
max_ar = 3.0
scale_step = 1.0 / alpha
ar_step = ((1.0 + alpha) / (2.0 * alpha)) ** 2
trans_factor = (1.0 - alpha) / (1.0 + alpha)

sw_boxes = set()
curr_area = min_area
max_area = float(height * width)
while curr_area <= max_area:
    curr_ar = 1.0 / max_ar
    while curr_ar <= max_ar + 1e-6:
        bw = int(round(np.sqrt(curr_area * curr_ar)))
        bh = int(round(np.sqrt(curr_area / curr_ar)))
        if 10 <= bw < width and 10 <= bh < height:
            step_c = max(1, int(round(bw * trans_factor)))
            step_r = max(1, int(round(bh * trans_factor)))
            for r0 in range(0, height - bh, step_r):
                r1 = r0 + bh
                for c0 in range(0, width - bw, step_c):
                    c1 = c0 + bw
                    sw_boxes.add((r0, c0, r1, c1))
        curr_ar *= ar_step
    curr_area *= scale_step

score_cache = {}
to_eval = list(sw_boxes)
refining = False
active_boxes = []
refined_boxes = []

while True:
    for box in to_eval:
        if box in score_cache:
            continue
        r0, c0, r1, c1 = box
        bw = c1 - c0
        bh = r1 - r0
        boundary_groups = set()
        for g in row_L[r0][row_K[r0, c0] : row_K[r0, c1] + 1]:
            if g > 0:
                boundary_groups.add(g)
        for g in row_L[r1][row_K[r1, c0] : row_K[r1, c1] + 1]:
            if g > 0:
                boundary_groups.add(g)
        for g in col_L[c0][col_K[c0, r0] : col_K[c0, r1] + 1]:
            if g > 0:
                boundary_groups.add(g)
        for g in col_L[c1][col_K[c1, r0] : col_K[c1, r1] + 1]:
            if g > 0:
                boundary_groups.add(g)

        max_aff = {}
        pq = []
        for g in boundary_groups:
            max_aff[g] = 1.0
            heapq.heappush(pq, (-1.0, g))

        while pq:
            neg_a, u = heapq.heappop(pq)
            curr_a = -neg_a
            if curr_a < max_aff.get(u, 0.0):
                continue
            for v, w_uv in adj[u]:
                cand_a = curr_a * w_uv
                if cand_a > max_aff.get(v, 0.0):
                    max_aff[v] = cand_a
                    heapq.heappush(pq, (-cand_a, v))

        box_mag_sum = float(
            int_group_mag[r1 + 1, c1 + 1]
            - int_group_mag[r0, c1 + 1]
            - int_group_mag[r1 + 1, c0]
            + int_group_mag[r0, c0]
        )

        for g, aff_val in max_aff.items():
            if r0 <= rep_r[g] <= r1 and c0 <= rep_c[g] <= c1:
                box_mag_sum -= aff_val * float(group_mag[g])

        center_r = (r0 + r1) / 2.0
        center_c = (c0 + c1) / 2.0
        in_r0 = max(r0, int(round(center_r - bh / 4.0)))
        in_r1 = min(r1, int(round(center_r + bh / 4.0)))
        in_c0 = max(c0, int(round(center_c - bw / 4.0)))
        in_c1 = min(c1, int(round(center_c + bw / 4.0)))

        in_mag_sum = float(
            int_edge_mag[in_r1 + 1, in_c1 + 1]
            - int_edge_mag[in_r0, in_c1 + 1]
            - int_edge_mag[in_r1 + 1, in_c0]
            + int_edge_mag[in_r0, in_c0]
        )

        denom = 2.0 * ((bw + bh) ** 1.5)
        score_cache[box] = max(0.0, (box_mag_sum - in_mag_sum) / denom)

    if not refining:
        seeds = [(sc, bx) for bx, sc in score_cache.items() if sc > 0.01]
        if not seeds:
            seeds = [(sc, bx) for bx, sc in score_cache.items()]
        seeds.sort(reverse=True)
        for sc, bx in seeds:
            r0, c0, r1, c1 = bx
            bh = float(r1 - r0)
            bw = float(c1 - c0)
            active_boxes.append([
                (r0 + r1) / 2.0,
                (c0 + c1) / 2.0,
                bh,
                bw,
                bh * trans_factor,
                bw * trans_factor,
                scale_step - 1.0,
                ar_step - 1.0,
                sc,
                bx,
            ])
        refining = True
    else:
        next_active = []
        for state in active_boxes:
            cr, cc, bh, bw, dr, dc, ds, dar, best_sc, best_bx = state
            s_mult = np.sqrt(1.0 + ds)
            ar_mult = np.sqrt(1.0 + dar)
            candidates = [
                (cr - dr, cc, bh, bw),
                (cr + dr, cc, bh, bw),
                (cr, cc - dc, bh, bw),
                (cr, cc + dc, bh, bw),
                (cr, cc, bh * s_mult, bw * s_mult),
                (cr, cc, bh / s_mult, bw / s_mult),
                (cr, cc, bh / ar_mult, bw * ar_mult),
                (cr, cc, bh * ar_mult, bw / ar_mult),
            ]
            improved = False
            for n_cr, n_cc, n_bh, n_bw in candidates:
                nr0 = max(0, min(height - 3, int(round(n_cr - n_bh / 2.0))))
                nr1 = max(nr0 + 2, min(height - 1, int(round(n_cr + n_bh / 2.0))))
                nc0 = max(0, min(width - 3, int(round(n_cc - n_bw / 2.0))))
                nc1 = max(nc0 + 2, min(width - 1, int(round(n_cc + n_bw / 2.0))))
                nbx = (nr0, nc0, nr1, nc1)
                n_sc = score_cache.get(nbx, -1.0)
                if n_sc > best_sc:
                    best_sc = n_sc
                    best_bx = nbx
                    cr = (nr0 + nr1) / 2.0
                    cc = (nc0 + nc1) / 2.0
                    bh = float(nr1 - nr0)
                    bw = float(nc1 - nc0)
                    improved = True
            if not improved:
                dr *= 0.5
                dc *= 0.5
                ds *= 0.5
                dar *= 0.5
            if max(dr, dc) < 2.0:
                refined_boxes.append((best_sc, best_bx))
            else:
                next_active.append([cr, cc, bh, bw, dr, dc, ds, dar, best_sc, best_bx])
        active_boxes = next_active

    if not active_boxes:
        break

    to_eval = []
    for cr, cc, bh, bw, dr, dc, ds, dar, _, _ in active_boxes:
        s_mult = np.sqrt(1.0 + ds)
        ar_mult = np.sqrt(1.0 + dar)
        for n_cr, n_cc, n_bh, n_bw in [
            (cr - dr, cc, bh, bw),
            (cr + dr, cc, bh, bw),
            (cr, cc - dc, bh, bw),
            (cr, cc + dc, bh, bw),
            (cr, cc, bh * s_mult, bw * s_mult),
            (cr, cc, bh / s_mult, bw / s_mult),
            (cr, cc, bh / ar_mult, bw * ar_mult),
            (cr, cc, bh * ar_mult, bw / ar_mult),
        ]:
            nr0 = max(0, min(height - 3, int(round(n_cr - n_bh / 2.0))))
            nr1 = max(nr0 + 2, min(height - 1, int(round(n_cr + n_bh / 2.0))))
            nc0 = max(0, min(width - 3, int(round(n_cc - n_bw / 2.0))))
            nc1 = max(nc0 + 2, min(width - 1, int(round(n_cc + n_bw / 2.0))))
            nbx = (nr0, nc0, nr1, nc1)
            if nbx not in score_cache:
                to_eval.append(nbx)

refined_boxes.sort(reverse=True)
final_boxes = []
for sc, bx in refined_boxes:
    r0, c0, r1, c1 = bx
    area_a = (r1 - r0) * (c1 - c0)
    keep = True
    for _, k_bx in final_boxes:
        kr0, kc0, kr1, kc1 = k_bx
        inter_r0 = max(r0, kr0)
        inter_c0 = max(c0, kc0)
        inter_r1 = min(r1, kr1)
        inter_c1 = min(c1, kc1)
        if inter_r1 > inter_r0 and inter_c1 > inter_c0:
            inter_area = (inter_r1 - inter_r0) * (inter_c1 - inter_c0)
            area_b = (kr1 - kr0) * (kc1 - kc0)
            iou = inter_area / float(area_a + area_b - inter_area)
            if iou > beta:
                keep = False
                break
    if keep:
        final_boxes.append((sc, bx))
        if len(final_boxes) >= N_boxes:
            break

best_score, best_box = final_boxes[0]

worst_candidates = [
    (sc, bx)
    for bx, sc in score_cache.items()
    if (bx[2] - bx[0]) >= height * 0.25
    and (bx[3] - bx[1]) >= width * 0.25
    and (bx[2] - bx[0]) <= height * 0.8
    and (bx[3] - bx[1]) <= width * 0.8
]
if worst_candidates:
    worst_score, worst_box = min(worst_candidates, key=lambda item: item[0])
else:
    worst_box, worst_score = min(score_cache.items(), key=lambda item: item[1])

inv_edges = ((1.0 - edge_magnitude) * 255).astype(np.uint8)
edge_vis = cv2.cvtColor(inv_edges, cv2.COLOR_GRAY2BGR)

rng = np.random.default_rng(42)
palette = rng.integers(30, 230, size=(num_groups + 1, 3), dtype=np.uint8)
palette[0] = [255, 255, 255]
group_vis = palette[group_map]

step3_vis = img.copy()
for idx in range(len(final_boxes) - 1, -1, -1):
    sc, (r0, c0, r1, c1) = final_boxes[idx]
    cv2.rectangle(step3_vis, (c0, r0), (c1, r1), (255, 140, 0), 2)

box_vis_panels = []
for target_box in [best_box, worst_box]:
    r0, c0, r1, c1 = target_box
    b_groups = set()
    for g in row_L[r0][row_K[r0, c0] : row_K[r0, c1] + 1]:
        if g > 0:
            b_groups.add(g)
    for g in row_L[r1][row_K[r1, c0] : row_K[r1, c1] + 1]:
        if g > 0:
            b_groups.add(g)
    for g in col_L[c0][col_K[c0, r0] : col_K[c0, r1] + 1]:
        if g > 0:
            b_groups.add(g)
    for g in col_L[c1][col_K[c1, r0] : col_K[c1, r1] + 1]:
        if g > 0:
            b_groups.add(g)

    vis_aff = {}
    pq = []
    for g in b_groups:
        vis_aff[g] = 1.0
        heapq.heappush(pq, (-1.0, g))
    while pq:
        neg_a, u = heapq.heappop(pq)
        curr_a = -neg_a
        if curr_a < vis_aff.get(u, 0.0):
            continue
        for v, w_uv in adj[u]:
            cand_a = curr_a * w_uv
            if cand_a > vis_aff.get(v, 0.0):
                vis_aff[v] = cand_a
                heapq.heappush(pq, (-cand_a, v))

    panel_canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    panel_canvas[group_map > 0] = [210, 210, 210]
    sub_map = group_map[r0 : r1 + 1, c0 : c1 + 1]
    for gid in np.unique(sub_map):
        if gid == 0:
            continue
        w_val = 1.0 - vis_aff.get(int(gid), 0.0)
        color = [0, int(190 * w_val), int(220 * (1.0 - w_val))]
        panel_canvas[r0 : r1 + 1, c0 : c1 + 1][sub_map == gid] = color
    cv2.rectangle(panel_canvas, (c0, r0), (c1, r1), (220, 60, 20), 2)
    box_vis_panels.append(panel_canvas)

best_vis, worst_vis = box_vis_panels

raw_panels = [img, edge_vis, group_vis, step3_vis, best_vis, worst_vis]
filenames = [
    "01_original.png",
    "02_step1_edges.png",
    "03_step2_groups.png",
    "04_step3_proposals.png",
    f"05_candidate_box_{best_score:.3f}.png",
    f"06_worst_box_{worst_score:.3f}.png",
]

for fname, panel in zip(filenames, raw_panels):
    cv2.imwrite(os.path.join(output_dir, fname), panel)

scale = min(1500 / (width * 3), 850 / (height * 2), 1.0)
titles = [
    "original",
    "step 1",
    "step 2",
    "step 3",
    f"candidate box ({best_score:.3f})",
    f"worst box ({worst_score:.3f})",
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