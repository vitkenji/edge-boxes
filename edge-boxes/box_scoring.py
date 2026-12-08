import heapq
import cv2
import numpy as np


def build_boundary_lookup(group_map):
    height, width = group_map.shape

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

    return row_L, row_K, col_L, col_K


def build_integral_maps(edge_magnitude, num_groups, rep_r, rep_c, group_mag):
    height, width = edge_magnitude.shape
    group_mag_map = np.zeros((height, width), dtype=np.float32)
    for gid in range(1, num_groups + 1):
        group_mag_map[rep_r[gid], rep_c[gid]] += group_mag[gid]

    int_group_mag = cv2.integral(group_mag_map)
    int_edge_mag = cv2.integral(edge_magnitude)
    return int_group_mag, int_edge_mag


def find_boundary_groups(box, row_L, row_K, col_L, col_K):
    r0, c0, r1, c1 = box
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
    return boundary_groups


def propagate_boundary_affinities(boundary_groups, adj):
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

    return max_aff


def score_box(
    box, row_L, row_K, col_L, col_K, adj, int_group_mag, int_edge_mag, rep_r, rep_c, group_mag
):
    r0, c0, r1, c1 = box
    bw = c1 - c0
    bh = r1 - r0

    boundary_groups = find_boundary_groups(box, row_L, row_K, col_L, col_K)
    max_aff = propagate_boundary_affinities(boundary_groups, adj)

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
    return max(0.0, (box_mag_sum - in_mag_sum) / denom)