import numpy as np


def build_edge_groups(edge_magnitude, orimap, mag_threshold=0.1, min_group_size=3):
    """
    Seção 3.1 do artigo: agrupa pixels de borda 8-conectados em segmentos quase retos (edge groups s_i),
    interrompendo o crescimento quando a soma acumulada das diferenças de ângulo ultrapassa pi/2 (90°).
    """
    height, width = edge_magnitude.shape

    # Mapa 2D onde cada pixel recebe o ID do seu grupo (1..N) ou 0 se não for borda.
    group_map = np.zeros((height, width), dtype=np.int32)

    # Dicionário {group_id: [(r0, c0), (r1, c1), ...]} armazenando os pixels de cada grupo.
    group_pixels = {}

    # Contador sequencial para atribuir identificadores únicos aos grupos criados.
    group_id = 0

    # Deslocamentos relativos dos 8 vizinhos ao redor de um pixel (vizinhança-8).
    neighbor_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    # Coordenadas (linha, coluna) de todos os pixels válidos acima do limiar de magnitude.
    edge_rows, edge_cols = np.where(edge_magnitude > mag_threshold)

    for start_r, start_c in zip(edge_rows, edge_cols):
        # Ignora pixels que já foram incorporados a algum grupo anterior.
        if group_map[start_r, start_c] != 0:
            continue

        group_id += 1
        group_map[start_r, start_c] = group_id
        pixels = [(start_r, start_c)]

        # Acumulador da variação angular total percorrida dentro deste grupo.
        angle_sum = 0.0
        curr_r, curr_c = start_r, start_c

        # Caminhada gulosa: estende o contorno escolhendo o vizinho com orientação mais próxima.
        while True:
            best_diff = np.pi
            best_r, best_c = -1, -1

            # Normaliza o ângulo atual para [0, pi), pois bordas não têm sentido (0° == 180°).
            curr_theta = orimap[curr_r, curr_c] % np.pi

            for dr, dc in neighbor_offsets:
                nr, nc = curr_r + dr, curr_c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    if edge_magnitude[nr, nc] > mag_threshold and group_map[nr, nc] == 0:
                        # Diferença angular mínima considerando a simetria de 180° (pi radianos).
                        diff = abs(curr_theta - (orimap[nr, nc] % np.pi))
                        if diff > np.pi / 2:
                            diff = np.pi - diff
                        if diff < best_diff:
                            best_diff = diff
                            best_r, best_c = nr, nc

            # Encerra o grupo se não houver vizinhos livres ou se a curvatura acumulada passar de 90°.
            if best_r == -1 or angle_sum + best_diff > np.pi / 2:
                break

            angle_sum += best_diff
            group_map[best_r, best_c] = group_id
            pixels.append((best_r, best_c))
            curr_r, curr_c = best_r, best_c

        group_pixels[group_id] = pixels

    # Pós-processamento da Seção 3.1: funde grupos muito pequenos (< 3 pixels) a grupos vizinhos.
    for gid in list(group_pixels.keys()):
        if len(group_pixels[gid]) < min_group_size:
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

    # Reindexa os grupos restantes de 1 até num_groups sem lacunas nos IDs.
    clean_groups = {}
    group_map.fill(0)
    for new_id, (_, pixels) in enumerate(group_pixels.items(), start=1):
        clean_groups[new_id] = pixels
        for r, c in pixels:
            group_map[r, c] = new_id

    return group_map, clean_groups, edge_rows, edge_cols


def compute_group_properties(clean_groups, edge_magnitude, orimap):
    """
    Calcula as propriedades geométricas e de intensidade de cada grupo s_i:
    centróide (mean_x, mean_y), orientação média (mean_theta), soma de magnitudes (group_mag)
    e um pixel representativo arbitrário (rep_r, rep_c) usado na imagem integral (Seção 3.2).
    """
    num_groups = len(clean_groups)

    # Vetores indexados pelo ID do grupo (índice 0 fica reservado para pixels sem borda).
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

        # Posição média (x_i) do grupo usada para calcular o ângulo theta_ij entre pares de grupos.
        mean_y[gid] = np.mean(rs)
        mean_x[gid] = np.mean(cs)

        # Pixel representativo x_barra_i (o artigo mostra que qualquer pixel do grupo serve).
        rep_r[gid] = int(rs[0])
        rep_c[gid] = int(cs[0])

        # Soma m_i das magnitudes de todos os pixels pertencentes ao grupo s_i.
        group_mag[gid] = np.sum(edge_magnitude[rs, cs])

        # Média circular dobrando os ângulos (2 * theta) para evitar cancelamento entre 0° e 180°.
        angles = orimap[rs, cs]
        mean_theta[gid] = (
            0.5 * np.arctan2(np.sum(np.sin(2.0 * angles)), np.sum(np.cos(2.0 * angles)))
        ) % np.pi

    return num_groups, mean_x, mean_y, mean_theta, group_mag, rep_r, rep_c


def compute_group_affinities(
    group_map, edge_rows, edge_cols, num_groups, mean_x, mean_y, mean_theta, aff_threshold=0.05
):
    """
    Seção 3.1 (Equação 1): calcula a afinidade a(s_i, s_j) entre pares de grupos separados por
    no máximo 2 pixels, montando um grafo esparso (lista de adjacência) para propagação rápida.
    """
    height, width = group_map.shape

    # Conjunto de pares únicos (g1, g2) com g1 < g2 que possuem pixels a até 2 pixels de distância.
    neighbor_pairs = set()
    for r, c in zip(edge_rows, edge_cols):
        g1 = int(group_map[r, c])
        if g1 == 0:
            continue
        # Janela 5x5 (-2..+2) garante distância máxima de 2 pixels conforme especificado no artigo.
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    g2 = int(group_map[nr, nc])
                    if g2 > g1:
                        neighbor_pairs.add((g1, g2))

    # Lista de adjacência onde adj[u] guarda tuplas (v, afinidade) com afinidade > 0.05.
    adj = [[] for _ in range(num_groups + 1)]
    for g1, g2 in neighbor_pairs:
        # Ângulo da reta que liga os centróides dos dois grupos.
        theta_ij = np.arctan2(mean_y[g2] - mean_y[g1], mean_x[g2] - mean_x[g1]) % np.pi

        # Equação 1 com gamma = 2: alta afinidade se ambos os grupos estiverem alinhados a theta_ij.
        aff = float((abs(np.cos(mean_theta[g1] - theta_ij) * np.cos(mean_theta[g2] - theta_ij))) ** 2)

        # Descarta afinidades menores que 0.05 para manter o grafo esparso e rápido.
        if aff > aff_threshold:
            adj[g1].append((g2, aff))
            adj[g2].append((g1, aff))

    return adj