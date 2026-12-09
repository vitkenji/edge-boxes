import numpy as np


def build_edge_groups(edge_magnitude, orimap, mag_threshold=0.1, min_group_size=3):
    """
    Implementa a primeira parte da Seção 3.1 do artigo Edge Boxes:
    agrupa pixels de borda 8-conectados que possuem orientações semelhantes em segmentos
    quase retos chamados 'edge groups' (s_i).

    Por que agrupar pixels?
    Avaliar a afinidade par-a-par entre dezenas de milhares de pixels individuais seria lento
    demais. Ao condensar linhas contínuas em algumas centenas de grupos, o grafo de afinidades
    fica pequeno e a propagação de contornos na Seção 3.2 roda em milissegundos.
    """
    height, width = edge_magnitude.shape

    # Matriz 2D com as mesmas dimensões da imagem.
    # Valores: 0 = pixel sem borda (fundo); >= 1 = ID do grupo ao qual o pixel pertence.
    group_map = np.zeros((height, width), dtype=np.int32)

    # Dicionário que mapeia {id_do_grupo: [(linha_0, col_0), (linha_1, col_1), ...]}.
    # Guarda a lista ordenada de coordenadas de todos os pixels que formam cada grupo.
    group_pixels = {}

    # Contador sequencial usado para gerar identificadores únicos (1, 2, 3...) para cada novo grupo.
    group_id = 0

    # Os 8 deslocamentos (delta_linha, delta_coluna) ao redor de um pixel central (vizinhança-8).
    # Permite que o traçado do contorno siga linhas horizontais, verticais e diagonais.
    neighbor_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    # Extrai dois vetores 1D com as coordenadas (linha, coluna) de todos os pixels que
    # sobreviveram ao NMS e possuem magnitude maior que mag_threshold (padrão 0.1).
    edge_rows, edge_cols = np.where(edge_magnitude > mag_threshold)

    # Percorre cada pixel de borda válido como um possível ponto de partida de um segmento.
    for start_r, start_c in zip(edge_rows, edge_cols):
        # Se group_map != 0, este pixel já foi absorvido durante o crescimento de um grupo anterior.
        if group_map[start_r, start_c] != 0:
            continue

        # Inicia um novo grupo a partir deste pixel semente.
        group_id += 1
        group_map[start_r, start_c] = group_id
        pixels = [(start_r, start_c)]

        # Soma acumulada das variações de ângulo ao longo do caminho percorrido neste grupo.
        # Quando essa soma ultrapassar pi/2 (90°), o grupo é cortado para separar lados de quinas.
        angle_sum = 0.0

        # Ponteiro da "cabeça" atual da caminhada gulosa.
        curr_r, curr_c = start_r, start_c

        # Laço de crescimento guloso do contorno: avança um pixel por vez na direção mais suave.
        while True:
            best_diff = np.pi
            best_r, best_c = -1, -1

            # Bordas não têm sentido (uma linha a 0° tem a mesma orientação que a 180°).
            # O operador '% np.pi' traz todos os ângulos para o intervalo [0, pi).
            curr_theta = orimap[curr_r, curr_c] % np.pi

            # Examina os 8 vizinhos imediatos do pixel atual em busca da continuação mais alinhada.
            for dr, dc in neighbor_offsets:
                nr, nc = curr_r + dr, curr_c + dc

                # Verifica se o vizinho está dentro dos limites da imagem.
                if 0 <= nr < height and 0 <= nc < width:
                    # O vizinho precisa ser uma borda válida e ainda não pertencer a nenhum grupo.
                    if edge_magnitude[nr, nc] > mag_threshold and group_map[nr, nc] == 0:
                        # Calcula a menor diferença angular entre duas retas não-direcionadas.
                        # Ex: entre 5° e 175°, abs(5 - 175) = 170°, mas a diferença real é 180 - 170 = 10°.
                        diff = abs(curr_theta - (orimap[nr, nc] % np.pi))
                        if diff > np.pi / 2:
                            diff = np.pi - diff

                        # Guarda o vizinho que causa a menor mudança de direção (curva mais suave).
                        if diff < best_diff:
                            best_diff = diff
                            best_r, best_c = nr, nc

            # Condição de parada do grupo (Seção 3.1):
            # 1) best_r == -1: beco sem saída (não há mais vizinhos de borda livres).
            # 2) angle_sum + best_diff > np.pi / 2: o segmento já dobrou mais de 90° no total.
            if best_r == -1 or angle_sum + best_diff > np.pi / 2:
                break

            # Incorpora o melhor vizinho ao grupo atual e atualiza a curvatura acumulada.
            angle_sum += best_diff
            group_map[best_r, best_c] = group_id
            pixels.append((best_r, best_c))
            curr_r, curr_c = best_r, best_c

        group_pixels[group_id] = pixels

    # Pós-processamento da Seção 3.1: elimina fragmentos minúsculos (< 3 pixels) que geram
    # instabilidade no cálculo da orientação média, fundindo-os a um grupo vizinho encostado.
    for gid in list(group_pixels.keys()):
        if len(group_pixels[gid]) < min_group_size:
            target_id = 0

            # Procura qualquer pixel pertencente a outro grupo na vizinhança-8 deste fragmento.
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

            # Se encontrou um grupo vizinho, transfere todos os pixels para ele e apaga o grupo pequeno.
            if target_id != 0:
                for r, c in group_pixels[gid]:
                    group_map[r, c] = target_id
                group_pixels[target_id].extend(group_pixels[gid])
                del group_pixels[gid]

    # Como alguns IDs foram apagados na fusão acima, ficaram buracos na numeração (ex: 1, 2, 5, 8).
    # Este bloco renumera todos os grupos de forma contínua de 1 até num_groups (1, 2, 3, 4...),
    # garantindo indexação direta nos vetores NumPy das próximas funções.
    clean_groups = {}
    group_map.fill(0)
    for new_id, (_, pixels) in enumerate(group_pixels.items(), start=1):
        clean_groups[new_id] = pixels
        for r, c in pixels:
            group_map[r, c] = new_id

    return group_map, clean_groups, edge_rows, edge_cols


def compute_group_properties(clean_groups, edge_magnitude, orimap):
    """
    Extrai os atributos resumidos de cada grupo s_i necessários para as Seções 3.1 e 3.2:
    - mean_x, mean_y: centróide espacial (x_i) do grupo, usado para medir o ângulo entre grupos.
    - mean_theta: orientação média (theta_i) do segmento.
    - group_mag: soma total das magnitudes de borda do grupo (m_i na Equação 3).
    - rep_r, rep_c: coordenadas de um pixel representativo (x_barra_i na Seção 3.2) onde toda
      a magnitude m_i será depositada para consulta rápida via imagem integral.
    """
    num_groups = len(clean_groups)

    # Aloca vetores de tamanho (num_groups + 1) para que o índice 'gid' corresponda diretamente
    # ao ID do grupo (o índice 0 permanece zerado, representando pixels sem borda).
    mean_x = np.zeros(num_groups + 1, dtype=np.float32)
    mean_y = np.zeros(num_groups + 1, dtype=np.float32)
    mean_theta = np.zeros(num_groups + 1, dtype=np.float32)
    group_mag = np.zeros(num_groups + 1, dtype=np.float32)
    rep_r = np.zeros(num_groups + 1, dtype=np.int32)
    rep_c = np.zeros(num_groups + 1, dtype=np.int32)

    for gid, pixels in clean_groups.items():
        # Converte a lista de tuplas [(r, c), ...] em uma matriz Nx2 para indexação vetorizada.
        coords = np.array(pixels)
        rs = coords[:, 0]
        cs = coords[:, 1]

        # Centro de massa (x_i) do grupo em coordenadas de imagem (coluna = x, linha = y).
        mean_y[gid] = np.mean(rs)
        mean_x[gid] = np.mean(cs)

        # Escolhe o primeiro pixel do grupo como posição representativa x_barra_i.
        # Conforme a Seção 3.2, qualquer pixel do grupo pode ser escolhido: se o grupo cruzar a
        # borda da caixa, ele será penalizado de qualquer forma; se estiver todo dentro, x_barra_i
        # estará dentro da caixa e será somado pela imagem integral.
        rep_r[gid] = int(rs[0])
        rep_c[gid] = int(cs[0])

        # Soma m_i de todas as intensidades de borda m_p dos pixels deste grupo.
        group_mag[gid] = np.sum(edge_magnitude[rs, cs])

        # Média circular para ângulos não-direcionados em [0, pi):
        # Fazer média aritmética simples falharia (ex: média de 1° e 179° daria 90°, perpendicular!).
        # Multiplicar por 2 mapeia [0, pi) para o círculo completo [0, 2*pi), permitindo somar
        # vetores unitários (cos, sin) e depois dividir o ângulo resultante por 2.
        angles = orimap[rs, cs]
        mean_theta[gid] = (
            0.5 * np.arctan2(np.sum(np.sin(2.0 * angles)), np.sum(np.cos(2.0 * angles)))
        ) % np.pi

    return num_groups, mean_x, mean_y, mean_theta, group_mag, rep_r, rep_c


def compute_group_affinities(
    group_map, edge_rows, edge_cols, num_groups, mean_x, mean_y, mean_theta, aff_threshold=0.05
):
    """
    Implementa a Equação 1 da Seção 3.1: constrói um grafo esparso ponderado entre grupos vizinhos.
    Dois grupos têm alta afinidade (próxima de 1.0) quando estão próximos e alinhados na mesma
    direção (formando um contorno contínuo quebrado em segmentos). Têm afinidade baixa (próxima
    de 0.0) quando formam quinas ou junções em 'T'.
    """
    height, width = group_map.shape

    # Conjunto de pares únicos (g1, g2) de grupos separados por no máximo 2 pixels.
    neighbor_pairs = set()

    # Varre todos os pixels de borda ativos para encontrar grupos próximos entre si.
    for r, c in zip(edge_rows, edge_cols):
        g1 = int(group_map[r, c])
        if g1 == 0:
            continue

        # Regra da Seção 3.1: grupos separados por mais de 2 pixels têm afinidade zero.
        # Uma janela 5x5 (deslocamentos de -2 a +2) cobre exatamente o raio de 2 pixels.
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = r + dr, c + dc
                if 0 <= nr < height and 0 <= nc < width:
                    g2 = int(group_map[nr, nc])
                    # Exigir 'g2 > g1' evita comparar um grupo consigo mesmo (g1 == g2) e impede
                    # duplicatas simétricas como (3, 7) e (7, 3) no conjunto.
                    if g2 > g1:
                        neighbor_pairs.add((g1, g2))

    # Grafo representado como lista de adjacência: adj[u] = [(vizinho_v, afinidade_uv), ...].
    adj = [[] for _ in range(num_groups + 1)]

    for g1, g2 in neighbor_pairs:
        # Calcula o ângulo theta_ij da reta imaginária que liga o centróide de g1 ao de g2.
        theta_ij = np.arctan2(mean_y[g2] - mean_y[g1], mean_x[g2] - mean_x[g1]) % np.pi

        # Equação 1 do artigo com expoente gamma = 2:
        # a(s_i, s_j) = |cos(theta_i - theta_ij) * cos(theta_j - theta_ij)|^2
        # - Se g1 e g2 apontam um para o outro, os ângulos batem com theta_ij -> cos ~ 1 -> aff ~ 1.
        # - Se algum deles aponta perpendicularmente a theta_ij -> cos ~ 0 -> aff ~ 0.
        aff = float((abs(np.cos(mean_theta[g1] - theta_ij) * np.cos(mean_theta[g2] - theta_ij))) ** 2)

        # Regra da Seção 3.1: armazena apenas afinidades > 0.05 para manter o grafo esparso
        # e acelerar a propagação de caminho máximo (Equação 2) durante a avaliação das caixas.
        if aff > aff_threshold:
            adj[g1].append((g2, aff))
            adj[g2].append((g1, aff))

    return adj