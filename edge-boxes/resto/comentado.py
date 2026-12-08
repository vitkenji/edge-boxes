import heapq  # Fila de prioridade (min-heap) usada no algoritmo de caminho máximo (Dijkstra modificado) para propagar afinidades
import os     # Manipulação de caminhos e criação de diretórios no sistema operacional
import cv2    # Biblioteca OpenCV para leitura de imagens, detecção de bordas estruturadas, imagens integrais e desenho
import numpy as np  # Biblioteca para operações vetorizadas, matrizes numéricas e cálculos trigonométricos

# Número de caixas delimitadoras (object proposals) finais mantidas
N_boxes = 23

output_dir = "edge_boxes_output"
os.makedirs(output_dir, exist_ok=True)  # Cria o diretório caso ainda não exista (sem gerar erro se já existir)

# Carrega a imagem de entrada do disco no formato padrão BGR do OpenCV (matriz H x W x 3 de uint8)
img = cv2.imread("../images/car.jpg")
# Converte de BGR para RGB e normaliza os valores dos pixels de [0, 255] para ponto flutuante [0.0, 1.0],
# formato exigido pelo detector de bordas estruturadas (Structured Edge Detection) do OpenCV
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


# ==============================================================================
# ETAPA 1: DETECÇÃO DE BORDAS ESTRUTURADAS E SUPRESSÃO DE NÃO-MÁXIMOS (SEÇÃO 3)
# ==============================================================================
# Instancia o detector de bordas baseado em Florestas Estruturadas (Dollár & Zitnick) carregando o modelo pré-treinado
edge_detector = cv2.ximgproc.createStructuredEdgeDetection("model.yml.gz")

# Calcula o mapa denso de probabilidade/força de borda (m_p) para cada pixel da imagem
edges = edge_detector.detectEdges(rgb_img)

# Calcula o mapa de orientação local (\theta_p, em radianos) perpendicular ao gradiente da borda em cada pixel
orimap = edge_detector.computeOrientation(edges)

# Aplica Supressão de Não-Máximos (NMS) ortogonal à direção da borda para afinar as bordas aos picos locais (1 pixel de largura)
edges = edge_detector.edgesNms(edges, orimap)

# Aplica limiarização (m_p > 0.1 conforme Seção 3 do artigo) para descartar ruídos fracos e manter apenas bordas relevantes.
# edge_magnitude: matriz 2D (height x width) contendo a magnitude m_p das bordas válidas e 0.0 no restante
edge_magnitude = np.where(edges > 0.1, edges, 0.0).astype(np.float32)


# ==============================================================================
# ETAPA 2A: AGRUPAMENTO GULOSO DE PIXELS DE BORDA (SEÇÃO 3.1 - EDGE GROUPS)
# ==============================================================================
# Obtém as dimensões espaciais da imagem: altura (número de linhas) e largura (número de colunas)
height, width = edge_magnitude.shape

# Mapa 2D (height x width) que armazena o ID inteiro do grupo de borda s_i ao qual cada pixel pertence (0 = fundo/sem borda)
group_map = np.zeros((height, width), dtype=np.int32)

# Dicionário que mapeia {id_do_grupo: lista_de_tuplas_(linha, coluna)} com todos os pixels pertencentes a cada grupo
group_pixels = {}

# Contador incremental para atribuir identificadores únicos a cada novo grupo criado
group_id = 0

# Deslocamentos relativos (dr, dc) para percorrer a vizinhança-8 de um pixel (diagonais + ortogonais)
neighbor_offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Extrai os índices de linha (edge_rows) e coluna (edge_cols) de todos os pixels ativos de borda
# se existe um numero n em edge_rows, entao a linha n tem um pixel de borda.
edge_rows, edge_cols = np.where(edge_magnitude > 0.1)



# Percorre cada pixel de borda como potencial semente de um novo grupo s_i (abordagem gulosa da Seção 3.1)
for start_r, start_c in zip(edge_rows, edge_cols):
    # Se o pixel já foi incorporado a algum grupo anteriormente, pula para o próximo
    if group_map[start_r, start_c] != 0:
        continue
    # Inicia um novo grupo de borda
    group_id += 1
    group_map[start_r, start_c] = group_id
    pixels = [(start_r, start_c)]  # Lista de coordenadas que compõem o grupo atual
    angle_sum = 0.0                # Soma acumulada das diferenças angulares ao longo do contorno
    curr_r, curr_c = start_r, start_c  # Posição da ponta atual do contorno em crescimento

    # Cresce o grupo passo a passo escolhendo sempre o vizinho 8-conectado com menor variação de orientação
    while True:
        best_diff = np.pi       # Inicializa a menor diferença angular com o valor máximo possível (\pi)
        best_r, best_c = -1, -1 # Coordenadas do melhor próximo pixel vizinho (-1 indica que nenhum foi encontrado)
        # Orientação do pixel atual normalizada para o intervalo [0, \pi), pois bordas não têm sentido (0 == \pi)
        curr_theta = orimap[curr_r, curr_c] % np.pi

        # Verifica todos os 8 vizinhos ao redor de (curr_r, curr_c)
        for dr, dc in neighbor_offsets:
            nr, nc = curr_r + dr, curr_c + dc
            # Garante que o vizinho está dentro dos limites da imagem
            if 0 <= nr < height and 0 <= nc < width:
                # Verifica se o vizinho é um pixel de borda válido e ainda não pertence a nenhum grupo
                if edge_magnitude[nr, nc] > 0.1 and group_map[nr, nc] == 0:
                    # Calcula a diferença angular absoluta modulo \pi
                    diff = abs(curr_theta - (orimap[nr, nc] % np.pi))
                    # Como ângulos de borda são não-direcionais (\in [0, \pi)), a maior distância entre dois ângulos é \pi/2
                    if diff > np.pi / 2:
                        diff = np.pi - diff
                    # Atualiza o melhor vizinho caso tenha a menor mudança de direção até agora
                    if diff < best_diff:
                        best_diff = diff
                        best_r, best_c = nr, nc

        # Critério de parada da Seção 3.1: encerra o grupo se não houver vizinho livre
        # ou se a curvatura acumulada (angle_sum + best_diff) ultrapassar o limiar \pi/2 (90 graus)
        if best_r == -1 or angle_sum + best_diff > np.pi / 2:
            break

        # Incorpora o melhor vizinho ao grupo atual, acumula a variação angular e avança a ponta do contorno
        angle_sum += best_diff
        group_map[best_r, best_c] = group_id
        pixels.append((best_r, best_c))
        curr_r, curr_c = best_r, best_c

    # Salva a lista completa de pixels do grupo recém-formado
    group_pixels[group_id] = pixels

# Pós-processamento da Seção 3.1 ("Small groups are merged with neighboring groups"):
# Funde grupos muito pequenos (< 3 pixels) a algum grupo vizinho adjacente para evitar fragmentação excessiva
for gid in list(group_pixels.keys()):
    if len(group_pixels[gid]) < 3:
        target_id = 0  # ID do grupo vizinho que absorverá o grupo pequeno
        # Procura qualquer pixel pertencente a outro grupo na vizinhança-8 dos pixels deste grupo pequeno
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
        # Se encontrou um grupo vizinho válido, transfere os pixels e remove o grupo pequeno
        if target_id != 0:
            for r, c in group_pixels[gid]:
                group_map[r, c] = target_id
            group_pixels[target_id].extend(group_pixels[gid])
            del group_pixels[gid]

# Reindexa os grupos restantes de forma contígua de 1 até num_groups e atualiza o group_map
clean_groups = {}
group_map.fill(0)
for new_id, (_, pixels) in enumerate(group_pixels.items(), start=1):
    clean_groups[new_id] = pixels
    for r, c in pixels:
        group_map[r, c] = new_id
num_groups = len(clean_groups)  # Total final de grupos de borda válidos na imagem


# ==============================================================================
# ETAPA 2B: PROPRIEDADES DOS GRUPOS E AFINIDADES ENTRE PARES (SEÇÃO 3.1, EQ. 1)
# ==============================================================================
# Arrays indexados por gid (1..num_groups; índice 0 reservado ao fundo) para armazenar propriedades de cada grupo s_i:
mean_x = np.zeros(num_groups + 1, dtype=np.float32)      # Coordenada média X (coluna) do centroide x_i do grupo
mean_y = np.zeros(num_groups + 1, dtype=np.float32)      # Coordenada média Y (linha) do centroide x_i do grupo
mean_theta = np.zeros(num_groups + 1, dtype=np.float32)  # Orientação média \theta_i do grupo em [0, \pi)
group_mag = np.zeros(num_groups + 1, dtype=np.float32)   # Soma m_i = \sum_{p \in s_i} m_p das magnitudes das bordas do grupo
rep_r = np.zeros(num_groups + 1, dtype=np.int32)         # Linha do pixel representante arbitrário \bar{x}_i \in s_i (Seção 3.2)
rep_c = np.zeros(num_groups + 1, dtype=np.int32)         # Coluna do pixel representante arbitrário \bar{x}_i \in s_i (Seção 3.2)

for gid, pixels in clean_groups.items():
    coords = np.array(pixels)
    rs = coords[:, 0]  # Vetor com todas as linhas dos pixels do grupo
    cs = coords[:, 1]  # Vetor com todas as colunas dos pixels do grupo
    mean_y[gid] = np.mean(rs)
    mean_x[gid] = np.mean(cs)
    # Escolhe o primeiro pixel do grupo como ponto representante \bar{x}_i (o artigo prova na Seção 3.2 que a escolha exata não importa)
    rep_r[gid] = int(rs[0])
    rep_c[gid] = int(cs[0])
    # Soma total das forças de borda do grupo (m_i)
    group_mag[gid] = np.sum(edge_magnitude[rs, cs])
    # Calcula a média circular de ângulos não-orientados duplicando os ângulos (2 * angles) antes de aplicar atan2 e dividindo por 2
    angles = orimap[rs, cs]
    mean_theta[gid] = (0.5 * np.arctan2(np.sum(np.sin(2.0 * angles)), np.sum(np.cos(2.0 * angles)))) % np.pi

# Identifica pares de grupos distintos (g1, g2) separados por no máximo 2 pixels de distância
# (conforme Seção 3.1: "If two edge groups are separated by more than 2 pixels their affinity is set to zero")
neighbor_pairs = set()
for r, c in zip(edge_rows, edge_cols):
    g1 = int(group_map[r, c])
    if g1 == 0:
        continue
    # Janela 5x5 centrada em (r, c) cobre deslocamentos de -2 a +2 pixels em ambas as direções
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            nr, nc = r + dr, c + dc
            if 0 <= nr < height and 0 <= nc < width:
                g2 = int(group_map[nr, nc])
                # g2 > g1 evita duplicar pares (g1, g2) e (g2, g1) e evita auto-pares (g1 == g2)
                if g2 > g1:
                    neighbor_pairs.add((g1, g2))

# Constrói a lista de adjacência esparsa do grafo de grupos: adj[g1] = [(g2, afinidade), ...]
adj = [[] for _ in range(num_groups + 1)]
for g1, g2 in neighbor_pairs:
    # Ângulo \theta_{ij} da reta que conecta os centroides x_i e x_j dos dois grupos
    theta_ij = np.arctan2(mean_y[g2] - mean_y[g1], mean_x[g2] - mean_x[g1]) % np.pi
    # Equação (1) do artigo: a(s_i, s_j) = |\cos(\theta_i - \theta_{ij}) \cos(\theta_j - \theta_{ij})|^\gamma, com \gamma = 2.
    # Mede o quão colineares são os dois grupos (alta afinidade se ambos apontam na direção que os liga)
    aff = float((abs(np.cos(mean_theta[g1] - theta_ij) * np.cos(mean_theta[g2] - theta_ij))) ** 2)
    # Conforme Seção 3.1, apenas afinidades acima de 0.05 são armazenadas para eficiência computacional
    if aff > 0.05:
        adj[g1].append((g2, aff))
        adj[g2].append((g1, aff))


# ==============================================================================
# ETAPA 3: ESTRUTURAS DE DADOS EFICIENTES PARA CONSULTAS RÁPIDAS (SEÇÕES 3.2 E 3.3)
# ==============================================================================
# Estruturas L_r e K_r (Seção 3.3) para encontrar em tempo quase constante quais grupos cruzam as bordas horizontais (topo/base) da caixa:
# row_L[r]: lista compactada (Run-Length Encoding) da sequência de IDs de grupos distintos ao longo da linha r
# row_K[r, c]: índice dentro de row_L[r] correspondente à coluna c (assim row_L[r][row_K[r, c]] == group_map[r, c])
row_L = []
row_K = np.zeros((height, width), dtype=np.int32)
for r in range(height):
    curr_L = []
    prev_g = -1
    for c in range(width):
        g = int(group_map[r, c])
        # Só adiciona à lista quando há mudança de grupo (comprime longas sequências de 0s ou do mesmo grupo)
        if g != prev_g:
            curr_L.append(g)
            prev_g = g
        row_K[r, c] = len(curr_L) - 1
    row_L.append(curr_L)

# Estruturas análogas L_c e K_c (Seção 3.3) para as bordas verticais (esquerda/direita) da caixa:
# col_L[c]: lista compactada dos IDs de grupos ao longo da coluna c
# col_K[c, r]: índice dentro de col_L[c] correspondente à linha r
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

# Mapa 2D esparso onde a magnitude total m_i de cada grupo é depositada exclusivamente no seu pixel representante (rep_r[gid], rep_c[gid])
group_mag_map = np.zeros((height, width), dtype=np.float32)
for gid in range(1, num_groups + 1):
    group_mag_map[rep_r[gid], rep_c[gid]] += group_mag[gid]

# Imagens integrais (Seção 3.2) para calcular somas retangulares em tempo O(1):
# int_group_mag: soma rápida de m_i de todos os grupos cujo pixel representante \bar{x}_i cai dentro de uma caixa b
int_group_mag = cv2.integral(group_mag_map)
# int_edge_mag: soma rápida de m_p de todos os pixels de borda dentro da subcaixa central b^{in} (Equação 4)
int_edge_mag = cv2.integral(edge_magnitude)


# ==============================================================================
# ETAPA 4: CONFIGURAÇÃO E GERAÇÃO DA JANELA DESLIZANTE (SEÇÃO 3.4)
# ==============================================================================
alpha = 0.65      # Parâmetro \alpha que define a sobreposição (IoU) entre caixas vizinhas na busca em grade (padrão = 0.65)
beta = 0.6        # Parâmetro \beta de limiar de IoU usado na Supressão de Não-Máximos (NMS) final
min_area = 2000.0 # Área mínima (\sigma) das janelas candidatas em pixels
max_ar = 3.0      # Razão de aspecto máxima (\tau = 3.0); a razão de aspecto varia de 1/\tau até \tau

# Fatores multiplicativos e translacionais derivados matematicamente de \alpha para que passos adjacentes tenham IoU = \alpha:
scale_step = 1.0 / alpha                        # Passo multiplicativo de escala (área)
ar_step = ((1.0 + alpha) / (2.0 * alpha)) ** 2  # Passo multiplicativo de razão de aspecto (aspect ratio)
trans_factor = (1.0 - alpha) / (1.0 + alpha)    # Fração da largura/altura usada como passo de translação

# Gera o conjunto inicial de caixas candidatas via busca em janela deslizante (posição, escala e razão de aspecto)
sw_boxes = set()
curr_area = min_area
max_area = float(height * width)

while curr_area <= max_area:
    curr_ar = 1.0 / max_ar
    while curr_ar <= max_ar + 1e-6:
        # Calcula largura (bw) e altura (bh) a partir da área atual e da razão de aspecto (bw / bh = curr_ar)
        bw = int(round(np.sqrt(curr_area * curr_ar)))
        bh = int(round(np.sqrt(curr_area / curr_ar)))
        # Ignora caixas menores que 10x10 pixels ou maiores que as dimensões da imagem
        if 10 <= bw < width and 10 <= bh < height:
            step_c = max(1, int(round(bw * trans_factor)))  # Passo horizontal em pixels
            step_r = max(1, int(round(bh * trans_factor)))  # Passo vertical em pixels
            for r0 in range(0, height - bh, step_r):
                r1 = r0 + bh
                for c0 in range(0, width - bw, step_c):
                    c1 = c0 + bw
                    # Armazena a caixa como tupla (topo, esquerda, base, direita)
                    sw_boxes.add((r0, c0, r1, c1))
        curr_ar *= ar_step
    curr_area *= scale_step


# ==============================================================================
# ETAPA 5: PONTUAÇÃO DAS CAIXAS (EQS. 2, 3, 4) E REFINAMENTO GROSSO-PARA-FINO
# ==============================================================================
score_cache = {}          # Cache {caixa (r0, c0, r1, c1): pontuação h_b^{in}} para evitar recomputar caixas repetidas
to_eval = list(sw_boxes)  # Lista de caixas pendentes de avaliação no ciclo atual
refining = False          # Flag de estado: False = avaliando grade inicial; True = refinando sementes promissoras
active_boxes = []         # Lista de estados das caixas ainda em processo de refinamento iterativo
refined_boxes = []        # Lista final de pares (pontuação, caixa) após convergência do refinamento

while True:
    # 5.1. Avalia a pontuação h_b^{in} de todas as caixas inéditas em to_eval
    for box in to_eval:
        if box in score_cache:
            continue
        r0, c0, r1, c1 = box
        bw = c1 - c0  # Largura da caixa (b_w)
        bh = r1 - r0  # Altura da caixa (b_h)

        # Encontra o conjunto S_b de grupos que interceptam qualquer um dos 4 lados do perímetro da caixa (Seção 3.3)
        boundary_groups = set()
        # Borda superior (linha r0, colunas c0..c1) usando consulta comprimida row_L / row_K
        for g in row_L[r0][row_K[r0, c0] : row_K[r0, c1] + 1]:
            if g > 0:
                boundary_groups.add(g)
        # Borda inferior (linha r1, colunas c0..c1)
        for g in row_L[r1][row_K[r1, c0] : row_K[r1, c1] + 1]:
            if g > 0:
                boundary_groups.add(g)
        # Borda esquerda (coluna c0, linhas r0..r1) usando consulta comprimida col_L / col_K
        for g in col_L[c0][col_K[c0, r0] : col_K[c0, r1] + 1]:
            if g > 0:
                boundary_groups.add(g)
        # Borda direita (coluna c1, linhas r0..r1)
        for g in col_L[c1][col_K[c1, r0] : col_K[c1, r1] + 1]:
            if g > 0:
                boundary_groups.add(g)

        # Propagação de afinidade (Equação 2): calcula 1 - w_b(s_i) = \max_T \prod a(t_j, t_{j+1}),
        # ou seja, o caminho de maior produto de afinidades ligando algum grupo da borda (t_1 \in S_b) ao grupo s_i.
        # Utiliza busca tipo Dijkstra com heap máximo (valores negados na min-heap heapq)
        max_aff = {}  # Dicionário {gid: afinidade_máxima_até_a_borda}, equivalente a 1 - w_b(s_i)
        pq = []
        for g in boundary_groups:
            max_aff[g] = 1.0  # Grupos que tocam diretamente a borda têm afinidade 1.0 (w_b = 0)
            heapq.heappush(pq, (-1.0, g))

        while pq:
            neg_a, u = heapq.heappop(pq)
            curr_a = -neg_a
            # Ignora entradas obsoletas na fila caso um caminho melhor para 'u' já tenha sido processado
            if curr_a < max_aff.get(u, 0.0):
                continue
            for v, w_uv in adj[u]:
                cand_a = curr_a * w_uv
                if cand_a > max_aff.get(v, 0.0):
                    max_aff[v] = cand_a
                    heapq.heappush(pq, (-cand_a, v))

        # Soma rápida via imagem integral da magnitude m_i de todos os grupos com representante \bar{x}_i dentro de [r0..r1, c0..c1]
        box_mag_sum = float(
            int_group_mag[r1 + 1, c1 + 1]
- int_group_mag[r0, c1 + 1]
- int_group_mag[r1 + 1, c0]
            + int_group_mag[r0, c0]
        )

        # Subtrai a contribuição (1 - w_b(s_i)) * m_i dos grupos conectados à borda (Seção 3.2),
        # mantendo apenas os contornos inteiramente contidos dentro da caixa
        for g, aff_val in max_aff.items():
            if r0 <= rep_r[g] <= r1 and c0 <= rep_c[g] <= c1:
                box_mag_sum -= aff_val * float(group_mag[g])

        # Define a caixa interna b^{in} centrada em b com metade da largura (b_w / 2) e metade da altura (b_h / 2) (Equação 4)
        center_r = (r0 + r1) / 2.0
        center_c = (c0 + c1) / 2.0
        in_r0 = max(r0, int(round(center_r - bh / 4.0)))
        in_r1 = min(r1, int(round(center_r + bh / 4.0)))
        in_c0 = max(c0, int(round(center_c - bw / 4.0)))
        in_c1 = min(c1, int(round(center_c + bw / 4.0)))

        # Soma das magnitudes de borda dentro de b^{in} via imagem integral (bordas no miolo importam menos que no contorno do objeto)
        in_mag_sum = float(
            int_edge_mag[in_r1 + 1, in_c1 + 1]
- int_edge_mag[in_r0, in_c1 + 1]
- int_edge_mag[in_r1 + 1, in_c0]
            + int_edge_mag[in_r0, in_c0]
        )

        # Denominador de normalização: 2 * (b_w + b_h)^\kappa com \kappa = 1.5 (Equações 3 e 4) para compensar o viés de janelas maiores
        denom = 2.0 * ((bw + bh) ** 1.5)
        # Pontuação final h_b^{in} da caixa armazenada no cache
        score_cache[box] = max(0.0, (box_mag_sum - in_mag_sum) / denom)

    # 5.2. Transição da janela deslizante para o refinamento ou execução de um passo de refinamento (Seção 3.4)
    if not refining:
        # Seleciona todas as caixas da grade inicial com pontuação acima do limiar 0.01 (Seção 3.4 / 4.1)
        seeds = [(sc, bx) for bx, sc in score_cache.items() if sc > 0.01]
        if not seeds:
            seeds = [(sc, bx) for bx, sc in score_cache.items()]
        seeds.sort(reverse=True)
        # Inicializa o vetor de estado de cada caixa ativa:
        # [centro_r, centro_c, altura, largura, passo_r, passo_c, passo_escala, passo_aspect_ratio, melhor_score, melhor_caixa]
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
        # Executa uma iteração da busca gulosa em 8 vizinhos (cima, baixo, esquerda, direita, +escala, -escala, +AR, -AR)
        next_active = []
        for state in active_boxes:
            cr, cc, bh, bw, dr, dc, ds, dar, best_sc, best_bx = state
            s_mult = np.sqrt(1.0 + ds)    # Fator multiplicativo de escala no passo atual
            ar_mult = np.sqrt(1.0 + dar)  # Fator multiplicativo de razão de aspecto no passo atual
            candidates = [
                (cr - dr, cc, bh, bw),                      # Deslocar para cima
                (cr + dr, cc, bh, bw),                      # Deslocar para baixo
                (cr, cc - dc, bh, bw),                      # Deslocar para esquerda
                (cr, cc + dc, bh, bw),                      # Deslocar para direita
                (cr, cc, bh * s_mult, bw * s_mult),         # Aumentar escala
                (cr, cc, bh / s_mult, bw / s_mult),         # Diminuir escala
                (cr, cc, bh / ar_mult, bw * ar_mult),       # Deixar mais larga (maior aspect ratio)
                (cr, cc, bh * ar_mult, bw / ar_mult),       # Deixar mais alta (menor aspect ratio)
            ]
            improved = False
            for n_cr, n_cc, n_bh, n_bw in candidates:
                # Converte centro/dimensões de volta para coordenadas inteiras (nr0, nc0, nr1, nc1) respeitando os limites da imagem
                nr0 = max(0, min(height - 3, int(round(n_cr - n_bh / 2.0))))
                nr1 = max(nr0 + 2, min(height - 1, int(round(n_cr + n_bh / 2.0))))
                nc0 = max(0, min(width - 3, int(round(n_cc - n_bw / 2.0))))
                nc1 = max(nc0 + 2, min(width - 1, int(round(n_cc + n_bw / 2.0))))
                nbx = (nr0, nc0, nr1, nc1)
                n_sc = score_cache.get(nbx, -1.0)
                # Se algum vizinho obteve pontuação estritamente maior, move a caixa para essa nova posição/escala
                if n_sc > best_sc:
                    best_sc = n_sc
                    best_bx = nbx
                    cr = (nr0 + nr1) / 2.0
                    cc = (nc0 + nc1) / 2.0
                    bh = float(nr1 - nr0)
                    bw = float(nc1 - nc0)
                    improved = True
            # Se nenhum vizinho melhorou a pontuação, reduz os passos de busca pela metade (Seção 3.4)
            if not improved:
                dr *= 0.5
                dc *= 0.5
                ds *= 0.5
                dar *= 0.5
            # Critério de parada do artigo: encerra o refinamento desta caixa quando o passo translacional for menor que 2 pixels
            if max(dr, dc) < 2.0:
                refined_boxes.append((best_sc, best_bx))
            else:
                next_active.append([cr, cc, bh, bw, dr, dc, ds, dar, best_sc, best_bx])
        active_boxes = next_active

    # Encerra o loop principal quando todas as caixas ativas convergirem
    if not active_boxes:
        break

    # Prepara a lista de todas as caixas vizinhas inéditas que precisarão ser avaliadas na próxima iteração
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


# ==============================================================================
# ETAPA 6: SUPRESSÃO DE NÃO-MÁXIMOS (NMS) NAS PROPOSTAS REFINADAS (SEÇÃO 3.4)
# ==============================================================================
# Ordena todas as caixas refinadas da maior pontuação para a menor
refined_boxes.sort(reverse=True)
final_boxes = []  # Lista final com até N_boxes propostas não-redundantes

for sc, bx in refined_boxes:
    r0, c0, r1, c1 = bx
    area_a = (r1 - r0) * (c1 - c0)
    keep = True
    # Compara a caixa atual com todas as caixas de maior score já aceitas em final_boxes
    for _, k_bx in final_boxes:
        kr0, kc0, kr1, kc1 = k_bx
        # Calcula o retângulo de interseção entre bx e k_bx
        inter_r0 = max(r0, kr0)
        inter_c0 = max(c0, kc0)
        inter_r1 = min(r1, kr1)
        inter_c1 = min(c1, kc1)
        if inter_r1 > inter_r0 and inter_c1 > inter_c0:
            inter_area = (inter_r1 - inter_r0) * (inter_c1 - inter_c0)
            area_b = (kr1 - kr0) * (kc1 - kc0)
            # Calcula a métrica Intersection over Union (IoU = Área da Interseção / Área da União)
            iou = inter_area / float(area_a + area_b - inter_area)
            # Descarta a caixa se a sobreposição ultrapassar o limiar \beta (Seção 3.4)
            if iou > beta:
                keep = False
                break
    if keep:
        final_boxes.append((sc, bx))
        if len(final_boxes) >= N_boxes:
            break


# ==============================================================================
# ETAPA 7: GERAÇÃO DAS VISUALIZAÇÕES DIAGNÓSTICAS (FIGURAS 1 E 3 DO ARTIGO)
# ==============================================================================
# Extrai a proposta de maior pontuação (melhor candidata)
best_score, best_box = final_boxes[0]

# Seleciona uma caixa de porte médio (entre 25% e 80% da imagem) com a menor pontuação para fins de comparação visual (como na Fig. 1, linha 5)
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

# Painel 2 (Step 1): inverte as magnitudes das bordas para exibir linhas escuras sobre fundo branco (Fig. 1, linha 2)
inv_edges = ((1.0 - edge_magnitude) * 255).astype(np.uint8)
edge_vis = cv2.cvtColor(inv_edges, cv2.COLOR_GRAY2BGR)

# Painel 3 (Step 2): atribui uma cor aleatória reprodutível (seed 42) para cada grupo de borda s_i sobre fundo branco (Fig. 1, linha 3)
rng = np.random.default_rng(42)
palette = rng.integers(30, 230, size=(num_groups + 1, 3), dtype=np.uint8)
palette[0] = [255, 255, 255]  # Fundo (grupo 0) permanece branco
group_vis = palette[group_map]

# Painel 4 (Step 3): desenha as N_boxes propostas finais sobre a imagem original (do menor para o maior score, destacando o topo)
step3_vis = img.copy()
for idx in range(len(final_boxes) - 1, -1, -1):
    sc, (r0, c0, r1, c1) = final_boxes[idx]
    cv2.rectangle(step3_vis, (c0, r0), (c1, r1), (255, 140, 0), 2)

# Painéis 5 e 6: ilustra o funcionamento interno da pontuação (como na Fig. 1, linhas 4 e 5) para best_box e worst_box
box_vis_panels = []
for target_box in [best_box, worst_box]:
    r0, c0, r1, c1 = target_box
    # Recalcula os grupos na borda da caixa alvo (S_b)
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

    # Propaga as afinidades a partir da borda da caixa para obter 1 - w_b(s_i) de cada grupo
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

    # Pinta todos os grupos fora da caixa de cinza claro [210, 210, 210] sobre fundo branco
    panel_canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    panel_canvas[group_map > 0] = [210, 210, 210]
    sub_map = group_map[r0 : r1 + 1, c0 : c1 + 1]
    # Dentro da caixa, colore cada grupo interpolando entre VERDE (w_b = 1, contido) e VERMELHO (w_b = 0, vaza pela borda)
    for gid in np.unique(sub_map):
        if gid == 0:
            continue
        w_val = 1.0 - vis_aff.get(int(gid), 0.0)  # Peso w_b(s_i) \in [0, 1]
        color = [0, int(190 * w_val), int(220 * (1.0 - w_val))]  # Formato BGR: [Azul=0, Verde=190*w_val, Vermelho=220*(1-w_val)]
        panel_canvas[r0 : r1 + 1, c0 : c1 + 1][sub_map == gid] = color
    # Desenha o retângulo da caixa analisada sobre o painel
    cv2.rectangle(panel_canvas, (c0, r0), (c1, r1), (220, 60, 20), 2)
    box_vis_panels.append(panel_canvas)

best_vis, worst_vis = box_vis_panels

# Lista dos 6 painéis em resolução original e seus respectivos nomes de arquivo para exportação em disco
raw_panels = [img, edge_vis, group_vis, step3_vis, best_vis, worst_vis]
filenames = [
    "01_original.png",
    "02_step1_edges.png",
    "03_step2_groups.png",
    "04_step3_proposals.png",
    f"05_candidate_box_{best_score:.3f}.png",
    f"06_worst_box_{worst_score:.3f}.png",
]

# Salva cada imagem individualmente no diretório output_dir
for fname, panel in zip(filenames, raw_panels):
    cv2.imwrite(os.path.join(output_dir, fname), panel)

# Calcula um fator de escala uniforme para que a grade 2x3 caiba confortavelmente na tela (máx. 1500x850 px)
scale = min(1500 / (width * 3), 850 / (height * 2), 1.0)
titles = [
    "original",
    "step 1",
    "step 2",
    "step 3",
    f"candidate box ({best_score:.3f})",
    f"worst box ({worst_score:.3f})",
]

# Redimensiona cada painel, adiciona uma faixa de título superior e uma borda escura ao redor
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

# Empilha os 3 primeiros painéis na linha superior e os 3 últimos na linha inferior para formar o mosaico final
top_row = np.hstack(grid_panels[:3])
bottom_row = np.hstack(grid_panels[3:])
combined_vis = np.vstack((top_row, bottom_row))

# Exibe a janela interativa com todas as etapas do algoritmo e aguarda qualquer tecla para fechar
cv2.imshow("Edge Boxes", combined_vis)
cv2.waitKey(0)
cv2.destroyAllWindows()