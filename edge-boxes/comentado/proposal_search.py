import numpy as np


def generate_sliding_windows(height, width, alpha=0.65, min_area=2000.0, max_ar=3.0):
    """
    Seção 3.4 do artigo: gera a grade inicial de janelas deslizantes sobre posição, escala e
    razão de aspecto, dimensionando os passos para que janelas vizinhas tenham IoU = alpha.
    """
    # Fatores multiplicativos de passo derivados geometricamente para manter sobreposição = alpha.
    scale_step = 1.0 / alpha
    ar_step = ((1.0 + alpha) / (2.0 * alpha)) ** 2
    trans_factor = (1.0 - alpha) / (1.0 + alpha)

    # Conjunto de caixas únicas (r0, c0, r1, c1) geradas pela varredura inicial.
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

    return sw_boxes


def refine_proposals(sw_boxes, height, width, alpha, score_fn):
    """
    Seção 3.4 do artigo: avalia as janelas iniciais e realiza uma busca gulosa coarse-to-fine
    nas caixas promissoras (score > 0.01), dividindo os passos pela metade a cada falha até
    que o passo de translação seja menor que 2 pixels.
    """
    scale_step = 1.0 / alpha
    ar_step = ((1.0 + alpha) / (2.0 * alpha)) ** 2
    trans_factor = (1.0 - alpha) / (1.0 + alpha)

    # Cache {caixa: score} para evitar recalcular janelas já visitadas durante o refinamento.
    score_cache = {}

    # Lote de caixas inéditas a serem pontuadas na rodada atual.
    to_eval = list(sw_boxes)

    # Controla se estamos na primeira passagem (grade inicial) ou na fase iterativa de ajuste fino.
    refining = False

    # Lista de estados ativos em refinamento: [cr, cc, bh, bw, dr, dc, ds, dar, best_sc, best_bx].
    active_boxes = []

    # Lista final de pares (score, caixa) após convergência de todas as sementes.
    refined_boxes = []

    while True:
        # Avalia todas as caixas pendentes da iteração atual.
        for box in to_eval:
            if box not in score_cache:
                score_cache[box] = score_fn(box)

        if not refining:
            # Seleciona como sementes todas as janelas da grade com pontuação > 0.01.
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

                # Gera os 8 vizinhos locais: +/- linha, +/- coluna, +/- escala e +/- proporção.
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

                # Se nenhum vizinho melhorou a pontuação, reduz os passos de busca pela metade.
                if not improved:
                    dr *= 0.5
                    dc *= 0.5
                    ds *= 0.5
                    dar *= 0.5

                # Critério de parada do artigo: passo translacional menor que 2 pixels.
                if max(dr, dc) < 2.0:
                    refined_boxes.append((best_sc, best_bx))
                else:
                    next_active.append([cr, cc, bh, bw, dr, dc, ds, dar, best_sc, best_bx])

            active_boxes = next_active

        if not active_boxes:
            break

        # Coleta os novos vizinhos das caixas ainda ativas para serem pontuados na próxima rodada.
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

    return refined_boxes, score_cache


def non_maximal_suppression(refined_boxes, beta=0.6, max_boxes=23):
    """
    Seção 3.4 do artigo: ordena as propostas refinadas por pontuação decrescente e elimina
    caixas redundantes cuja sobreposição (IoU) com uma caixa já aceita ultrapasse beta.
    """
    sorted_boxes = sorted(refined_boxes, reverse=True)
    final_boxes = []

    for sc, bx in sorted_boxes:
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
            if len(final_boxes) >= max_boxes:
                break

    return final_boxes