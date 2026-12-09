# Edge Boxes — Implementação em Python

Implementação do algoritmo **Edge Boxes** (*Zitnick & Dollár, ECCV 2014*) para geração de propostas de objetos (*bounding boxes*) a partir de bordas.

**Autores:** Vitor Kenji Zoppo Yamada (2449170) e Adryan Castro Feres (2469723)  
**Disciplina:** IF69D / OPEET014 — Processamento Digital de Imagens (UTFPR — Campus Curitiba)

---

## 1. Pré-requisitos

- **Python 3.10+**
- Bibliotecas listadas em `requirements.txt`:
  - `opencv-contrib-python` *(obrigatório usar a versão **contrib**, pois o detector Structured Edge utiliza o módulo `cv2.ximgproc`)*
  - `numpy`

---

## 2. Instalação

A partir da pasta `edge-boxes/` (onde está este `README.md`), recomenda-se criar um ambiente virtual e instalar as dependências:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

> **Atenção:** caso você já tenha o `opencv-python` (sem `contrib`) instalado no ambiente, remova-o antes com `pip uninstall opencv-python` para evitar conflito com `opencv-contrib-python`.

---

## 3. Como executar

O script `main.py` espera ser executado a partir da subpasta interna `edge-boxes/` (onde está o modelo pré-treinado `model.yml.gz`):

```bash
cd edge-boxes
python3 main.py
```

Ao executar:
1. O terminal exibirá o ranking das 10 caixas de maior pontuação.
2. Uma janela gráfica do OpenCV abrirá mostrando o painel comparativo com todas as etapas (original, mapa de bordas, grupos de bordas, propostas finais após NMS e visualização de pesos $w_b$ em uma caixa de amostra). Pressione qualquer tecla para fechar a janela.
3. As imagens geradas serão salvas automaticamente na pasta `edge-boxes/edge_boxes_output/`.

---

## 4. Como testar outras imagens e parâmetros

- **Trocar a imagem de entrada:** abra `edge-boxes/main.py` e altere o caminho na linha 14 para qualquer imagem da pasta `images/`, por exemplo:
  ```python
  img = cv2.imread("../images/blackdog.jpg")
  # Outras opções: ../images/balloons3.jpg, ../images/car.jpg, ../images/balloons.jpg, etc.
  ```
- **Principais parâmetros configuráveis em `edge-boxes/main.py`:**
  - `N_boxes` (padrão `23`): número máximo de propostas finais retornadas após NMS.
  - `alpha` (padrão `0.65`): passo de sobreposição na busca em janela deslizante.
  - `beta` (padrão `0.6`): limiar de IoU utilizado na Supressão Não-Máxima (NMS).
  - `min_area` (padrão `2000.0`): área mínima (em pixels) das caixas candidatas.
  - `max_ar` (padrão `3.0`): razão de aspecto máxima das caixas candidatas.

---

## 5. Estrutura do projeto

```text
edge-boxes/
├── README.md                    # Instruções de instalação e uso
├── requirements.txt             # Dependências Python
├── images/                      # Imagens de teste
├── comentado/                   # Versão comentada dos módulos para estudo
└── edge-boxes/                  # Código principal
    ├── main.py                  # Ponto de entrada e pipeline completo
    ├── edge_detection.py        # Etapa 1: Structured Edge Detection + NMS
    ├── edge_grouping.py         # Etapas 2 e 3: Agrupamento de bordas e grafo de afinidades
    ├── box_scoring.py           # Etapa 5: Estruturas rápidas (L_r, K_r, L_c, K_c), imagens integrais, Dijkstra e pontuação
    ├── proposal_search.py       # Etapas 4 e 6: Janela deslizante, refinamento e NMS
    ├── visualization.py         # Renderização das etapas e exportação dos painéis
    ├── model.yml.gz             # Modelo pré-treinado do Structured Edge Detector
    └── edge_boxes_output/       # Imagens geradas pela execução
```
