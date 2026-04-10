import cv2
import numpy as np
import argparse
import sys
from dataclasses import dataclass, field
from typing import List, Tuple

# ─────────────────────────────────────────────
#  Parâmetros ajustáveis
# ─────────────────────────────────────────────
CONFIG = {
    # Hough Circle Transform
    "dp": 1.2,              # Resolução inversa do acumulador (1.0 = mesma res, maior = mais rápido)
    "min_dist": 150,        # Distância mínima entre centros de bolinhas (pixels)
    "param1": 100,          # Limiar superior do detector Canny (interno)
    "param2": 35,           # Limiar do acumulador — MAIS ALTO = menos falsos positivos
    "min_radius": 50,       # Raio mínimo de bolinha (pixels)
    "max_radius": 150 ,      # Raio máximo de bolinha (pixels)

    # Filtro de região
    "y_ratio": 0.18,        # Ignora objetos acima de 25% da imagem (fundo/teto)

    # Classificação por brilho (0=preto, 255=branco)
    "black_thresh": 85,    # Brilho médio < threshold → bolinha PRETA
    "silver_min": 125,      # Brilho mínimo para PRATA
    "silver_max": 185,      # Brilho máximo para PRATA (acima = parede/reflexo)
    # Textura mínima (desvio padrão)
    "min_std": 6,          # Superfícies lisas (parede/chão) têm std baixo

    # NMS (Non-Maximum Suppression)
    "nms_overlap": 0.4,     # Fração de sobreposição para remover círculo duplicado
                            # MENOR = remove mais agressivamente círculos próximos

    # Margem interna do círculo para amostragem de cor (pixels)   
    "sample_margin": 15,
}


# ─────────────────────────────────────────────
#  Estrutura de resultado
# ─────────────────────────────────────────────
@dataclass
class Bolinha:
    tipo: str          # "preta" ou "prata"
    x: int             # centro X (pixels)
    y: int             # centro Y (pixels)
    raio: int          # raio (pixels)
    brilho: float      # brilho médio interno (0-255)

    def __str__(self):
        return f"{self.tipo.upper():5s} | centro=({self.x:4d},{self.y:4d}) | raio={self.raio:3d}px | brilho={self.brilho:.1f}"


@dataclass
class Resultado:
    pretas: List[Bolinha] = field(default_factory=list)
    pratas: List[Bolinha] = field(default_factory=list)

    @property
    def total(self):
        return len(self.pretas) + len(self.pratas)

    def imprimir(self):
        print("=" * 55)
        print(f"  BOLINHAS DETECTADAS: {self.total} total")
        print(f"  Pretas: {len(self.pretas)}   |   Pratas: {len(self.pratas)}")
        print("=" * 55)
        for b in self.pretas:
            print(f"  {b}")
        for b in self.pratas:
            print(f"  {b}")
        print("=" * 55)


# ─────────────────────────────────────────────
#  Funções principais
# ─────────────────────────────────────────────
def nms_circulos(candidatos: list, overlap_frac: float) -> list:
    """
    Agrupa todos os círculos próximos e retorna apenas UM por grupo
    (o de maior raio). Assim nunca aparecem múltiplos círculos na
    mesma bolinha, independente do tamanho deles.
    """
    if not candidatos:
        return []

    # Ordena do maior para o menor raio
    candidatos = sorted(candidatos, key=lambda c: -c[2])

    usado = [False] * len(candidatos)
    mantidos = []

    for i, c in enumerate(candidatos):
        if usado[i]:
            continue
        x1, y1, r1 = c[:3]
        # Marca como usado todos os círculos cujo CENTRO está dentro
        # do raio do círculo atual — garante 1 detecção por bolinha
        for j in range(i + 1, len(candidatos)):
            if usado[j]:
                continue
            x2, y2, r2 = candidatos[j][:3]
            dist = np.hypot(x1 - x2, y1 - y2)
            if dist < r1 * 1.2:
                usado[j] = True
        mantidos.append(c)
        usado[i] = True

    return mantidos


def preprocessar(frame: np.ndarray) -> np.ndarray:
    """Converte para cinza e aplica equalização + blur."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalizado = clahe.apply(gray)
    borrado = cv2.GaussianBlur(equalizado, (9, 9), 2)
    return borrado, gray


def detectar_bolinhas(frame: np.ndarray, cfg: dict = CONFIG) -> Resultado:
    """
    Detecta bolinhas pretas e prateadas em um frame BGR.

    Args:
        frame: imagem BGR (numpy array)
        cfg:   dicionário de configuração (veja CONFIG no topo)

    Returns:
        Resultado com listas de bolinhas pretas e pratas
    """
    h, w = frame.shape[:2]
    borrado, gray = preprocessar(frame)

    # ── 1. Detectar círculos ──────────────────────────────────
    circulos = cv2.HoughCircles(
        borrado,
        cv2.HOUGH_GRADIENT,
        dp=cfg["dp"],
        minDist=cfg["min_dist"],
        param1=cfg["param1"],
        param2=cfg["param2"],
        minRadius=cfg["min_radius"],
        maxRadius=cfg["max_radius"],
    )

    candidatos = []

    if circulos is not None:
        for c in circulos[0]:
            x, y, r = int(c[0]), int(c[1]), int(c[2])

            # ── 2. Filtro espacial (metade inferior) ──────────
            if y < h * cfg["y_ratio"]:
                continue

            # ── 3. Verificar limites da imagem ────────────────
            margem = cfg["sample_margin"]
            if x - r < 5 or y - r < 5 or x + r > w - 5 or y + r > h - 5:
                continue

            # ── 4. Amostrar brilho e textura internos ─────────
            mascara = np.zeros(gray.shape, dtype=np.uint8)
            raio_interno = max(r - margem, 10)
            cv2.circle(mascara, (x, y), raio_interno, 255, -1)

            media, desvio = cv2.meanStdDev(gray, mask=mascara)
            brilho = float(media[0][0])
            textura = float(desvio[0][0])

            # ── 5. Filtro de textura (elimina paredes lisas) ───
            if textura < cfg["min_std"]:
                continue

            # ── 6. Classificação por brilho ───────────────────
            eh_preta = brilho < cfg["black_thresh"]
            eh_prata = cfg["silver_min"] <= brilho <= cfg["silver_max"]

            if not (eh_preta or eh_prata):
                continue

            candidatos.append((x, y, r, brilho, textura))

    # ── 7. Non-Maximum Suppression ───────────────────────────
    candidatos.sort(key=lambda c: -c[2])  # maior raio primeiro
    mantidos = nms_circulos(candidatos, cfg["nms_overlap"])

    # ── 8. Montar resultado ───────────────────────────────────
    resultado = Resultado()
    for x, y, r, brilho, _ in mantidos:
        tipo = "preta" if brilho < cfg["black_thresh"] else "prata"
        bolinha = Bolinha(tipo=tipo, x=x, y=y, raio=r, brilho=round(brilho, 1))
        if tipo == "preta":
            resultado.pretas.append(bolinha)
        else:
            resultado.pratas.append(bolinha)

    return resultado


def desenhar_resultado(frame: np.ndarray, resultado: Resultado) -> np.ndarray:
    """Desenha os círculos e rótulos sobre o frame."""
    vis = frame.copy()

    for b in resultado.pretas:
        cv2.circle(vis, (b.x, b.y), b.raio, (0, 0, 220), 4)
        cv2.circle(vis, (b.x, b.y), 5, (0, 0, 220), -1)
        cv2.putText(
            vis, "PRETA",
            (b.x - 55, b.y - b.raio - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 220), 3,
        )

    for b in resultado.pratas:
        cv2.circle(vis, (b.x, b.y), b.raio, (0, 220, 220), 4)
        cv2.circle(vis, (b.x, b.y), 5, (0, 220, 220), -1)
        cv2.putText(
            vis, "PRATA",
            (b.x - 55, b.y - b.raio - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 220, 220), 3,
        )

    # Contador no canto superior esquerdo
    texto = f"Pretas: {len(resultado.pretas)}  Pratas: {len(resultado.pratas)}"
    cv2.rectangle(vis, (10, 10), (420, 60), (0, 0, 0), -1)
    cv2.putText(vis, texto, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    return vis


# ─────────────────────────────────────────────
#  Modos de uso
# ─────────────────────────────────────────────
def modo_imagem(caminho: str, salvar: str = None):
    """Processa uma imagem estática e exibe/salva o resultado."""
    frame = cv2.imread(caminho)
    if frame is None:
        print(f"[ERRO] Não foi possível abrir: {caminho}")
        sys.exit(1)

    resultado = detectar_bolinhas(frame)
    resultado.imprimir()

    vis = desenhar_resultado(frame, resultado)

    if salvar:
        cv2.imwrite(salvar, vis)
        print(f"[OK] Resultado salvo em: {salvar}")
    else:
        # Redimensiona para exibição se a imagem for muito grande
        max_dim = 1000
        h, w = vis.shape[:2]
        if max(h, w) > max_dim:
            escala = max_dim / max(h, w)
            vis_display = cv2.resize(vis, (int(w * escala), int(h * escala)))
        else:
            vis_display = vis
        cv2.imshow("Detecção de Bolinhas", vis_display)
        print("[INFO] Pressione qualquer tecla para fechar.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return resultado


def modo_camera(cam_id: int = 0, salvar: str = None):
    """
    Captura contínua da câmera com detecção em tempo real.
    Teclas:
        Q / ESC → sair
        S       → salvar frame atual
        ESPAÇO  → pausar/retomar
    """
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        print(f"[ERRO] Não foi possível abrir câmera {cam_id}")
        sys.exit(1)

    # Configurar resolução (ajuste conforme seu hardware)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"[INFO] Câmera {cam_id} aberta. Q/ESC=sair | S=salvar | ESPAÇO=pausar")

    pausado = False
    frame_count = 0

    while True:
        if not pausado:
            ret, frame = cap.read()
            if not ret:
                print("[ERRO] Falha ao capturar frame.")
                break

            resultado = detectar_bolinhas(frame)
            vis = desenhar_resultado(frame, resultado)

            # Frequência de print no terminal (a cada 30 frames)
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"\n[Frame {frame_count}]")
                resultado.imprimir()

        cv2.imshow("Detecção de Bolinhas - Camera", vis)
        tecla = cv2.waitKey(1) & 0xFF

        if tecla in (ord("q"), 27):  # Q ou ESC
            breaks
        elif tecla == ord("s"):
            nome = f"captura_{frame_count}.jpg"
            cv2.imwrite(nome, vis)
            print(f"[OK] Frame salvo: {nome}")
        elif tecla == ord(" "):
            pausado = not pausado
            print("[INFO] " + ("Pausado." if pausado else "Retomando."))

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  Exemplo de uso programático (importar módulo)
# ─────────────────────────────────────────────
def exemplo_programatico():
    """
    Como usar este módulo dentro de outro script:

        from detectar_bolinhas import detectar_bolinhas, Resultado
        import cv2

        frame = cv2.imread("campo.jpg")
        resultado = detectar_bolinhas(frame)

        print(f"Pretas: {len(resultado.pretas)}")
        print(f"Pratas: {len(resultado.pratas)}")

        for b in resultado.pretas + resultado.pratas:
            print(b)
    """
    pass


# ─────────────────────────────────────────────
#  Ponto de entrada CLI
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Detector de bolinhas pretas e prateadas - OBR"
    )
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--imagem", "-i", metavar="ARQUIVO",
                       help="Caminho para imagem estática (jpg, png...)")
    grupo.add_argument("--camera", "-c", action="store_true",
                       help="Usar câmera ao vivo")

    parser.add_argument("--cam-id", type=int, default=0,
                        help="Índice da câmera (padrão: 0)")
    parser.add_argument("--salvar", "-s", metavar="ARQUIVO",
                        help="Salvar imagem com resultado anotado")

    # Parâmetros ajustáveis via linha de comando
    parser.add_argument("--param2", type=int, default=CONFIG["param2"],
                        help=f"Sensibilidade Hough (padrão: {CONFIG['param2']}). "
                             "Menor = mais sensível (mais falsos +). Maior = mais estrito.")
    parser.add_argument("--black-thresh", type=int, default=CONFIG["black_thresh"],
                        help=f"Limiar de brilho para bolinha preta (padrão: {CONFIG['black_thresh']})")
    parser.add_argument("--min-radius", type=int, default=CONFIG["min_radius"],
                        help=f"Raio mínimo em pixels (padrão: {CONFIG['min_radius']})")
    parser.add_argument("--max-radius", type=int, default=CONFIG["max_radius"],
                        help=f"Raio máximo em pixels (padrão: {CONFIG['max_radius']})")

    args = parser.parse_args()

    # Aplicar overrides de CLI
    CONFIG["param2"] = args.param2
    CONFIG["black_thresh"] = args.black_thresh
    CONFIG["min_radius"] = args.min_radius
    CONFIG["max_radius"] = args.max_radius

    if args.imagem:
        modo_imagem(args.imagem, salvar=args.salvar)
    else:
        modo_camera(cam_id=args.cam_id, salvar=args.salvar)
