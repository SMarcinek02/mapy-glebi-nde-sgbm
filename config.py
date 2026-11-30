"""
Konfiguracja projektu - JEDYNE miejsce, w którym ustawiamy ścieżki i parametry.

Każda osoba może nadpisać ustawienia lokalnie tworząc plik `config_local.py`
(jest w .gitignore, więc nie trafi na repozytorium), np.:

    from pathlib import Path
    DATA_ROOT = Path(r"D:\\dydaktyka\\PADP_2026\\datasets\\20261121_ADP_depth_map_dataset")
    GT_DEPTH_DIR = Path(r"D:\\dydaktyka\\PADP_2026\\ground_truth\\depth_maps")
    GT_POINT_CLOUD = Path(r"D:\\dydaktyka\\PADP_2026\\ground_truth\\ground_truth_point_cloud.las")

Dzięki temu nikt nie nadpisuje ścieżek innych osób przy `git pull`.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# ŚCIEŻKI
# ----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent

# Rozpakowany folder od prowadzącego (ten z 01_dataset, 02_neural_models, 03_docs)
DATA_ROOT = REPO_ROOT / "data"

# Dane z RODBUK (ground truth) - pobierane osobno:
#   01_students_room/08_ground_truth_depth_maps        -> rozpakować do GT_DEPTH_DIR
#   01_students_room/05_ground_truth_point_cloud/...las -> GT_POINT_CLOUD
#   (domyślnie: DATA_ROOT / 04_ground_truth, liczone po wczytaniu config_local.py)
GT_DEPTH_DIR = None
GT_POINT_CLOUD = None

# Wyniki (mapy głębi, chmury punktów, wykresy) - nie commitujemy dużych plików
OUTPUT_DIR = REPO_ROOT / "outputs"

# ----------------------------------------------------------------------------
# WYBÓR DANYCH
# ----------------------------------------------------------------------------
# None = wszystkie sesje z 01_images, albo lista nazw np. ["2026_04_07-14_05_46"]
SESSIONS = None
# co ile zdjęć bierzemy (1 = każde). Na CPU sieci są wolne - na start warto dać 5-10.
FRAME_STEP = 1
# maksymalna liczba zdjęć na sesję (None = bez limitu)
MAX_FRAMES_PER_SESSION = None

# ----------------------------------------------------------------------------
# PARAMETRY GEOMETRII
# ----------------------------------------------------------------------------
# ROI - obszar zdjęcia bez czarnych krawędzi po rektyfikacji (wartości od prowadzącego)
ROI_ROWS = (34, 918)
ROI_COLS = (88, 1270)

# zakres głębi uznawany za poprawny [m]
MIN_DEPTH = 0.3
MAX_DEPTH = 10.0

# Ręczne nadpisanie parametrów kamery, jeśli automatyczny odczyt YAML zawiedzie.
# Zostaw None, żeby użyć wartości z pliku YAML.
CAMERA_OVERRIDE = {
    "fx": None, "fy": None, "cx": None, "cy": None,
    "cx_right": None, "baseline": None,  # baseline w METRACH
}

# Jak interpretować pozy z plików (patrz notebook 00):
#   "camera_to_world" - macierz T_w_c przenosi punkty z układu kamery do układu świata (tak jest w ORB-SLAM / stereo_matching_node)
#   "world_to_camera" - odwrotnie
POSE_CONVENTION = "camera_to_world"

# ----------------------------------------------------------------------------
# SIECI NEURONOWE (NDE / MDE)
# ----------------------------------------------------------------------------
# Ścieżki są względne do DATA_ROOT / "02_neural_models"
MODELS = {
    "unidepth": {
        "type": "unidepth",
        "file": "uni_depth/unidepthv2.onnx",
        "label": "UniDepth V2",
    },
    "depth_anything_vitl_indoor": {
        "type": "depth_anything",
        "file": "depth_anything/depth_anything_v2_vitl_indoor_dynamic.onnx",
        "label": "Depth Anything V2 ViT-L indoor",
    },
    "depth_anything_vits_indoor": {
        "type": "depth_anything",
        "file": "depth_anything/depth_anything_v2_vits_indoor_dynamic.onnx",
        "label": "Depth Anything V2 ViT-S indoor",
    },
    "depth_pro": {
        "type": "depth_pro",
        "file": "depth_pro/model_fp16.onnx",
        "label": "Depth Pro (fp16)",
    },
    "metric3d_convnext_large": {
        "type": "metric3d",
        "file": "metric_3d/metric3d_convnext_large.onnx",
        "label": "Metric3D ConvNeXt-L",
    },
}

# Które modele uruchamiamy w notebooku 01 (minimum wymagane: 2 sieci)
ENABLED_MODELS = ["unidepth", "depth_anything_vitl_indoor"]

# "CPUExecutionProvider" albo np. ["CUDAExecutionProvider", "CPUExecutionProvider"] (wymaga onnxruntime-gpu)
ONNX_PROVIDERS = ["CPUExecutionProvider"]

# ----------------------------------------------------------------------------
# SGBM (wartości wyjściowe z repozytorium stereo_matching_node prowadzącego)
# ----------------------------------------------------------------------------
SGBM_BLOCK_SIZE = 3
SGBM_PARAMS = {
    "minDisparity": 0,
    "numDisparities": 192,          # musi być podzielne przez 16
    "blockSize": SGBM_BLOCK_SIZE,
    "P1": 8 * 1 * SGBM_BLOCK_SIZE ** 2,
    "P2": 2 * 32 * 1 * SGBM_BLOCK_SIZE ** 2,
    "disp12MaxDiff": 0,
    "preFilterCap": 31,
    "uniquenessRatio": 30,
    "speckleWindowSize": 150,
    "speckleRange": 1,
    "mode": "HH",                   # "SGBM", "HH", "SGBM_3WAY", "HH4"
}

# ----------------------------------------------------------------------------
# EWALUACJA
# ----------------------------------------------------------------------------
# maksymalna liczba pikseli (losowanych) z jednego zdjęcia do wykresów ECDF
ECDF_SAMPLES_PER_FRAME = 50_000
# zakres osi X na wykresach ECDF [m]
ECDF_MAX_ERROR = 0.5

# chmury punktów: rozmiar woksela przy łączeniu / zapisie [m]
PC_VOXEL_SIZE = 0.01
# co ile pikseli bierzemy punkt do chmury (1 = wszystkie)
PC_PIXEL_STEP = 2

# ----------------------------------------------------------------------------
# lokalne nadpisania (plik nie jest commitowany)
# ----------------------------------------------------------------------------
import importlib.util as _ilu

# config_local.py ładujemy po ścieżce (obok config.py), niezależnie od sys.path / cwd
_local = REPO_ROOT / "config_local.py"
if _local.is_file():
    _spec = _ilu.spec_from_file_location("config_local", _local)
    _mod = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    globals().update({k: v for k, v in vars(_mod).items() if not k.startswith("_")})

DATA_ROOT = Path(DATA_ROOT)
OUTPUT_DIR = Path(OUTPUT_DIR)
if GT_DEPTH_DIR is None:
    GT_DEPTH_DIR = DATA_ROOT / "04_ground_truth" / "depth_maps"
if GT_POINT_CLOUD is None:
    GT_POINT_CLOUD = DATA_ROOT / "04_ground_truth" / "ground_truth_point_cloud.las"

# ścieżki pochodne (liczone po ewentualnym nadpisaniu DATA_ROOT).
# Foldery szukamy po prefiksie numeru ("01...", "02..."), bo nazwy bywają różne
# (np. "01" albo "01_dataset").
def _find_dir(parent: Path, prefix: str, default: str) -> Path:
    parent = Path(parent)
    if parent.is_dir():
        for p in sorted(parent.iterdir()):
            if p.is_dir() and p.name.startswith(prefix):
                return p
    return parent / default


def _find_camera_file(parent: Path):
    parent = Path(parent)
    if not parent.is_dir():
        return None
    for ext in ("*.yaml", "*.yml"):
        found = sorted(parent.glob(ext))
        if found:
            return found[0]
    return None


DATASET_DIR = _find_dir(DATA_ROOT, "01", "01_dataset")
IMAGES_DIR = _find_dir(DATASET_DIR, "01", "01_images")
TRANSFORMS_DIR = _find_dir(DATASET_DIR, "02", "02_transformations_to_ground_truth")
MODELS_DIR = _find_dir(DATA_ROOT, "02", "02_neural_models")
try:
    CAMERA_FILE  # noqa: B018  (może być ustawione w config_local.py)
except NameError:
    CAMERA_FILE = _find_camera_file(DATASET_DIR)
DEPTH_OUT_DIR = Path(OUTPUT_DIR) / "depth_maps"
PC_OUT_DIR = Path(OUTPUT_DIR) / "point_clouds"
FIG_OUT_DIR = Path(OUTPUT_DIR) / "figures"
TABLE_OUT_DIR = Path(OUTPUT_DIR) / "tables"
