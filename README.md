# Mapy głębi: NDE vs SGBM

Projekt na zajęcia z map głębi (AGH, dr inż. Jakub Kolecki). Porównujemy dwa sposoby otrzymania mapy głębi i chmury punktów dla zdjęć pomieszczenia (`students_room`):

* **NDE (Neural Depth Estimation)**: mapa głębi z **jednego** (lewego) zdjęcia, liczona siecią neuronową (UniDepth V2, Depth Anything V2 i opcjonalnie Depth Pro oraz Metric3D),
* **SGBM (Semi-Global Block Matching)**: mapa paralaks z **pary stereo**, przeliczona na głębię wzorem `d = f · B / p`.

Obie metody porównujemy z mapami głębi i chmurą punktów **ground truth** (skaner laserowy).

```
 NDE WORKFLOW                                   SGBM WORKFLOW
 NDE MODEL ─┐                                   LEFT + RIGHT IMAGE
 LEFT IMAGE ┴─> PREDICTION ─> DEPTH MAP                │
                                  │                  SGBM ─> PARALAX MAP
         STEREO CAMERA PARAMETERS ┼───────────────────────────┤
                                  ▼                           ▼
                          PC COMPUTATION               PC COMPUTATION
                                  ▼                           ▼
                             POINT CLOUD                 POINT CLOUD
```

## Zrealizowane kamienie milowe

| Kamień milowy | Gdzie |
|---|---|
| 1. MDE modelem UniDepth | `01_nde_depth_maps.ipynb` |
| 2. MDE innymi modelami (Depth Anything V2, opcjonalnie Depth Pro i Metric3D) | `01_nde_depth_maps.ipynb` |
| 3. Głębia metodą SGBM (OpenCV) | `02_sgbm_depth_maps.ipynb` |
| 4. Liniowa korekcja MDE przez SGBM | `03_evaluation_depth_maps.ipynb` |
| 5. Fuzja map głębi metodą TSDF | `05_tsdf_fusion.ipynb` |
| A1. Obliczenie chmur punktów | `04_point_clouds.ipynb` |
| A2. Transformacja chmur do układu ground truth | `04_point_clouds.ipynb` |
| A3. Ewaluacja chmur punktów (C2C) | `04_point_clouds.ipynb`, `05_tsdf_fusion.ipynb` |
| B. Ewaluacja map głębi (MAE, RMSE, AbsRel, δ, ECDF…) | `03_evaluation_depth_maps.ipynb` |

Dodatkowo: wpływ parametrów SGBM (pokrycie vs dokładność), błąd w funkcji odległości, porównanie metod na wspólnych pikselach i czasy obliczeń.

## Struktura repozytorium

```
├── config.py                  # WSZYSTKIE ścieżki i parametry
├── config_local.py            # (tworzysz sam, nie jest commitowany) twoje lokalne ścieżki
├── requirements.txt
├── src/depthlib/              # wspólny kod używany przez notebooki
│   ├── io_utils.py            # zdjęcia, YAML kamery, pozy, mapy GT, zapis PLY
│   ├── geometry.py            # głębia -> punkty 3D, SE(3), kwaterniony, woksele
│   ├── nde_models.py          # sieci ONNX: UniDepth, Depth Anything, Depth Pro, Metric3D
│   ├── stereo_sgbm.py         # SGBM, paralaksa -> głębia, macierz Q
│   ├── metrics.py             # metryki, ECDF, liniowa korekcja
│   └── viz.py                 # wspólne kolory i wykresy
├── notebooks/
│   ├── 00_data_check.ipynb            # sprawdzenie danych (uruchom najpierw!)
│   ├── 01_nde_depth_maps.ipynb        # workflow NDE
│   ├── 02_sgbm_depth_maps.ipynb       # workflow SGBM
│   ├── 03_evaluation_depth_maps.ipynb # ewaluacja + korekcja liniowa
│   ├── 04_point_clouds.ipynb          # chmury punktów + C2C
│   └── 05_tsdf_fusion.ipynb           # fuzja TSDF (dodatkowo)
├── data/                      # dane (NIE są w repo, patrz niżej)
└── outputs/                   # wyniki; w repo tylko figures/ i tables/
```

## Instalacja

Zalecany jest **Python 3.12**, bo `open3d==0.19.0` nie ma wersji dla Pythona 3.13, a w open3d 0.20 TSDF potrafi zwracać pustą siatkę.

**Windows (PowerShell):**
```powershell
git clone <adres-repozytorium>
cd <nazwa-repozytorium>
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone <adres-repozytorium>
cd <nazwa-repozytorium>
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dane

1. Rozpakuj archiwum od prowadzącego (`20261121_ADP_depth_map_dataset.zip`). Jeśli Eksplorator Windows zgłasza „odmowę dostępu”, użyj 7-Zip.
2. Pobierz z [RODBUK AGH](https://agh.rodbuk.pl/dataset.xhtml?persistentId=doi:10.58032/AGH/TOGSQD):
   * `01_students_room/08_ground_truth_depth_maps` (wszystkie pliki zip, rozpakować),
   * `01_students_room/05_ground_truth_point_cloud/ground_truth_point_cloud.las`.
3. Ułóż dane tak (albo zostaw je gdzie są i ustaw ścieżki w `config_local.py`):
```
data/
├── 01_dataset/
│   ├── 01_images/<sesja>/left_*.png, right_*.png
│   ├── 02_transformations_to_ground_truth/
│   └── 03_camera_data_for_stereorectified_images.yaml
├── 02_neural_models/{uni_depth, depth_anything, depth_pro, metric_3d}/*.onnx
└── 04_ground_truth/
    ├── depth_maps/...                     # rozpakowane mapy GT
    └── ground_truth_point_cloud.las
```

**Własne ścieżki:** utwórz w głównym folderze plik `config_local.py` (Git go ignoruje):
```python
from pathlib import Path
DATA_ROOT = Path(r"D:\dydaktyka\PADP_2026\datasets\20261121_ADP_depth_map_dataset")
GT_DEPTH_DIR = Path(r"D:\dydaktyka\PADP_2026\ground_truth\depth_maps")
GT_POINT_CLOUD = Path(r"D:\dydaktyka\PADP_2026\ground_truth\ground_truth_point_cloud.las")
FRAME_STEP = 5   # np. co 5. zdjęcie, żeby było szybciej na CPU
```

## Uruchomienie

```bash
jupyter lab
```
Notebooki uruchamiaj **po kolei** (każdy korzysta z wyników poprzedniego):

| Notebook | Co robi | Wyniki |
|---|---|---|
| `00_data_check` | sprawdza ścieżki, parametry kamery, pozy, mapy GT, modele | - |
| `01_nde_depth_maps` | mapy głębi z sieci z `ENABLED_MODELS` | `outputs/depth_maps/<model>/` |
| `02_sgbm_depth_maps` | paralaksa i głębia SGBM, analiza parametrów | `outputs/depth_maps/sgbm/`, `outputs/disparity/` |
| `03_evaluation_depth_maps` | metryki, ECDF, korekcja liniowa NDE przez SGBM | `outputs/tables/`, `outputs/figures/`, `outputs/depth_maps/<model>_corrected/` |
| `04_point_clouds` | chmury PLY w układzie kamery i GT, C2C do chmury GT | `outputs/point_clouds/` |
| `05_tsdf_fusion` | siatki TSDF z wielu map głębi, C2C | `outputs/meshes/` |

Chmury `.ply` i siatki otwierają się w **CloudCompare**. Pliki `*_c2c.ply` mają pole skalarne `c2c`, które można pokolorować.

Najważniejsze parametry w `config.py`:
* `ENABLED_MODELS`: które sieci uruchamiamy,
* `FRAME_STEP`, `MAX_FRAMES_PER_SESSION`: ile zdjęć przetwarzamy (sieci na CPU są wolne),
* `ROI_ROWS`, `ROI_COLS`: obszar bez czarnych krawędzi po rektyfikacji,
* `SGBM_PARAMS`: parametry SGBM (wartości z `stereo_matching_node` prowadzącego),
* `CAMERA_OVERRIDE`, `POSE_CONVENTION`: ręczne poprawki, jeśli notebook 00 pokaże złe wartości.

## Metodyka (skrót)

* **Głębia → 3D:** `X = (c − cx)/fx · d`, `Y = (r − cy)/fy · d`, `Z = d`. Zamiast środka zdjęcia używamy punktu głównego z kalibracji.
* **Paralaksa → głębia:** `d = f · B / p`, a `cv2.reprojectImageTo3D` z macierzą Q daje identyczny wynik (sprawdzane w notebooku 02).
* **Układ GT:** `X_GT = T_gt_cam · X_cam`. `T_gt_cam` pochodzi z plików w `02_transformations_to_ground_truth`, ewentualnie złożonych z pozami SLAM.
* **Korekcja liniowa:** dla każdego zdjęcia regresja `d_SGBM = slope · d_NDE + intercept` na pikselach z poprawnym SGBM, z odrzucaniem odstających punktów (3·MAD).
* **Metryki:** MAE, RMSE, mediana błędu, bias, AbsRel, SqRel, RMSE_log, SILog, δ<1.25ᵏ, pokrycie oraz ECDF błędu bezwzględnego i względnego.
* **C2C:** odległość każdego punktu chmury do najbliższego punktu chmury GT (KD-drzewo).

## Źródła

* Kod prowadzącego: [kubakolecki/NDE](https://github.com/kubakolecki/NDE), [slam_deep_mapper](https://github.com/kubakolecki/slam_deep_mapper) (preprocessing sieci na branchach), [stereo_matching_node](https://github.com/kubakolecki/stereo_matching_node) (parametry SGBM, macierz Q)
* UniDepth, Depth Anything V2, Depth Pro, Metric3D: oryginalne repozytoria modeli
