"""
Wczytywanie danych: zdjęcia stereo, pozy, transformacje do ground truth,
parametry kamery (YAML), mapy głębi GT, zapis/odczyt map głębi i chmur punktów.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import yaml

from .geometry import quat_to_rotation, make_se3

# left_1775563549_191486372.png  ->  sec=1775563549, nsec=191486372
_TS_RE = re.compile(r"(\d{9,11})_(\d{9})(?!\d)")
_TS_FLOAT_RE = re.compile(r"(\d{9,11})\.(\d{1,9})(?!\d)")


# ============================================================================
# znaczniki czasu / klucze klatek
# ============================================================================
def timestamp_key(sec: int, nsec: int) -> str:
    """Wspólny klucz klatki: '<sec>_<nsec 9 cyfr>' (bez zer wiodących w sec)."""
    return f"{int(sec)}_{int(nsec):09d}"


def key_from_filename(name: str) -> Optional[str]:
    stem = Path(name).stem
    m = _TS_RE.search(stem)
    if m:
        return timestamp_key(int(m.group(1)), int(m.group(2)))
    m = _TS_FLOAT_RE.search(stem)  # np. 1775563549.191486 (sekundy z ułamkiem)
    if m:
        return timestamp_key(int(m.group(1)), int(m.group(2).ljust(9, "0")))
    return None


def key_to_seconds(key: str) -> float:
    sec, nsec = key.split("_")
    return int(sec) + int(nsec) * 1e-9


# ============================================================================
# zdjęcia
# ============================================================================
@dataclass
class Frame:
    session: str
    key: str
    left_path: Path
    right_path: Optional[Path]

    @property
    def name(self) -> str:
        return f"{self.session}/{self.key}"


def list_sessions(images_dir: Path, sessions: Optional[List[str]] = None) -> List[str]:
    images_dir = Path(images_dir)
    all_sessions = sorted(p.name for p in images_dir.iterdir() if p.is_dir())
    if sessions is None:
        return all_sessions
    missing = set(sessions) - set(all_sessions)
    if missing:
        raise FileNotFoundError(f"Brak sesji {missing} w {images_dir}")
    return list(sessions)


def list_frames(images_dir: Path, session: str, step: int = 1,
                max_frames: Optional[int] = None) -> List[Frame]:
    """Zwraca listę klatek (lewe zdjęcie + pasujące prawe) dla jednej sesji."""
    folder = Path(images_dir) / session
    lefts = sorted(folder.glob("left_*.png"))
    rights = {key_from_filename(p.name): p for p in folder.glob("right_*.png")}
    frames = []
    for lp in lefts:
        key = key_from_filename(lp.name)
        frames.append(Frame(session, key, lp, rights.get(key)))
    frames = frames[::max(1, int(step))]
    if max_frames is not None:
        frames = frames[:max_frames]
    return frames


def list_all_frames(cfg) -> List[Frame]:
    frames = []
    for s in list_sessions(cfg.IMAGES_DIR, cfg.SESSIONS):
        frames += list_frames(cfg.IMAGES_DIR, s, cfg.FRAME_STEP, cfg.MAX_FRAMES_PER_SESSION)
    return frames


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:  # np. 16-bit
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def gray_to_rgb(gray: np.ndarray) -> np.ndarray:
    """Sieci oczekują 3 kanałów - powielamy kanał szarości (jak w skrypcie prowadzącego)."""
    if gray.ndim == 2:
        return np.stack((gray, gray, gray), axis=-1)
    return gray


# ============================================================================
# parametry kamery (YAML)
# ============================================================================
@dataclass
class CameraParams:
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: Optional[float] = None   # [m]
    cx_right: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    raw: Dict = field(default_factory=dict, repr=False)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    def summary(self) -> str:
        b = f"{self.baseline:.5f} m" if self.baseline is not None else "BRAK"
        return (f"fx={self.fx:.3f} fy={self.fy:.3f} cx={self.cx:.3f} cy={self.cy:.3f} "
                f"cx_right={self.cx_right} baseline={b} size={self.width}x{self.height}")


def _opencv_matrix_constructor(loader, node):
    m = loader.construct_mapping(node, deep=True)
    return np.array(m["data"], dtype=np.float64).reshape(int(m["rows"]), int(m["cols"]))


def _read_yaml_any(path: Path) -> dict:
    """Czyta YAML w stylu OpenCV (%YAML:1.0, !!opencv-matrix) albo zwykły YAML."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"^%YAML[: ]1\.0\s*$", "", text, flags=re.M)
    text = text.replace("!!opencv-matrix", "!opencv-matrix")

    class _Loader(yaml.SafeLoader):
        pass

    _Loader.add_constructor("!opencv-matrix", _opencv_matrix_constructor)
    _Loader.add_constructor(None, lambda loader, node: loader.construct_mapping(node)
                            if isinstance(node, yaml.MappingNode) else loader.construct_scalar(node))
    data = yaml.load(text, Loader=_Loader)
    return data or {}


def _flatten(d, prefix="") -> Dict[str, object]:
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and not ("data" in v and "rows" in v):
                out.update(_flatten(v, key))
            elif isinstance(v, dict):
                out[key] = np.array(v["data"], dtype=np.float64).reshape(int(v["rows"]), int(v["cols"]))
            else:
                out[key] = v
    return out


def _lookup(flat: Dict[str, object], candidates: List[str]):
    """Szuka pierwszego klucza (bez rozróżniania wielkości liter), którego końcówka pasuje."""
    lower = {k.lower(): v for k, v in flat.items()}
    for c in candidates:
        c = c.lower()
        for k, v in lower.items():
            if k == c or k.endswith("." + c) or k.endswith("/" + c):
                return v
    return None


def _as_matrix(v, shape=None):
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float64)
    if shape is not None:
        if a.size != np.prod(shape):
            return None
        a = a.reshape(shape)
    return a


def load_camera_params(path: Path, override: Optional[dict] = None) -> CameraParams:
    """
    Próbuje odczytać fx, fy, cx, cy, baseline z różnych popularnych formatów:
    ORB-SLAM3 (Camera1.fx, Stereo.b / Stereo.T_c1_c2), ORB-SLAM2 (Camera.fx, Camera.bf),
    OpenCV stereoRectify (P1, P2, Q), ROS camera_info (K, P).
    Zawsze sprawdź wynik w notebooku 00!
    """
    raw = _read_yaml_any(path)
    flat = _flatten(raw)

    fx = _lookup(flat, ["camera1.fx", "camera.fx", "left.fx", "fx", "fu"])
    fy = _lookup(flat, ["camera1.fy", "camera.fy", "left.fy", "fy", "fv"])
    cx = _lookup(flat, ["camera1.cx", "camera.cx", "left.cx", "cx", "cu"])
    cy = _lookup(flat, ["camera1.cy", "camera.cy", "left.cy", "cy", "cv"])
    cx_r = _lookup(flat, ["camera2.cx", "right.cx", "cx_right", "cx2"])
    baseline = _lookup(flat, ["stereo.b", "baseline", "base", "camera.b", "b"])
    width = _lookup(flat, ["camera.width", "camera1.width", "image_width", "width", "camera.w"])
    height = _lookup(flat, ["camera.height", "camera1.height", "image_height", "height", "camera.h"])

    # macierze projekcji po rektyfikacji (P1/P2) - najbardziej wiarygodne źródło
    P1 = _as_matrix(_lookup(flat, ["P1", "P_left", "projection_matrix_left", "left.P", "P"]), (3, 4))
    P2 = _as_matrix(_lookup(flat, ["P2", "P_right", "projection_matrix_right", "right.P"]), (3, 4))
    K = _as_matrix(_lookup(flat, ["K1", "K_left", "camera_matrix_left", "M1", "left.K", "K", "camera_matrix"]), (3, 3))
    if fx is None and P1 is not None:
        fx, fy, cx, cy = P1[0, 0], P1[1, 1], P1[0, 2], P1[1, 2]
    if fx is None and K is not None:
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if P2 is not None:
        if cx_r is None:
            cx_r = P2[0, 2]
        if baseline is None and abs(P2[0, 3]) > 0:
            baseline = abs(P2[0, 3] / P2[0, 0])

    if baseline is None:
        bf = _lookup(flat, ["camera.bf", "bf"])
        if bf is not None and fx:
            baseline = float(bf) / float(fx)
    if baseline is None:
        T = _as_matrix(_lookup(flat, ["stereo.t_c1_c2", "t_c1_c2", "T_right_left", "T_lr", "T_rl", "T"]))
        if T is not None:
            t = T[:3, 3] if T.shape in [(4, 4), (3, 4)] else T.ravel()[:3]
            baseline = float(np.linalg.norm(t))
    Q = _as_matrix(_lookup(flat, ["Q"]), (4, 4))
    if baseline is None and Q is not None and abs(Q[3, 2]) > 0:
        baseline = abs(1.0 / Q[3, 2])

    if baseline is not None:
        baseline = float(baseline)
        if baseline > 5:  # prawdopodobnie milimetry
            print(f"[UWAGA] baseline={baseline} wygląda na milimetry - dzielę przez 1000")
            baseline /= 1000.0

    vals = dict(fx=fx, fy=fy if fy is not None else fx, cx=cx, cy=cy,
                baseline=baseline, cx_right=cx_r)
    if override:
        vals.update({k: v for k, v in override.items() if v is not None})
    if vals["fx"] is None or vals["cx"] is None or vals["cy"] is None:
        raise ValueError(
            f"Nie udało się odczytać fx/cx/cy z {path}. Klucze w pliku: {list(flat.keys())}. "
            "Uzupełnij CAMERA_OVERRIDE w config.py / config_local.py.")
    if vals["cx_right"] is None:
        vals["cx_right"] = vals["cx"]
    return CameraParams(
        fx=float(vals["fx"]), fy=float(vals["fy"]), cx=float(vals["cx"]), cy=float(vals["cy"]),
        baseline=vals["baseline"], cx_right=float(vals["cx_right"]),
        width=int(width) if width is not None else None,
        height=int(height) if height is not None else None, raw=flat)


# ============================================================================
# pozy i transformacje
# ============================================================================
def _read_numeric_table(path: Path):
    """Zwraca (nagłówek lub None, lista wierszy liczb)."""
    header, rows = None, []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            if header is None and re.search(r"[a-zA-Z]", s):
                header = [h.strip().lower() for h in re.split(r"[,\s;]+", s.lstrip("#").strip()) if h.strip()]
            continue
        parts = [p for p in re.split(r"[,\s;]+", s) if p]
        try:
            rows.append([float(p) for p in parts])
        except ValueError:
            if header is None:
                header = [p.lower() for p in parts]
    return header, rows


@dataclass
class PoseTable:
    """Pozy kamery dla wielu klatek: klucz klatki -> macierz 4x4."""
    poses: Dict[str, np.ndarray]
    source: str
    description: str

    def get(self, key: str, max_dt: float = 0.02) -> Optional[np.ndarray]:
        if key in self.poses:
            return self.poses[key]
        # dopasowanie po najbliższym czasie (gdy klucze różnią się zaokrągleniem)
        t = key_to_seconds(key)
        best, best_dt = None, max_dt
        for k, T in self.poses.items():
            dt = abs(key_to_seconds(k) - t)
            if dt < best_dt:
                best, best_dt = T, dt
        return best


def load_transform_file(path: Path):
    """
    Uniwersalny czytnik pliku z transformacją / pozami. Zwraca:
      ("matrix", T 4x4, opis)  - gdy plik zawiera jedną macierz (16 lub 12 liczb),
      ("poses", PoseTable, opis) - gdy plik zawiera pozy dla wielu klatek.
    Obsługiwane formaty pozy w wierszu:
      sec, nsec, x, y, z, qw, qx, qy, qz      (format stereo_image_writer prowadzącego)
      t, x, y, z, qx, qy, qz, qw              (format TUM)
      sec, nsec, r11..r34 (12) / t, r11..r34 / sec, nsec, 16 liczb / t, 16 liczb
    """
    header, rows = _read_numeric_table(path)
    flat = [v for r in rows for v in r]
    if len(rows) <= 4 and len(flat) in (12, 16):
        T = np.eye(4)
        T[: len(flat) // 4, :] = np.array(flat).reshape(-1, 4)
        return "matrix", T, f"pojedyncza macierz {len(flat) // 4}x4"
    if not rows:
        raise ValueError(f"Pusty plik: {path}")

    ncol = len(rows[0])
    poses, desc = {}, ""
    hdr = header or []
    for r in rows:
        if len(r) != ncol:
            continue
        if ncol == 9:  # sec nsec x y z + kwaternion
            key = timestamp_key(r[0], r[1])
            t = r[2:5]
            q = r[5:9]
            if hdr and "qw" in hdr and hdr.index("qw") == 8:  # ... qx qy qz qw
                q = [r[8], r[5], r[6], r[7]]
            poses[key] = make_se3(quat_to_rotation(q, order="wxyz"), t)
            desc = "sec,nsec,x,y,z,quat (" + ("qx,qy,qz,qw" if hdr and hdr[-1] == "qw" else "qw,qx,qy,qz") + ")"
        elif ncol == 8:  # TUM: t x y z qx qy qz qw
            sec = int(r[0]); nsec = int(round((r[0] - sec) * 1e9))
            key = timestamp_key(sec, nsec)
            q = r[4:8]
            order = "xyzw"
            if hdr and "qw" in hdr and hdr.index("qw") == 4:
                order = "wxyz"
            poses[key] = make_se3(quat_to_rotation(q, order=order), r[1:4])
            desc = f"TUM t,x,y,z,quat({order})"
        elif ncol in (13, 14, 17, 18):
            if ncol in (14, 18):
                key = timestamp_key(r[0], r[1]); vals = r[2:]
            else:
                sec = int(r[0]); key = timestamp_key(sec, int(round((r[0] - sec) * 1e9))); vals = r[1:]
            T = np.eye(4)
            T[: len(vals) // 4, :] = np.array(vals).reshape(-1, 4)
            poses[key] = T
            desc = f"znacznik czasu + macierz {len(vals) // 4}x4"
        else:
            raise ValueError(f"Nieznany format pliku {path}: {ncol} kolumn. Nagłówek: {header}")
    return "poses", PoseTable(poses, str(path), desc), desc


def load_per_frame_poses(folder: Path) -> Optional[PoseTable]:
    """Folder z wieloma plikami <sec>_<nsec>.txt, każdy z jedną pozą: x,y,z,qw,qx,qy,qz."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    files = sorted(folder.glob("*.txt"))
    if len(files) < 2:
        return None
    poses = {}
    for f in files:
        key = key_from_filename(f.name)
        if key is None:
            continue
        header, rows = _read_numeric_table(f)
        if not rows or len(rows[0]) != 7:
            return None  # to nie ten format - zostaw obsługę pozostałym wariantom
        x, y, z, qw, qx, qy, qz = rows[0]
        poses[key] = make_se3(quat_to_rotation([qw, qx, qy, qz], order="wxyz"), [x, y, z])
    if not poses:
        return None
    return PoseTable(poses, str(folder), "plik na klatkę: x,y,z,qw,qx,qy,qz")


def find_session_file(folder: Path, session: str, patterns=("*.txt", "*.csv")) -> Optional[Path]:
    """Szuka pliku pasującego do sesji (nazwa zawiera nazwę sesji); gdy jest tylko jeden - zwraca go."""
    folder = Path(folder)
    if not folder.exists():
        return None
    files = [p for pat in patterns for p in folder.rglob(pat)]
    for p in files:
        if session in str(p.relative_to(folder)):
            return p
    return files[0] if len(files) == 1 else None


def load_gt_poses(cfg, session: str, verbose: bool = True) -> Optional[PoseTable]:
    """
    Zwraca pozy kamery w układzie GROUND TRUTH (T_gt_cam, kamera -> GT) dla danej sesji.

    Obsługuje dwa warianty danych:
      a) w 02_transformations_to_ground_truth są pozy dla każdej klatki -> używamy ich wprost,
      b) jest tam jedna macierz T_gt_slam, a pozy SLAM (T_slam_cam) są w pliku poses.txt
         w folderze ze zdjęciami -> T_gt_cam = T_gt_slam @ T_slam_cam.
    """
    # wariant c: folder sesji z osobnym plikiem na klatkę (<sec>_<nsec>.txt, kolumny x,y,z,qw,qx,qy,qz)
    per_frame = load_per_frame_poses(Path(cfg.TRANSFORMS_DIR) / session)
    if per_frame is not None:
        if verbose:
            print(f"[{session}] pozy GT z {len(per_frame.poses)} plików ({per_frame.description})")
        per_frame.poses = {k: (np.linalg.inv(T) if cfg.POSE_CONVENTION == "world_to_camera" else T)
                           for k, T in per_frame.poses.items()}
        return per_frame

    tf_file = find_session_file(cfg.TRANSFORMS_DIR, session)
    slam_file = None
    img_folder = Path(cfg.IMAGES_DIR) / session
    for cand in list(img_folder.glob("*.txt")) + list(img_folder.glob("*.csv")):
        slam_file = cand
        break

    def _maybe_invert(T):
        return np.linalg.inv(T) if cfg.POSE_CONVENTION == "world_to_camera" else T

    if tf_file is not None:
        kind, obj, desc = load_transform_file(tf_file)
        if kind == "poses":
            if verbose:
                print(f"[{session}] pozy GT z {tf_file.name} ({desc}), {len(obj.poses)} klatek")
            obj.poses = {k: _maybe_invert(T) for k, T in obj.poses.items()}
            return obj
        T_gt_slam = obj
        if slam_file is None:
            print(f"[{session}] jest macierz {tf_file.name}, ale brak pliku z pozami SLAM w {img_folder}")
            return None
        kind2, slam, desc2 = load_transform_file(slam_file)
        if kind2 != "poses":
            print(f"[{session}] plik {slam_file.name} nie zawiera póz")
            return None
        poses = {k: T_gt_slam @ _maybe_invert(T) for k, T in slam.poses.items()}
        if verbose:
            print(f"[{session}] T_gt_slam z {tf_file.name} ({desc}) x pozy SLAM z {slam_file.name} ({desc2}), {len(poses)} klatek")
        return PoseTable(poses, f"{tf_file} x {slam_file}", "T_gt_slam @ T_slam_cam")
    if slam_file is not None:
        kind2, slam, desc2 = load_transform_file(slam_file)
        if verbose:
            print(f"[{session}] UWAGA: brak transformacji do GT - używam póz SLAM z {slam_file.name}")
        slam.poses = {k: _maybe_invert(T) for k, T in slam.poses.items()}
        return slam
    if verbose:
        print(f"[{session}] brak póz")
    return None


# ============================================================================
# mapy głębi
# ============================================================================
def save_depth(path: Path, depth: np.ndarray):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), depth.astype(np.float32))


def load_depth(path: Path, scale: Optional[float] = None) -> np.ndarray:
    """Wczytuje mapę głębi i zwraca float32 w metrach (0 = brak wartości)."""
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        raise FileNotFoundError(path)
    if d.ndim == 3:
        d = d[..., 0]
    if scale is None:
        scale = 1.0 if d.dtype in (np.float32, np.float64) else 0.001  # uint16 -> mm
    d = d.astype(np.float32) * scale
    d[~np.isfinite(d)] = 0
    return d


def depth_path(cfg, method: str, frame: Frame) -> Path:
    return Path(cfg.DEPTH_OUT_DIR) / method / frame.session / f"depth_{frame.key}.tif"


def index_gt_depth_maps(gt_dir: Path) -> Dict[str, Path]:
    """Indeksuje mapy głębi GT po znaczniku czasu wyciągniętym z nazwy pliku."""
    gt_dir = Path(gt_dir)
    out = {}
    if not gt_dir.exists():
        return out
    for ext in ("*.tif", "*.tiff", "*.png", "*.exr", "*.npy"):
        for p in gt_dir.rglob(ext):
            k = key_from_filename(p.name)
            if k is not None:
                out[k] = p
    return out


def load_gt_depth(path: Path) -> np.ndarray:
    if Path(path).suffix == ".npy":
        d = np.load(path).astype(np.float32)
        d[~np.isfinite(d)] = 0
        return d
    return load_depth(path)


def list_methods(cfg) -> List[str]:
    root = Path(cfg.DEPTH_OUT_DIR)
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []


# ============================================================================
# chmury punktów
# ============================================================================
def write_ply(path: Path, xyz: np.ndarray, intensity: Optional[np.ndarray] = None,
              scalar: Optional[np.ndarray] = None, scalar_name: str = "scalar"):
    """Zapis binarnego PLY (otwiera się w CloudCompare / MeshLab / Open3D) bez dodatkowych bibliotek."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(xyz)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if intensity is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if scalar is not None:
        fields += [(scalar_name, "<f4")]
    arr = np.empty(n, dtype=fields)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if intensity is not None:
        i = np.clip(intensity, 0, 255).astype(np.uint8).ravel()
        arr["red"] = arr["green"] = arr["blue"] = i
    if scalar is not None:
        arr[scalar_name] = scalar
    props = "\n".join(
        f"property {'float' if t == '<f4' else 'uchar'} {nme}" for nme, t in fields)
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n{props}\nend_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())


def read_ply_xyz(path: Path) -> np.ndarray:
    """Odczyt współrzędnych z PLY zapisanego przez write_ply (lub przez Open3D)."""
    try:
        import open3d as o3d
        return np.asarray(o3d.io.read_point_cloud(str(path)).points)
    except ImportError:
        pass
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        lines = header.decode().splitlines()
        n = int([l for l in lines if l.startswith("element vertex")][0].split()[-1])
        props = [l.split() for l in lines if l.startswith("property")]
        dt = [(p[2], "<f4" if p[1] == "float" else "u1") for p in props]
        arr = np.frombuffer(f.read(), dtype=dt, count=n)
    return np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64)


def load_las_xyz(path: Path) -> np.ndarray:
    import laspy
    las = laspy.read(str(path))
    return np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1)
