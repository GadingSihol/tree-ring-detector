import sys
import types
import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from functools import lru_cache
from pathlib import Path
import os

for mod_name in [
    "pymatting",
    "pymatting.alpha",
    "pymatting.alpha.estimate_alpha_cf",
    "pymatting.foreground",
    "pymatting.foreground.estimate_foreground_ml",
    "pymatting.util",
    "pymatting.util.util",
]:
    if mod_name not in sys.modules:
        dummy = types.ModuleType(mod_name)
        dummy.estimate_alpha_cf = None
        dummy.estimate_foreground_ml = None
        dummy.stack_images = None
        sys.modules[mod_name] = dummy

try:
    model_dir = Path(__file__).resolve().parent / "models"
    if not (model_dir / "u2netp.onnx").is_file():
        raise ImportError("Model segmentasi lokal belum tersedia")
    os.environ["U2NET_HOME"] = str(model_dir)
    from rembg import remove, new_session
    REMBG_AVAILABLE = True
except Exception:
    REMBG_AVAILABLE = False

@lru_cache(maxsize=1)
def get_rembg_session():
    """Cache sesi model ringan u2netp (4.7 MB) agar pemrosesan cepat."""
    if REMBG_AVAILABLE:
        return new_session("u2netp")
    return None


# FUNGSI INTI COMPUTER VISION (DETEKSI LINGKARAN TAHUN ADAPTIF + CANNY)
def segment_wood_no_shadow(img_bgr, is_studio_bg):
    """Memisahkan penampang kayu dari background putih maupun latar alam menggunakan AI (rembg)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    img_h, img_w = img_bgr.shape[:2]

    if is_studio_bg or not REMBG_AVAILABLE:
        wood_mask = np.where((s > 25) | (v < 110), 255, 0).astype(np.uint8)
        wood_mask = cv2.morphologyEx(
            wood_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )
        wood_mask = cv2.morphologyEx(
            wood_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
    else:
        session = get_rembg_session()
        rgba = remove(img_bgr, session=session)
        alpha = rgba[:, :, 3]
        wood_mask = np.where(alpha > 128, 255, 0).astype(np.uint8)
        wood_mask = cv2.morphologyEx(
            wood_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        )
        wood_mask = cv2.morphologyEx(
            wood_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        )

    contours, _ = cv2.findContours(wood_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(wood_mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)
        (_, _), max_radius = cv2.minEnclosingCircle(largest)
        max_radius = int(max_radius)
    else:
        clean_mask = wood_mask
        max_radius = min(img_h, img_w) // 2

    # Erosi moderat (17x17) agar cincin terluar di dekat kulit kayu tetap terbaca
    safe_mask = cv2.erode(
        clean_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)), iterations=1
    )
    if cv2.countNonZero(safe_mask) < 500:
        safe_mask = clean_mask

    return safe_mask, max_radius


def direct_polar_remap(img_gray, mask, cx, cy, max_radius, num_angles=360):
    """Transformasi polar langsung dengan cv2.remap agar 100% sinkron dengan koordinat gambar."""
    angles = np.linspace(0, 2 * np.pi, num_angles, endpoint=False, dtype=np.float32)
    radii = np.arange(0, max_radius, dtype=np.float32)

    R, A = np.meshgrid(radii, angles)
    map_x = (cx + R * np.cos(A)).astype(np.float32)
    map_y = (cy + R * np.sin(A)).astype(np.float32)

    polar_img = cv2.remap(
        img_gray, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )
    polar_mask = cv2.remap(
        mask, map_x, map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return polar_img, polar_mask, angles


def find_true_pith_refined(gray, safe_mask, max_radius):
    """Mencari pusat asli lingkaran (pith) lalu mengkalibrasinya agar tepat di tengah pusaran."""
    h, w = gray.shape

    mask_for_dist = safe_mask.copy()
    mask_for_dist[0, :] = 0
    mask_for_dist[-1, :] = 0
    mask_for_dist[:, 0] = 0
    mask_for_dist[:, -1] = 0

    dist = cv2.distanceTransform(mask_for_dist, cv2.DIST_L2, 5)
    max_dist = float(np.max(dist))
    if not np.isfinite(max_dist) or max_dist <= 0:
        return w // 2, h // 2

    max_dist = min(max_dist, float(max(h, w)))

    center_region = (dist > 0.40 * max_dist).astype(np.uint8) * 255
    inner_grad_mask = (dist > 0.25 * max_dist).astype(np.uint8) * 255

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=5)
    mag = np.hypot(gx, gy)

    valid_mag = mag[inner_grad_mask > 128]
    if len(valid_mag) == 0:
        cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
        return int(cx), int(cy)

    thresh_mag = np.percentile(valid_mag, 75)
    ys, xs = np.where((mag >= thresh_mag) & (inner_grad_mask > 128))

    acc = np.zeros((h, w), dtype=np.float32)
    step = max(1, len(xs) // 1800)
    line_len = int(max_dist * 0.75)

    for i in range(0, len(xs), step):
        x, y = float(xs[i]), float(ys[i])
        m = float(mag[int(y), int(x)])
        if m < 1e-4 or not np.isfinite(m):
            continue

        dx, dy = float(gx[int(y), int(x)]) / m, float(gy[int(y), int(x)]) / m
        if not (np.isfinite(dx) and np.isfinite(dy)):
            continue

        x1 = int(np.clip(round(x - dx * line_len), -10000, 10000))
        y1 = int(np.clip(round(y - dy * line_len), -10000, 10000))
        x2 = int(np.clip(round(x + dx * line_len), -10000, 10000))
        y2 = int(np.clip(round(y + dy * line_len), -10000, 10000))

        temp = np.zeros((h, w), dtype=np.uint8)
        cv2.line(temp, (x1, y1), (x2, y2), 1, thickness=2)
        acc += temp

    acc = cv2.GaussianBlur(acc, (25, 25), 0)
    acc[center_region == 0] = 0

    if np.max(acc) == 0:
        cy0, cx0 = np.unravel_index(np.argmax(dist), dist.shape)
    else:
        cy0, cx0 = np.unravel_index(np.argmax(acc), acc.shape)

    best_cx, best_cy = int(cx0), int(cy0)
    best_score = -1.0
    check_r = max(35, int(max_dist * 0.6))

    for dy in range(-14, 15, 4):
        for dx in range(-14, 15, 4):
            tx, ty = int(cx0 + dx), int(cy0 + dy)
            if 0 <= tx < w and 0 <= ty < h and safe_mask[ty, tx] > 128:
                p_img, _, _ = direct_polar_remap(blur, safe_mask, tx, ty, check_r, num_angles=72)
                prof = np.median(p_img, axis=0)

                hp = prof - gaussian_filter1d(prof, sigma=4.0)
                score = float(np.std(hp))
                if score > best_score:
                    best_score = score
                    best_cx, best_cy = tx, ty

    return best_cx, best_cy


def trace_rings_seamless_dp(valley_map, guides, raw_edge_radii, window, edge_bonus, edge_weight):
    """Evaluate the original DP recurrence for independent rings in one batch."""
    num_angles = valley_map.shape[0]
    pad = 45
    angle_index = (np.arange(num_angles + 2 * pad) - pad) % num_angles
    offsets = np.arange(-window, window + 1)
    radius = np.rint(guides[:, angle_index]).astype(int)[..., None] + offsets
    valid = (radius >= 3) & (radius <= (raw_edge_radii[angle_index].astype(int) - 2)[None, :, None])
    ring, angle, offset = np.where(valid)
    positions = radius[ring, angle, offset]
    penalty = (0.12 * offsets**2).astype(valley_map.dtype)
    values = (valley_map[angle_index[angle], positions] - penalty[offset]).astype(np.float32)
    if edge_bonus is not None:
        values += edge_weight * edge_bonus[angle_index[angle], positions]
    scores = np.full(radius.shape, -1e6, dtype=np.float32)
    scores[ring, angle, offset] = values

    previous = scores[:, 0]
    backtrack = np.zeros(scores.shape, dtype=np.int32)
    width = len(offsets)
    columns = np.arange(width)
    for step in range(1, len(angle_index)):
        padded = np.pad(previous, ((0, 0), (1, 1)), constant_values=-np.inf)
        candidates = np.stack((padded[:, :width], padded[:, 1:width + 1], padded[:, 2:]))
        choice = candidates.argmax(axis=0)
        previous = scores[:, step] + np.take_along_axis(candidates, choice[None], axis=0)[0]
        backtrack[:, step] = columns + choice - 1

    rings = np.arange(len(guides))
    indices = np.empty((len(guides), len(angle_index)), dtype=np.int32)
    indices[:, -1] = previous.argmax(axis=1)
    for step in range(len(angle_index) - 2, -1, -1):
        indices[:, step] = backtrack[rings, step + 1, indices[:, step + 1]]
    traced = guides + (indices[:, pad:pad + num_angles] - window)
    sampled = np.clip(np.rint(traced).astype(int), 0, valley_map.shape[1] - 1)
    continuity = (valley_map[np.arange(num_angles), sampled] > 0.025).mean(axis=1)
    return traced, continuity


DEFAULT_PARAMS = {
    "canny_low_factor": 0.66, "canny_high_factor": 1.33,
    "canny_low_floor": 20, "canny_high_ceiling": 240,
    "closing_kernel": 5, "dilation_kernel": 3, "erosion_kernel": 3,
    "prominence_factor": 1.0, "distance_factor": 0.65,
    "continuity_offset": 0.0, "dp_window": None, "edge_weight": 0.35,
}


def _extract_rings(sig_norm, valid_start, norm_len, strict_edge_radii, valley_map, raw_edge_radii,
                   prominence, min_distance, min_continuity, edge_bonus=None,
                   dp_window=None, edge_weight=0.35):
    """Menjalankan pencarian puncak dan pelacakan kontur cincin berdasarkan kepadatan cincin."""
    peaks, _ = find_peaks(sig_norm, distance=min_distance, prominence=prominence)
    peaks = peaks + valid_start

    if dp_window is None:
        dp_window = max(2, min(4, int(min_distance // 2)))

    if len(peaks) == 0:
        return []
    guides = (peaks[:, None] / float(norm_len)).astype(strict_edge_radii.dtype) * strict_edge_radii
    traced, continuities = trace_rings_seamless_dp(
        valley_map, guides, raw_edge_radii, dp_window, edge_bonus, edge_weight
    )

    all_rings = []
    for r_traced, continuity in zip(traced, continuities):
        if continuity >= min_continuity:
            r_final = gaussian_filter1d(r_traced, sigma=5.0, mode='wrap')
            r_final = np.clip(r_final, 3, raw_edge_radii - 2)
            all_rings.append(r_final)

    min_gap = max(2.0, min_distance * 0.45)
    for i in range(1, len(all_rings)):
        all_rings[i] = np.maximum(all_rings[i], all_rings[i - 1] + min_gap)
        all_rings[i] = np.clip(all_rings[i], 3, raw_edge_radii - 2)

    return all_rings


def _extract_canny_morphology_edges(enhanced_gray, safe_mask, return_raw=False, params=None):
    """Ekstraksi peta tepi Canny dengan Filter Morfologi (Closing, Dilation, Erosion).

    return_raw=True mengembalikan (tepi_canny_mentah, tepi_setelah_morfologi) untuk visualisasi/ablation.
    """
    params = DEFAULT_PARAMS if params is None else params
    canny_blur = cv2.GaussianBlur(enhanced_gray, (5, 5), 1.2)
    valid_px = canny_blur[safe_mask > 128]
    med_px = float(np.median(valid_px)) if len(valid_px) > 0 else 128.0
    canny_low = int(max(params["canny_low_floor"], params["canny_low_factor"] * med_px))
    canny_high = int(min(params["canny_high_ceiling"], params["canny_high_factor"] * med_px))

    canny_edges = cv2.Canny(canny_blur, canny_low, canny_high)
    canny_edges = cv2.bitwise_and(canny_edges, safe_mask)

    kernel_close, kernel_dilate, kernel_erode = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params[key], params[key]))
        for key in ("closing_kernel", "dilation_kernel", "erosion_kernel")
    )
    morph_edges = cv2.morphologyEx(canny_edges, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    morph_edges = cv2.dilate(morph_edges, kernel_dilate, iterations=1)
    morph_edges = cv2.erode(morph_edges, kernel_erode, iterations=1)
    if return_raw:
        return canny_edges, morph_edges
    return morph_edges


def _refine_ring_with_canny(r_ring, polar_canny, search=2, strength=0.5):
    """Snap lunak kontur cincin ke tepi Canny terdekat dalam jendela ±search px (bukan sekadar ±0.5 px)."""
    n_angles, n_r = polar_canny.shape
    offsets = np.arange(-search, search + 1)
    r_adj = r_ring.copy()
    for a in range(n_angles):
        r_c = int(round(r_ring[a]))
        if r_c - search < 3 or r_c + search >= n_r - 1:
            continue
        hit = polar_canny[a, r_c - search:r_c + search + 1] > 128
        if not hit.any():
            continue  
        cand = offsets[hit]
        nearest = cand[np.argmin(np.abs(cand))]
        r_adj[a] = r_ring[a] + strength * ((r_c + nearest) - r_ring[a])
    return r_adj


def draw_rings_adaptive_thickness(result_img, cx, cy, angles, rings):
    """
    Ketebalan garis mengikuti jumlah lingkaran:
    - <= 12 lingkaran: ketebalan standar 3 px (tegas dan jelas)
    - 13 - 22 lingkaran: mulai menipis 2 px
    - > 22 lingkaran: garis tipis 1.5 px (anti-aliased) agar cincin rapat tidak bertumpuk
    """
    ring_count = len(rings)
    if ring_count == 0:
        return result_img

    polylines_list = []
    for r_ring in rings:
        pts_x = (cx + r_ring * np.cos(angles)).astype(np.int32)
        pts_y = (cy + r_ring * np.sin(angles)).astype(np.int32)
        pts = np.vstack((pts_x, pts_y)).T.reshape((-1, 1, 2))
        polylines_list.append(pts)

    color = (0, 175, 255)
    if ring_count <= 12:
        cv2.polylines(
            result_img, polylines_list, isClosed=True,
            color=color, thickness=3, lineType=cv2.LINE_AA
        )
    elif ring_count <= 22:
        cv2.polylines(
            result_img, polylines_list, isClosed=True,
            color=color, thickness=2, lineType=cv2.LINE_AA
        )
    else:
        layer_1px = result_img.copy()
        layer_2px = result_img.copy()
        cv2.polylines(
            layer_1px, polylines_list, isClosed=True,
            color=color, thickness=1, lineType=cv2.LINE_AA
        )
        cv2.polylines(
            layer_2px, polylines_list, isClosed=True,
            color=color, thickness=2, lineType=cv2.LINE_AA
        )
        cv2.addWeighted(layer_1px, 0.5, layer_2px, 0.5, 0, dst=result_img)

    return result_img


def prepare_ring_image(img_bgr):
    if img_bgr is None:
        raise ValueError("Data gambar tidak valid atau kosong.")

    target_size = 800
    h, w = img_bgr.shape[:2]
    scale_resize = target_size / max(h, w)
    img = cv2.resize(
        img_bgr,
        (int(w * scale_resize), int(h * scale_resize)),
        interpolation=cv2.INTER_CUBIC
    )

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 1. Ekstraksi kanal kontras tinggi (gabungan CIELAB L-channel & Blue channel)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, _, _ = cv2.split(lab)
    b_channel = img[:, :, 0]
    base_gray = cv2.addWeighted(l_channel, 0.5, b_channel, 0.5, 0)

    # 2. Bilateral Filter: haluskan pori kayu tanpa memburamkan tepi garis cincin
    denoised = cv2.bilateralFilter(base_gray, d=7, sigmaColor=35, sigmaSpace=35)

    # Deteksi otomatis jenis latar belakang (studio putih vs latar alam)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    _, s, v = cv2.split(hsv)
    border_s = np.concatenate([s[0, :], s[-1, :], s[:, 0], s[:, -1]])
    border_v = np.concatenate([v[0, :], v[-1, :], v[:, 0], v[:, -1]])
    is_studio_bg = bool(np.mean((border_s < 25) & (border_v > 200)) > 0.50)

    safe_mask, max_radius = segment_wood_no_shadow(img, is_studio_bg)
    cx, cy = find_true_pith_refined(denoised, safe_mask, max_radius)

    # 3. CLAHE + Unsharp Masking untuk menajamkan batas cincin yang samar
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(12, 12))
    clahe_img = clahe.apply(denoised)
    gaussian_sharp = cv2.GaussianBlur(clahe_img, (0, 0), 2.0)
    enhanced = cv2.addWeighted(clahe_img, 1.4, gaussian_sharp, -0.4, 0)

    return img_rgb, enhanced, safe_mask, cx, cy, max_radius, is_studio_bg


def label_periodic_edges(edges):
    """Label 8-connected edges with a periodic angular axis."""
    count, labels = cv2.connectedComponents(edges.astype(np.uint8), connectivity=8)
    parent = np.arange(count)

    def root(label):
        while parent[label] != label:
            label = parent[label]
        return label

    # Merge components touching across the 0/360-degree seam, including diagonals.
    for offset in (-1, 0, 1):
        start, end = max(0, -offset), min(labels.shape[1], labels.shape[1] - offset)
        for a, b in zip(labels[0, start:end], labels[-1, start + offset:end + offset]):
            if a and b:
                parent[root(a)] = root(b)
    lookup = np.array([root(label) for label in range(count)], dtype=labels.dtype)
    return lookup[labels]


def connected_angular_support(contour, labels):
    """Return the largest share of angles supported by any single component."""
    angles = np.arange(len(contour))[:, None]
    radii = np.rint(contour).astype(int)[:, None] + np.arange(-2, 3)
    nearby = labels[angles, np.clip(radii, 0, labels.shape[1] - 1)]
    nearby[(radii < 0) | (radii >= labels.shape[1])] = 0
    row, offset = np.nonzero(nearby)
    if not len(row):
        return 0.0
    # Count each angle once for each label, even if several radial pixels match.
    label_angle = np.unique(nearby[row, offset] * len(contour) + row)
    return float(np.unique(label_angle // len(contour), return_counts=True)[1].max() / len(contour))


def detect_rings_from_prepared(prepared, use_canny=True, return_debug=False, params=None):
    params = {**DEFAULT_PARAMS, **(params or {})}
    img_rgb, enhanced, safe_mask, cx, cy, max_radius, is_studio_bg = prepared
    # 4. Deteksi Tepi Canny & Filter Morfologi untuk penyempurnaan kontur cincin
    if use_canny:
        canny_raw, morph_canny_edges = _extract_canny_morphology_edges(enhanced, safe_mask, return_raw=True, params=params)
    else:
        canny_raw = morph_canny_edges = np.zeros_like(enhanced)

    num_angles = 360
    polar, polar_mask, angles = direct_polar_remap(enhanced, safe_mask, cx, cy, max_radius, num_angles)
    polar_canny, _, _ = direct_polar_remap(morph_canny_edges, safe_mask, cx, cy, max_radius, num_angles)

    # Peta bonus Canny untuk DP (dilunakkan 1 px agar toleran terhadap offset tepi)
    canny_bonus = None
    if use_canny:
        canny_bonus = gaussian_filter1d((polar_canny > 128).astype(np.float32), sigma=1.0, axis=1)
        canny_bonus = canny_bonus / (canny_bonus.max() + 1e-6)

    raw_edge_radii = np.zeros(num_angles, dtype=np.float32)
    for a in range(num_angles):
        valid_r = np.where(polar_mask[a] > 128)[0]
        raw_edge_radii[a] = valid_r[-1] if len(valid_r) > 0 else 15.0

    smooth_edge_radii = gaussian_filter1d(raw_edge_radii, sigma=8, mode='wrap')
    strict_edge_radii = np.minimum(raw_edge_radii, smooth_edge_radii)

    # 5. Ekstraksi peta lembah multi-skala (menangani cincin lebar maupun cincin rapat sekaligus)
    polar_float = polar.astype(np.float32)
    v_wide = gaussian_filter1d(polar_float, sigma=3.5, axis=1) - gaussian_filter1d(polar_float, sigma=0.8, axis=1)
    v_wide_norm = v_wide / (np.sqrt(gaussian_filter1d(v_wide ** 2, sigma=6.0, axis=1)) + 1.5)

    v_fine = gaussian_filter1d(polar_float, sigma=2.2, axis=1) - gaussian_filter1d(polar_float, sigma=0.6, axis=1)
    v_fine_norm = v_fine / (np.sqrt(gaussian_filter1d(v_fine ** 2, sigma=4.5, axis=1)) + 1.5)

    valley_base = v_wide_norm.copy()
    valley_base[polar_mask < 128] = -10.0

    norm_len = max(int(np.median(strict_edge_radii)), 25)
    norm_valley = np.zeros((num_angles, norm_len), dtype=np.float32)
    for a in range(num_angles):
        r_end = max(int(strict_edge_radii[a]), 15)
        ray = valley_base[a, :r_end]
        norm_valley[a] = np.interp(np.linspace(0, 1, norm_len), np.linspace(0, 1, len(ray)), ray)

    prof_base = gaussian_filter1d(np.median(norm_valley, axis=0), sigma=0.8)
    valid_start = 5
    valid_end = int(norm_len * 0.98)
    sig_base = prof_base[valid_start:valid_end]
    sig_base_std = np.std(sig_base)
    sig_base_norm = (sig_base - np.mean(sig_base)) / sig_base_std if sig_base_std > 1e-6 else sig_base

    # Analisis kepadatan cincin dari jarak antar puncak utama
    major_peaks, _ = find_peaks(sig_base_norm, distance=6, prominence=0.65)
    if len(major_peaks) >= 3:
        major_diffs = np.diff(major_peaks)
        med_major = float(np.median(major_diffs))
        min_q_major = float(np.percentile(major_diffs, 25))
    else:
        med_major = 14.0
        min_q_major = 10.0

    has_dense_rings = (med_major <= 15.0) or (min_q_major <= 10.5)

    if has_dense_rings:
        valley_map = 0.60 * v_wide_norm + 0.40 * v_fine_norm
        valley_map[polar_mask < 128] = -10.0
        for a in range(num_angles):
            r_end = max(int(strict_edge_radii[a]), 15)
            ray = valley_map[a, :r_end]
            norm_valley[a] = np.interp(np.linspace(0, 1, norm_len), np.linspace(0, 1, len(ray)), ray)

        prof_use = gaussian_filter1d(np.median(norm_valley, axis=0), sigma=0.7)
        sig_use = prof_use[valid_start:valid_end]
        sig_std = np.std(sig_use)
        sig_norm = (sig_use - np.mean(sig_use)) / sig_std if sig_std > 1e-6 else sig_use

        raw_peaks, _ = find_peaks(sig_norm, distance=4, prominence=0.22)
        if len(raw_peaks) >= 4:
            q30_space = float(np.percentile(np.diff(raw_peaks), 30))
            adaptive_dist = int(np.clip(round(q30_space * params["distance_factor"]), 4, 11))
        else:
            adaptive_dist = 6

        prominence = 0.28 if is_studio_bg else 0.23
        min_continuity = 0.44 if is_studio_bg else 0.39
    else:
        valley_map = valley_base
        sig_norm = sig_base_norm
        adaptive_dist = int(np.clip(round(med_major * params["distance_factor"]), 8, 28))
        prominence = 0.38 if is_studio_bg else 0.30
        min_continuity = 0.48 if is_studio_bg else 0.45

    all_rings = _extract_rings(
        sig_norm, valid_start, norm_len, strict_edge_radii, valley_map, raw_edge_radii,
        prominence=prominence * params["prominence_factor"], min_distance=adaptive_dist,
        min_continuity=min_continuity + params["continuity_offset"], edge_bonus=canny_bonus,
        dp_window=params["dp_window"], edge_weight=params["edge_weight"]
    )

    if len(all_rings) < 4:
        all_rings = _extract_rings(
            sig_norm, valid_start, norm_len, strict_edge_radii, valley_map, raw_edge_radii,
            prominence=0.18 * params["prominence_factor"], min_distance=4,
            min_continuity=0.36 + params["continuity_offset"], edge_bonus=canny_bonus,
            dp_window=params["dp_window"], edge_weight=params["edge_weight"]
        )

    refined_rings = []
    for r_ring in all_rings:
        r_adj = _refine_ring_with_canny(r_ring, polar_canny) if use_canny else r_ring.copy()
        r_smooth = gaussian_filter1d(r_adj, sigma=4.0, mode='wrap')
        refined_rings.append(np.clip(r_smooth, 3, raw_edge_radii - 2))

    ccl_min_coverage = params.get("ccl_min_coverage")
    if ccl_min_coverage is not None:
        if not use_canny or not 0 < ccl_min_coverage <= 1:
            raise ValueError("CCL memerlukan Canny aktif dan ambang dalam rentang (0, 1].")
        labels = label_periodic_edges((polar_canny > 128) & (polar_mask > 128))
        refined_rings = [ring for ring in refined_rings
                         if connected_angular_support(ring, labels) >= ccl_min_coverage]

    result_img = img_rgb.copy()
    cv2.circle(result_img, (cx, cy), 5, (255, 50, 50), -1)

    jumlah_lingkaran = len(refined_rings)
    usia_tahun = jumlah_lingkaran * 1
    result_img = draw_rings_adaptive_thickness(result_img, cx, cy, angles, refined_rings)

    if return_debug:
        return img_rgb, result_img, jumlah_lingkaran, usia_tahun, {"canny": canny_raw, "morph": morph_canny_edges, "pith": (cx, cy)}
    return img_rgb, result_img, jumlah_lingkaran, usia_tahun


def detect_tree_rings_from_array(img_bgr, use_canny=True, return_debug=False, params=None):
    return detect_rings_from_prepared(prepare_ring_image(img_bgr), use_canny, return_debug, params)


