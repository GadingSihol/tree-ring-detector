"""Dataset validation and reproducible Tree Ring research runs."""
import csv
import hashlib
import io
import itertools
import json
import random
import os
import re
import time
import uuid
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import pandas as pd

from detector import DEFAULT_PARAMS, REMBG_AVAILABLE, detect_rings_from_prepared, prepare_ring_image

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
os.environ.setdefault("MPLCONFIGDIR", str(RESULTS / ".matplotlib"))
DATASET = ROOT / "Streamlit/dataset/dataset_tree_rings_fix.zip"
MODEL = RESULTS / "training/best_params.json"
EXTS = {".png", ".jpg", ".jpeg"}
GOOGLE = {"data_uji_google", "test_tree_rings_google_final"}
METHODS = ("Without Canny & Morphological Edge Filtering", "Default Parameters", "Calibrated Parameters")


def read_annotation(raw, stem):
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("JSON harus berupa objek")
    if "imagePath" in data:
        target = data["imagePath"]
        if not isinstance(target, str) or PurePosixPath(target.replace("\\", "/")).stem.casefold() != stem:
            raise ValueError("imagePath berbeda dari nama gambar")
    count = data.get("ring_count")
    if "ring_count" in data and (type(count) is not int or count < 0):
        raise ValueError("ring_count harus bilangan bulat nonnegatif")
    if "shapes" in data:
        if not isinstance(data["shapes"], list):
            raise ValueError("shapes harus berupa daftar")
        rings = []
        for shape in data["shapes"]:
            if not isinstance(shape, dict):
                raise ValueError("Shape tidak valid")
            label = str(shape.get("label", "")).strip().casefold()
            if not re.fullmatch(r"(?:\d+|(?:annual[_ -]?)?ring(?:[_ -]?\d+)?)", label):
                continue
            points = shape.get("points")
            if (shape.get("shape_type") != "polygon" or not isinstance(points, list)
                    or len(points) < 3 or any(not isinstance(p, list) or len(p) != 2
                    or any(type(x) not in (int, float) or not np.isfinite(x) for x in p) for p in points)):
                raise ValueError("Poligon cincin tidak valid")
            rings.append(label)
        if not rings and count is None:
            raise ValueError("Label poligon cincin tidak ditemukan")
        if count is not None and rings and count != len(rings):
            raise ValueError("ring_count berbeda dari jumlah poligon cincin")
        if count is None:
            count = len(rings)
    if count is None:
        raise ValueError("Ground truth tidak ditemukan")
    return count


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def fingerprint(image):
    digest = hashlib.sha256(repr(image.shape).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def visual_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA)
    bits = np.packbits(small[:, 1:] > small[:, :-1])
    return bits.tobytes().hex()


def zip_members(archive):
    seen = set()
    total = 0
    for item in archive.infolist():
        raw = item.filename.replace("\\", "/")
        path = PurePosixPath(raw)
        if item.is_dir() or "__MACOSX" in path.parts:
            continue
        if path.is_absolute() or ".." in path.parts or ":" in raw:
            raise ValueError(f"Lokasi ZIP tidak valid: {raw}")
        if path.suffix.casefold() not in EXTS | {".json"}:
            continue
        key = raw.casefold()
        if key in seen:
            raise ValueError(f"Nama entri ZIP duplikat: {raw}")
        seen.add(key)
        total += item.file_size
        if item.file_size > 64 * 1024**2 or total > 3 * 1024**3 or len(seen) > 5000:
            raise ValueError("Ukuran atau jumlah entri ZIP melampaui batas")
        yield item, path


def inventory(path=DATASET):
    manifest = []
    with zipfile.ZipFile(path) as archive:
        items = list(zip_members(archive))
        annotations = defaultdict(list)
        for item, name in items:
            if name.suffix.casefold() == ".json":
                annotations[(bool(GOOGLE & set(name.parts)), name.stem.casefold())].append(item)
        for item, name in items:
            if name.suffix.casefold() not in EXTS:
                continue
            google = bool(GOOGLE & set(name.parts))
            stem = name.stem.casefold()
            variant = "images_no_background" in name.parts
            row = {"member": item.filename, "name": name.name, "format": name.suffix.lower(),
                   "source": "Google" if google else "UruDendro4",
                   "group": stem if google else re.sub(r"_(?:adap|[a-z])$", "", stem),
                   "variant": "tanpa background" if variant else "asli",
                   "annotation": "", "gt": None, "sha256": "", "pixels": "", "similarity_hash": "",
                   "split": "varian kalibrasi" if variant else "testing" if google else "training",
                   "reason": ""}
            matches = annotations.get((google, stem), [])
            if not matches:
                row["reason"] = "Ground truth tidak tersedia"
            elif len(matches) != 1:
                row["reason"] = "Anotasi ambigu"
            else:
                row["annotation"] = matches[0].filename
                try:
                    row["gt"] = read_annotation(archive.read(matches[0]), stem)
                except (ValueError, TypeError, OSError, OverflowError) as exc:
                    row["reason"] = f"Anotasi tidak valid: {exc}"
            try:
                data = archive.read(item)
                image = decode(data)
                if image is None:
                    raise ValueError("Decoder tidak menghasilkan citra")
                row.update(sha256=hashlib.sha256(data).hexdigest(), pixels=fingerprint(image),
                           similarity_hash=visual_hash(image))
            except (cv2.error, OSError, ValueError, zipfile.BadZipFile) as exc:
                row["reason"] = f"Gambar rusak: {exc}"
            if row["reason"]:
                row["split"] = "excluded"
            manifest.append(row)

    local = [row for row in manifest if row["source"] == "UruDendro4" and row["pixels"]]
    names = {PurePosixPath(row["name"]).stem.casefold() for row in local}
    groups = {row["group"] for row in local}
    pixels = {row["pixels"] for row in local}
    perceptual = [int(row["similarity_hash"], 16) for row in local]
    for row in manifest:
        if row["split"] == "testing" and (
            row["pixels"] in pixels or PurePosixPath(row["name"]).stem.casefold() in names
            or row["group"] in groups
            or any((int(row["similarity_hash"], 16) ^ candidate).bit_count() <= 8 for candidate in perceptual)
        ):
            row.update(split="excluded", reason="Identitas/piksel cocok atau gambar sangat mirip dengan data lokal")
    for split in ("training", "testing"):
        duplicate_sets = defaultdict(list)
        for row in manifest:
            if row["split"] == split:
                duplicate_sets[row["pixels"]].append(row)
        for rows in duplicate_sets.values():
            conflicting = len({row["gt"] for row in rows}) > 1
            for row in (rows if conflicting else rows[1:]):
                row.update(split="excluded", reason="GT duplikat bertentangan" if conflicting else "Piksel duplikat")
    summary = [{
        "Dataset": "UruDendro4", "Sumber": "Zenodo record 15653340 (referensi README)",
        "Gambar": sum(r["source"] == "UruDendro4" for r in manifest),
        "JSON": sum(not key[0] for key in annotations for _ in annotations[key]),
    }, {
        "Dataset": "Google", "Sumber": "URL asal per gambar belum terverifikasi",
        "Gambar": sum(r["source"] == "Google" for r in manifest),
        "JSON": sum(key[0] for key in annotations for _ in annotations[key]),
    }]
    for item in summary:
        rows = [r for r in manifest if r["source"] == item["Dataset"]]
        item.update(Training=sum(r["split"] == "training" for r in rows),
                    Testing=sum(r["split"] == "testing" for r in rows),
                    GT_Valid=sum(r["gt"] is not None for r in rows),
                    Tanpa_GT=sum(r["gt"] is None for r in rows),
                    Tanpa_Background=sum(r["variant"] == "tanpa background" for r in rows))
    return manifest, summary


def csv_file(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def json_file(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def record(no, sample, prediction, age, seconds, error="", pith=None):
    gt = sample["gt"]
    delta = None if gt is None or prediction is None else abs(gt - prediction)
    return {"No.": no, "Nama File": sample["name"], "Member": sample["member"],
            "Ground Truth": gt, "Prediksi Sistem": prediction, "Estimasi Usia": age,
            "Absolute Error": delta, "Squared Error": None if delta is None else delta**2,
            "Absolute Percentage Error (%)": None if delta is None or gt == 0 else 100 * delta / gt,
            "Status Exact Match": None if delta is None else "Berhasil" if delta == 0 else "Gagal",
            "Status Tolerance ±1": None if delta is None else "Berhasil" if delta <= 1 else "Gagal",
            "Status Pemrosesan": "Gagal diproses" if prediction is None else "Diproses",
            "Pith X": None if pith is None else pith[0], "Pith Y": None if pith is None else pith[1],
            "Waktu (s)": seconds, "Keterangan": error}


def metrics(rows, method, n_train, *, calibration=False):
    absolute = [r["Absolute Error"] for r in rows if r["Absolute Error"] is not None]
    squared = [r["Squared Error"] for r in rows if r["Squared Error"] is not None]
    pct = [r["Absolute Percentage Error (%)"] for r in rows if r["Absolute Percentage Error (%)"] is not None]
    total, n = len(rows), len(absolute)
    exact = absolute.count(0)
    attempted = sum(r["Prediksi Sistem"] is not None for r in rows)
    mean = lambda values: float(np.mean(values)) if values else None
    return {"Metode/Konfigurasi": method, "Jumlah Training": n_train, "Jumlah Testing": 0 if calibration else total,
            "Jumlah Dievaluasi": total,
            "Jumlah Sampel Valid": n, "Berhasil": exact, "Gagal": n - exact,
            "Lebih Hitung": sum(r["Absolute Error"] is not None and r["Prediksi Sistem"] > r["Ground Truth"] for r in rows),
            "Kurang Hitung": sum(r["Absolute Error"] is not None and r["Prediksi Sistem"] < r["Ground Truth"] for r in rows),
            "Exact Match Rate (%)": 100 * exact / n if n else None,
            "Tolerance ±1 (%)": 100 * sum(e <= 1 for e in absolute) / n if n else None,
            "MAE": mean(absolute), "RMSE": float(np.sqrt(np.mean(squared))) if squared else None,
            "MAPE (%)": mean(pct), "N MAE": n, "N RMSE": n, "N MAPE": len(pct),
            "Diproses": attempted, "Gagal Diproses": total - attempted,
            "Ground Truth Valid": sum(r["Ground Truth"] is not None for r in rows),
            "Tanpa Ground Truth": sum(r["Ground Truth"] is None for r in rows),
            "Deteksi Tepat / Seluruh Gambar (%)": 100 * exact / total if total else None}


def candidate_configs():
    # The default is tested separately. Seed 42 makes the bounded sample repeatable.
    axes = [
        {"canny_low_factor": .56, "canny_high_factor": 1.18, "canny_low_floor": 15, "canny_high_ceiling": 225},
        {"closing_kernel": 7, "dilation_kernel": 5, "erosion_kernel": 5},
        {"prominence_factor": 1.25, "distance_factor": .78, "continuity_offset": .06},
        {"dp_window": 3, "edge_weight": .55},
    ]
    coverage = [bits for bits in itertools.product((0, 1), repeat=len(axes))
                if bits not in ((0,) * len(axes), (1,) * len(axes))]
    rng = random.Random(42)
    selected = rng.sample(coverage, 2)
    selected.append(tuple(1 - bit for bit in selected[0]))
    configs = {"Default": (True, dict(DEFAULT_PARAMS))}
    for i, bits in enumerate(selected, 1):
        params = dict(DEFAULT_PARAMS)
        for bit, values in zip(bits, axes):
            if bit:
                params.update(values)
        configs[f"Kandidat {i}"] = True, params
    return configs


def run_folder(phase):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = RESULTS / phase / f"{stamp}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    return path


def write_png(path, image, rgb=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if rgb:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Gagal encode {path}")
    path.write_bytes(png.tobytes())


def save_images(folder, base, original, overlay, debug, row, source):
    write_png(folder / "original" / base, source)
    if debug["canny"] is not None:
        write_png(folder / "canny" / base, debug["canny"])
        write_png(folder / "morphology" / base, debug["morph"])
    write_png(folder / "detected" / base, overlay, rgb=True)
    pith_image = original.copy()
    cv2.drawMarker(pith_image, debug["pith"], (255, 50, 50), cv2.MARKER_CROSS, 30, 2)
    write_png(folder / "pith" / base, pith_image, rgb=True)
    from PIL import Image, ImageDraw
    width, height = 460, 340
    panel = Image.new("RGB", (width * 2, (height + 36) * 2 + 42), "white")
    draw = ImageDraw.Draw(panel)
    items = (("Original Image", original), ("Canny Edge Detection", debug["canny"]),
             ("Morphological Filtering", debug["morph"]), ("Final Ring Detection", overlay))
    for i, (label, image) in enumerate(items):
        x, y = (i % 2) * width, (i // 2) * (height + 36)
        draw.text((x + 12, y + 10), label, fill="black")
        if image is not None:
            tile = Image.fromarray(image).convert("RGB")
            tile.thumbnail((width - 20, height))
            panel.paste(tile, (x + (width - tile.width) // 2, y + 30))
        else:
            draw.text((x + 12, y + 55), "Tidak digunakan pada konfigurasi ini", fill="black")
    draw.text((12, panel.height - 28),
              f"GT {row['Ground Truth']}   Prediksi {row['Prediksi Sistem']}   "
              f"Galat {row['Absolute Error']}   {row['Status Exact Match']}", fill="black")
    destination = folder / "panels" / base
    destination.parent.mkdir(parents=True, exist_ok=True)
    panel.save(destination, dpi=(300, 300))
    return str(destination)


def evaluate(samples, reader, configs, folder=None, progress=None):
    tables = {name: [] for name in configs}
    for index, sample in enumerate(samples, 1):
        started = time.perf_counter()
        prepared, failure = None, ""
        try:
            image = decode(reader(sample))
            prepared = prepare_ring_image(image)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
        shared = time.perf_counter() - started
        for method_index, (method, (canny, params)) in enumerate(configs.items(), 1):
            started = time.perf_counter()
            pred, age, debug, note = None, None, None, failure
            if prepared is not None:
                try:
                    original, overlay, pred, age, debug = detect_rings_from_prepared(
                        prepared, use_canny=canny, return_debug=True, params=params)
                    if not canny:
                        debug.update(canny=None, morph=None)
                except Exception as exc:
                    note = f"{type(exc).__name__}: {exc}"
            row = record(index, sample, pred, age, shared + time.perf_counter() - started,
                         " | ".join(filter(None, (sample.get("annotation_note"), note))), None if debug is None else debug["pith"])
            if folder is not None and debug is not None:
                name = re.sub(r"[^a-zA-Z0-9_.-]", "_", Path(sample["name"]).stem)
                base = f"{index:03d}_{name}.png"
                row["Panel"] = save_images(folder / str(method_index), base, original, overlay, debug, row, image)
            tables[method].append(row)
        if progress:
            progress(index, len(samples), sample["name"])
    return tables


def train(path=DATASET, progress=None):
    manifest, summary = inventory(path)
    samples = [s for s in manifest if s["split"] == "training"]
    if not samples:
        raise ValueError("Tidak ada gambar kalibrasi dengan anotasi valid")
    folder = run_folder("training")
    csv_file(RESULTS / "dataset/dataset_manifest.csv", manifest)
    csv_file(RESULTS / "dataset/dataset_summary.csv", summary)
    csv_file(folder / "dataset_manifest.csv", manifest)
    csv_file(folder / "dataset_summary.csv", summary)
    configs = candidate_configs()
    with zipfile.ZipFile(path) as archive:
        reader = lambda s: archive.read(s["member"])
        tables = evaluate(samples, reader, configs, progress=progress)
        scores = [metrics(rows, method, len(samples), calibration=True) for method, rows in tables.items()]
        for index, (method, rows) in enumerate(tables.items(), 1):
            csv_file(folder / f"details_{index}.csv", rows)
        csv_file(folder / "tuning_history.csv", [{**s, **configs[s["Metode/Konfigurasi"]][1]} for s in scores])
        rankable = [s for s in scores if s["MAE"] is not None]
        if not rankable:
            raise ValueError("Semua konfigurasi gagal dievaluasi")
        coverage = max(s["Jumlah Sampel Valid"] for s in rankable)
        best = min((s for s in rankable if s["Jumlah Sampel Valid"] == coverage),
                   key=lambda s: (s["MAE"], s["RMSE"], float("inf") if s["MAPE (%)"] is None else s["MAPE (%)"]))
        method = best["Metode/Konfigurasi"]
        params = configs[method][1]
        csv_file(folder / "training_summary.csv", [best])
        # Reuse the selected configuration to save a representative calibration overlay.
        sample_images = evaluate(samples[:1], reader, {method: (True, params)}, folder / "images")
        csv_file(folder / "image_examples.csv", sample_images[method])
    model = {"schema": 1, "run": folder.name, "parameters": params, "training_count": len(samples),
             "winning_configuration": method, "score": best, "rembg_available": REMBG_AVAILABLE,
             "dataset_sha256": file_hash(path),
             "internal_pixels": sorted({r["pixels"] for r in manifest if r["source"] == "UruDendro4"}),
             "internal_names": sorted({Path(r["name"]).stem.casefold() for r in manifest if r["source"] == "UruDendro4"})}
    json_file(folder / "best_params.json", model)
    json_file(MODEL, model)
    return folder, model, scores


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_model():
    if not MODEL.is_file():
        raise ValueError("Jalankan Training / Calibration terlebih dahulu.")
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    if model.get("schema") != 1 or model.get("parameters", {}).keys() != DEFAULT_PARAMS.keys():
        raise ValueError("Format best_params.json tidak sesuai.")
    if model.get("rembg_available") != REMBG_AVAILABLE:
        raise ValueError("Segmentasi berubah sejak kalibrasi. Gunakan environment yang sama.")
    return model


def plot_results(folder, tables, summaries):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib import rc_context

    folder.mkdir(parents=True, exist_ok=True)
    short_names = {METHODS[0]: "Without Canny", METHODS[1]: "Default", METHODS[2]: "Calibrated",
                   "Calibrated + CCL": "Calibrated + CCL"}
    labels = [short_names.get(name, name) for name in tables]
    with rc_context({"font.family": "serif", "figure.facecolor": "white"}):
        def figure(name, title, render, panels=1):
            fig = Figure(figsize=(4.2 * panels + 2, 4.8), layout="constrained")
            FigureCanvasAgg(fig)
            render(fig.subplots(1, panels, squeeze=False)[0])
            fig.suptitle(title)
            fig.savefig(folder / name, dpi=300)

        def scatter(axes):
            ax = axes[0]
            maximum = 1
            for label, rows in zip(labels, tables.values()):
                pairs = [(r["Ground Truth"], r["Prediksi Sistem"]) for r in rows if r["Absolute Error"] is not None]
                if pairs:
                    x, y = zip(*pairs)
                    maximum = max(maximum, max(x), max(y))
                    ax.scatter(x, y, label=label, alpha=.65)
            ax.plot([0, maximum], [0, maximum], "--", color="black", label="Exact match")
            ax.set(xlabel="Ground truth", ylabel="Prediksi cincin")
            ax.legend()

        def errors(axes):
            for ax, key in zip(axes, ("MAE", "RMSE", "MAPE (%)")):
                ax.bar(labels, [np.nan if s[key] is None else s[key] for s in summaries])
                ax.set_title(key)
                ax.tick_params(axis="x", rotation=20)

        def outcomes(axes):
            ax = axes[0]
            x = np.arange(len(labels))
            for index, key in enumerate(("Berhasil", "Gagal", "Gagal Diproses")):
                ax.bar(x + .24 * (index - 1), [s[key] for s in summaries], .24, label=key)
            ax.set(xticks=x, xticklabels=labels, ylabel="Gambar")
            ax.legend()

        def distribution(axes):
            ax = axes[0]
            for label, rows in zip(labels, tables.values()):
                values = [r["Absolute Error"] for r in rows if r["Absolute Error"] is not None]
                if values:
                    ax.hist(values, bins=np.arange(max(values) + 2) - .5, histtype="step", label=label)
            ax.set(xlabel="Absolute Error (cincin)", ylabel="Gambar")
            if ax.get_legend_handles_labels()[0]:
                ax.legend()

        figure("ground_truth_vs_prediction.png", "Ground Truth vs Predicted Ring Count", scatter)
        figure("metric_comparison.png", "Perbandingan Galat", errors, 3)
        figure("outcomes.png", "Keberhasilan dan Kegagalan", outcomes)
        figure("absolute_error.png", "Distribusi Absolute Error", distribution)


def save_testing(samples, reader, model, configs, progress=None, kind="research", calibration_run=None):
    if not samples:
        raise ValueError("Tidak ada gambar yang memenuhi syarat pengujian.")
    folder = run_folder("testing")
    tables = evaluate(samples, reader, configs, folder / "images", progress)
    summaries = [metrics(rows, name, model["training_count"]) for name, rows in tables.items()]
    details = [{"Metode/Konfigurasi": name, **row} for name, rows in tables.items() for row in rows]
    csv_file(folder / "testing_details.csv", details)
    csv_file(folder / "testing_summary.csv", summaries)
    csv_file(folder / "method_comparison.csv", summaries)
    json_file(folder / "run.json", {"training_run": model["run"], "kind": kind, "configurations": configs,
                                        "ccl_calibration_run": calibration_run})
    plot_results(folder / "plots", tables, summaries)
    return folder, summaries, details


def test(path=DATASET, progress=None):
    model = load_model()
    if file_hash(path) != model["dataset_sha256"]:
        raise ValueError("Dataset berubah sejak training. Jalankan kalibrasi yang sesuai terlebih dahulu.")
    manifest_path = RESULTS / "training" / model["run"] / "dataset_manifest.csv"
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        samples = [{**r, "gt": int(float(r["gt"]))} for r in csv.DictReader(handle) if r["split"] == "testing"]
    configs = dict(zip(METHODS, ((False, DEFAULT_PARAMS), (True, DEFAULT_PARAMS), (True, model["parameters"]))))
    with zipfile.ZipFile(path) as archive:
        return save_testing(samples, lambda s: archive.read(s["member"]), model, configs, progress)


def experiment_ccl(path=DATASET, progress=None):
    """Tune CCL alone using the base model's frozen calibration split."""
    model = load_model()
    if file_hash(path) != model["dataset_sha256"]:
        raise ValueError("Arsip berbeda dari dataset kalibrasi yang tersimpan.")
    manifest = RESULTS / "training" / model["run"] / "dataset_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        samples = list(csv.DictReader(handle))
    groups = {}
    for split in ("training", "testing"):
        groups[split] = [{**row, "gt": int(float(row["gt"]))} for row in samples if row["split"] == split]
        if not groups[split]:
            raise ValueError(f"Tidak ada sampel pada bagian {split}.")
    baseline = dict(model["parameters"])
    candidates = {f"CCL {coverage:.0%}": (True, {**baseline, "ccl_min_coverage": coverage})
                  for coverage in (0.10, 0.20, 0.35)}
    folder = run_folder("ccl_calibration")
    with zipfile.ZipFile(path) as archive:
        reader = lambda sample: archive.read(sample["member"])
        report = lambda phase: (lambda done, total, name: progress(done, total, f"{phase} | {name}")) if progress else None
        tables = evaluate(groups["training"], reader, {METHODS[2]: (True, baseline), **candidates},
                          progress=report("Kalibrasi CCL"))
        scores = [metrics(rows, name, len(groups["training"]), calibration=True) for name, rows in tables.items()]
        score_rows = {score["Metode/Konfigurasi"]: score for score in scores}
        eligible = [score_rows[name] for name in candidates if score_rows[name]["MAE"] is not None]
        csv_file(folder / "tuning_history.csv", scores)
        csv_file(folder / "calibration_details.csv",
                 [{"Metode/Konfigurasi": name, **row} for name, rows in tables.items() for row in rows])
        if not eligible:
            raise ValueError("Kalibrasi CCL tidak menghasilkan pasangan evaluasi valid.")
        winner = min(eligible, key=lambda score: (-score["Jumlah Sampel Valid"], -score["Berhasil"],
                                                  score["MAE"], score["RMSE"]))
        params = candidates[winner["Metode/Konfigurasi"]][1]
        json_file(folder / "selection.json", {"base_run": model["run"], "parameters": params,
                                             "winner": winner, "thresholds": [0.10, 0.20, 0.35]})
        configs = {METHODS[2]: (True, baseline), "Calibrated + CCL": (True, params)}
        return save_testing(groups["testing"], reader, model, configs, report("Uji CCL"),
                            kind="ccl", calibration_run=folder.name)


def test_uploads(files, progress=None):
    model = load_model()
    images, annotations, excluded = {}, defaultdict(list), []
    for name, data in files:
        if Path(name).suffix.casefold() == ".zip":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                entries = [(path.name, archive.read(item)) for item, path in zip_members(archive)]
        else:
            entries = [(Path(name).name, data)]
        for filename, raw in entries:
            path = Path(filename)
            if path.suffix.casefold() == ".json":
                annotations[path.stem.casefold()].append(raw)
            elif path.suffix.casefold() in EXTS:
                images.setdefault(hashlib.sha256(raw).hexdigest(), (filename, raw))
    samples = []
    known_pixels, known_names = set(model["internal_pixels"]), set(model["internal_names"])
    for digest, (name, raw) in images.items():
        stem = Path(name).stem.casefold()
        try:
            image = decode(raw)
        except cv2.error:
            image = None
        if stem in known_names or (image is not None and fingerprint(image) in known_pixels):
            excluded.append(name)
            continue
        matches = annotations[stem]
        gt = None
        note = ""
        if matches:
            try:
                counts = {read_annotation(raw, stem) for raw in matches}
                if len(counts) == 1:
                    gt = counts.pop()
                else:
                    note = "Anotasi bertentangan"
            except (ValueError, TypeError, OverflowError) as exc:
                note = str(exc)
        samples.append({"member": digest, "name": name, "gt": gt, "annotation_note": note})
    folder, summaries, details = save_testing(
        samples, lambda s: images[s["member"]][1], model, {METHODS[-1]: (True, model["parameters"])},
        progress, kind="upload")
    json_file(folder / "excluded.json", excluded)
    return folder, summaries, details
