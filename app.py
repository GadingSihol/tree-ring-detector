import streamlit as st

# KONFIGURASI HALAMAN & UI/UX (DARK MINIMALIST THEME)
st.set_page_config(
    page_title="Tree Ring Detector & Age Estimator",
    page_icon="🌲",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #121212;
        color: #E0E0E0;
    }
    section[data-testid="stSidebar"] {
        background-color: #1A1A1A;
        border-right: 1px solid #2C2C2C;
    }
    div[data-testid="stMetric"] {
        background-color: #1B2520;
        border: 1px solid #344D40;
        padding: 14px 18px;
        border-radius: 10px;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)



import json
from zipfile import BadZipFile
import pandas as pd

from research import DATASET, MODEL, RESULTS, experiment_ccl, inventory, load_model, test, test_uploads, train
from detector import REMBG_AVAILABLE


@st.cache_data
def dataset_information(path, modified):
    return inventory(path)[1]


def progress_handler(initial):
    bar = st.progress(0, text=initial)
    return lambda done, total, name: bar.progress(done / total, text=f"{done}/{total} | {name}")


def saved_testing(mode):
    kind = {"Dataset Google lokal": "research", "Upload gambar atau ZIP": "upload",
            "Eksperimen CCL": "ccl"}[mode]
    for folder in sorted((RESULTS / "testing").glob("*"), reverse=True):
        metadata = folder / "run.json"
        summary = folder / "testing_summary.csv"
        details = folder / "testing_details.csv"
        if not all(path.is_file() for path in (metadata, summary, details)):
            continue
        if json.loads(metadata.read_text(encoding="utf-8")).get("kind") == kind:
            return folder, pd.read_csv(summary).to_dict("records"), pd.read_csv(details).to_dict("records")
    return None


def show_accuracy(scores):
    exact = "Exact Match Rate (%)"
    tolerance = "Tolerance ±1 (%)"
    selected = scores.iloc[-1]
    st.subheader(str(selected["Metode/Konfigurasi"]))
    for column, (label, key, percent) in zip(st.columns(5), (
        ("Exact Match", exact, True), ("Toleransi ±1", tolerance, True),
        ("MAE", "MAE", False), ("RMSE", "RMSE", False), ("MAPE", "MAPE (%)", True),
    )):
        value = selected[key]
        column.metric(label, f"{value:.2f}{'%' if percent else ''}" if pd.notna(value) else "—")
    bars = scores.melt(id_vars="Metode/Konfigurasi", value_vars=[exact, tolerance],
                      var_name="Metrik", value_name="Persentase").dropna(subset=["Persentase"])
    if bars.empty:
        st.info("Grafik akurasi membutuhkan prediksi dengan ground truth yang valid.")
        return
    bars["Metrik"] = bars["Metrik"].map({exact: "Exact Match", tolerance: "Toleransi ±1"})
    order = scores["Metode/Konfigurasi"].tolist()
    st.subheader("Perbandingan akurasi")
    st.vega_lite_chart(bars, {
        "height": max(145, len(order) * 75),
        "mark": {"type": "bar", "cornerRadiusEnd": 4},
        "encoding": {
            "y": {"field": "Metode/Konfigurasi", "type": "nominal", "sort": order,
                  "title": None, "axis": {"labelLimit": 300}},
            "yOffset": {"field": "Metrik"},
            "x": {"field": "Persentase", "type": "quantitative", "title": "Persentase (%)",
                  "scale": {"domain": [0, 100]}},
            "color": {"field": "Metrik", "type": "nominal", "title": None,
                      "scale": {"domain": ["Exact Match", "Toleransi ±1"], "range": ["#55CE98", "#86AFFF"]}},
            "tooltip": [{"field": "Metode/Konfigurasi"}, {"field": "Metrik"},
                        {"field": "Persentase", "type": "quantitative", "format": ".2f"}],
        },
    }, use_container_width=True)
    st.caption("Exact Match berarti hitungan sama persis. Toleransi ±1 menerima selisih maksimal satu cincin.")


def show_testing(result):
    folder, scores, rows = result
    st.caption(f"Run pengujian {folder.name}")
    table = pd.DataFrame(scores)
    show_accuracy(table)
    with st.expander("Lihat tabel ringkasan dan detail pengujian"):
        st.dataframe(table)
        st.dataframe(pd.DataFrame(rows).drop(columns="Panel", errors="ignore"))
    panels = [row for row in rows if isinstance(row.get("Panel"), str) and row["Panel"]]
    if panels:
        index = st.selectbox("Pilih gambar hasil", range(len(panels)), format_func=lambda i:
                             f"{panels[i]['Nama File']} | {panels[i]['Metode/Konfigurasi']}")
        st.image(panels[index]["Panel"])
    for name in ("testing_summary.csv", "testing_details.csv", "method_comparison.csv"):
        st.download_button(f"Unduh {name}", (folder / name).read_bytes(), name, "text/csv")


def main():
    st.title("Tree Ring Detector & Age Estimator")
    if not REMBG_AVAILABLE:
        st.sidebar.caption("Segmentasi HSV aktif. Model rembg lokal belum tersedia.")
    page = st.sidebar.radio("Bagian penelitian", (
        "Dataset Information", "Training / Calibration", "Testing / Evaluation"))
    try:
        if page == "Dataset Information":
            st.write(f"Arsip lokal: {DATASET.name}")
            summary_path = RESULTS / "dataset" / "dataset_summary.csv"
            if summary_path.is_file():
                st.dataframe(pd.read_csv(summary_path))
            elif st.button("Validasi dataset"):
                st.dataframe(pd.DataFrame(dataset_information(str(DATASET), DATASET.stat().st_mtime_ns)))
            else:
                st.info("Validasi dataset untuk menampilkan jumlah gambar dan anotasi.")
        elif page == "Training / Calibration":
            st.caption("Kalibrasi pada gambar asli UruDendro4 dengan ground truth valid.")
            if st.button("Run Training"):
                st.session_state["training_run"] = train(progress=progress_handler("Memvalidasi arsip dan anotasi dataset..."))
            if "training_run" in st.session_state:
                folder, model, scores = st.session_state["training_run"]
                st.success("Parameter disimpan di results/training/best_params.json")
                with st.expander("Lihat parameter kalibrasi"):
                    st.json(model["parameters"])
                st.dataframe(pd.DataFrame(scores))
                st.download_button("Unduh tuning_history.csv", (folder / "tuning_history.csv").read_bytes(),
                                   "tuning_history.csv", "text/csv")
            elif MODEL.is_file():
                model = load_model()
                st.caption(f"Parameter aktif dari run {model['run']}")
                with st.expander("Lihat parameter kalibrasi"):
                    st.json(model["parameters"])
        else:
            if not MODEL.is_file():
                st.info("Jalankan Training / Calibration terlebih dahulu.")
                return
            model = load_model()
            st.caption(f"Parameter dikunci dari run {model['run']}.")
            mode = st.radio("Sumber uji", ("Dataset Google lokal", "Upload gambar atau ZIP", "Eksperimen CCL"))
            images = []
            if mode == "Upload gambar atau ZIP":
                images = st.file_uploader("Unggah gambar, ZIP, dan JSON pasangan",
                                          type=["jpg", "jpeg", "png", "zip", "json"],
                                          accept_multiple_files=True)
            if mode == "Eksperimen CCL":
                st.caption("Pilih ambang CCL pada UruDendro4, lalu bandingkan dua metode pada set Google.")
            if st.button("Run Testing", disabled=mode == "Upload gambar atau ZIP" and not images):
                progress = progress_handler("Menyiapkan gambar uji dan parameter...")
                st.session_state[mode] = (
                    experiment_ccl(progress=progress) if mode == "Eksperimen CCL"
                    else test(progress=progress) if mode == "Dataset Google lokal"
                    else test_uploads([(f.name, f.getvalue()) for f in images], progress))
            result = st.session_state.get(mode) or saved_testing(mode)
            if result:
                report_model = json.loads((result[0] / "run.json").read_text(encoding="utf-8"))
                st.caption(f"Kalibrasi yang dipakai pada laporan: {report_model['training_run']}")
                show_testing(result)
    except (ValueError, OSError, BadZipFile) as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
