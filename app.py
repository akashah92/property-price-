# app.py
import os
import urllib.parse
from base64 import b64encode
from io import BytesIO

import pandas as pd
import pickle
import streamlit as st
from rapidfuzz import process
from sklearn.preprocessing import StandardScaler

# =========================
# ====== LOAD ARTIFACTS ===
# =========================
@st.cache_resource
def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

scaler: StandardScaler = load_pickle('scaler.pkl')
current_model = load_pickle('best_model.pkl')
label_encoders: dict = load_pickle('label_encoders.pkl')
mukim_skim_map: pd.DataFrame = load_pickle('mukim_skim_map.pkl')

# =========================
# ====== ENCODING HELP ====
# =========================
# Build uppercase->original class maps for case-insensitive matching
ENCODER_CASEMAP = {}
for col, le in label_encoders.items():
    ENCODER_CASEMAP[col] = {c.upper(): c for c in list(le.classes_)}

def _closest_label_upper(upper_value: str, upper_choices: list[str], score_cutoff: int = 85):
    """Fuzzy-match uppercase value against uppercase choices."""
    if upper_value in upper_choices:
        return upper_value
    match = process.extractOne(upper_value, upper_choices)
    if match and match[1] >= score_cutoff:
        return match[0]
    return None

def apply_label_encoders(df: pd.DataFrame,
                         encoders: dict,
                         enc_case_maps: dict,
                         score_cutoff: int = 85) -> pd.DataFrame:
    """Map text -> original class (case-insensitive, fuzzy), then transform with saved encoders."""
    out = df.copy()
    for col, le in encoders.items():
        if col not in out.columns:
            continue
        ser_up = out[col].astype(str).fillna("").str.upper()
        upper_choices = list(enc_case_maps[col].keys())
        mapped_original = []
        for val in ser_up:
            best_up = _closest_label_upper(val, upper_choices, score_cutoff)
            if best_up is None:
                best_up = upper_choices[0]  # deterministic fallback
            mapped_original.append(enc_case_maps[col][best_up])
        out[col] = le.transform(pd.Series(mapped_original, index=out.index))
    return out

def ensure_model_columns(df: pd.DataFrame, scaler_obj: StandardScaler) -> pd.DataFrame:
    """Reindex to training schema & coerce numerics (adds any missing columns with 0)."""
    expected = list(getattr(scaler_obj, "feature_names_in_", []))
    if not expected:
        raise ValueError("Scaler tiada 'feature_names_in_'. Sila simpan semula scaler.")
    df2 = df.reindex(columns=expected, fill_value=0)
    df2 = df2.apply(pd.to_numeric, errors='coerce').fillna(0)
    return df2

def safe_predict(df_for_model: pd.DataFrame) -> pd.Series:
    """Scale -> Predict."""
    Xs = scaler.transform(df_for_model)
    preds = current_model.predict(Xs)
    return pd.Series(preds, index=df_for_model.index)

# =================================
# ====== BACKGROUND (PERSIST) =====
# =================================
def set_persistent_bg():
    """
    Tetapkan latar belakang dari fail 'background.jpg'
    yang mesti ada dalam folder sama dengan app.py
    """
    bg_path = "background.jpg"   # <- letakkan fail ini dalam folder yang sama
    if not os.path.exists(bg_path):
        return  # jika tiada fail, app tetap berjalan tanpa latar

    with open(bg_path, "rb") as f:
        encoded = b64encode(f.read()).decode()

    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpeg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    .block-container {{
        background: rgba(255,255,255,0.88);
        border-radius: 16px;
        padding: 1.25rem;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# =========================
# ====== MAP HELPERS ======
# =========================
JOHOR_DISTRICTS = {
    "BATU PAHAT", "JOHOR BAHRU", "KLUANG", "KOTA TINGGI",
    "KULAI", "MERSING", "MUAR", "PONTIAN", "SEGAMAT", "TANGKAK"
}

def is_in_johor(daerah: str, df_map: pd.DataFrame) -> bool:
    """
    Tunjuk peta hanya untuk Johor.
    1) Jika ada lajur STATE, semak STATE == 'JOHOR' untuk baris daerah itu.
    2) Jika tiada, semak DAERAH1 dalam senarai daerah Johor.
    """
    if "STATE" in df_map.columns:
        try:
            rows = df_map[df_map.get("DAERAH1", "").astype(str).str.upper() == str(daerah).upper()]
            if not rows.empty:
                states = rows["STATE"].astype(str).str.upper().unique().tolist()
                return any(s == "JOHOR" for s in states)
        except Exception:
            pass
    return str(daerah).upper() in JOHOR_DISTRICTS

def has_coord_columns(df: pd.DataFrame):
    for la, lo in [("LAT", "LON"), ("lat", "lon"), ("latitude", "longitude"), ("Lat", "Lon")]:
        if la in df.columns and lo in df.columns:
            return la, lo
    return None, None

def get_coords_for_selection(df_map: pd.DataFrame, mukim: str, skim: str):
    la_col, lo_col = has_coord_columns(df_map)
    if la_col is None:
        return None
    sel = df_map[(df_map["MUKIM1"] == mukim) & (df_map["SKIM"] == skim)]
    if sel.empty:
        return None
    try:
        lat = float(sel.iloc[0][la_col]); lon = float(sel.iloc[0][lo_col])
        return lat, lon
    except Exception:
        return None

def build_place_query(skim: str, mukim: str, daerah: str, negeri: str = "Johor"):
    parts = [str(skim), str(mukim), str(daerah), negeri, "Malaysia"]
    parts = [p for p in parts if p and p.lower() != 'nan']
    return ", ".join(parts)

def gmaps_embed_url(query: str):
    q = urllib.parse.quote_plus(query)
    return f"https://www.google.com/maps?q={q}&output=embed"

def gmaps_open_url(query: str):
    q = urllib.parse.quote_plus(query)
    return f"https://www.google.com/maps/search/?api=1&query={q}"

# =========================
# ====== STREAMLIT UI =====
# =========================
st.set_page_config(page_title="Serviced Apartment Price Estimator", layout="wide")
set_persistent_bg()  # <-- latar belakang kekal
st.title("Serviced Apartment Price Estimator")

tab1, tab2, tab3 = st.tabs(["Single Prediction", "Bulk Prediction", "Model Info"])

# ==============================
# ====== SINGLE PREDICTION =====
# ==============================
with tab1:
    st.subheader("Single Prediction Mode")
    st.divider()

    daerah1_options = label_encoders['DAERAH1'].classes_.tolist() if 'DAERAH1' in label_encoders else ['JOHOR BAHRU']
    daerah1 = st.selectbox('DAERAH1', daerah1_options)

    mukim1_options = sorted(mukim_skim_map['MUKIM1'].unique())
    selected_mukim = st.selectbox('MUKIM1', mukim1_options)

    skim_options = sorted(mukim_skim_map[mukim_skim_map['MUKIM1'] == selected_mukim]['SKIM'].unique())
    selected_skim = st.selectbox('SKIM', skim_options)

    # ===== Peta auto: hanya Johor =====
    if selected_skim and selected_mukim and daerah1 and is_in_johor(daerah1, mukim_skim_map):
        place = build_place_query(selected_skim, selected_mukim, daerah1, "Johor")
        coords = get_coords_for_selection(mukim_skim_map, selected_mukim, selected_skim)
        colA, colB = st.columns([3, 2])
        with colA:
            st.markdown(f"**Lokasi (carian):** {place}")
            st.components.v1.iframe(gmaps_embed_url(place), height=420)
        with colB:
            st.link_button("Buka di Google Maps", gmaps_open_url(place), use_container_width=True)
            if coords is not None:
                st.markdown("**Marker (koordinat dari data):**")
                try:
                    st.map(pd.DataFrame([{"lat": coords[0], "lon": coords[1]}]), zoom=14)
                except Exception:
                    pass
    else:
        st.caption("Peta tidak dipaparkan kerana lokasi bukan Johor atau maklumat belum lengkap.")

    # ===== Input lain =====
    tkt_dinilai = st.number_input('Tingkat Dinilai (TKT_DINILAI)', min_value=1, max_value=100, value=1)
    luas_lot_bgn = st.number_input('Luas Bangunan (LUAS_LOT_BGN)', min_value=1.0, max_value=10000.0, step=1.0, value=200.0)
    bilik_tdr = st.number_input('Bilangan Bilik Tidur (BILIK_TDR)', min_value=1, max_value=10, value=3)

    if 'JENIS_PEGANGAN' in label_encoders:
        jenis_choices = list(label_encoders['JENIS_PEGANGAN'].classes_)
    else:
        jenis_choices = ['KEKAL', 'PAJAKAN']
    jenis_pegang = st.selectbox('Jenis Pegangan (JENIS_PEGANGAN)', jenis_choices)

    # Tahun Nilai: 2022–2026
    year = st.number_input('Tahun Nilai (year)', min_value=2022, max_value=2026, value=2024)

    estimate = st.button('Estimate Price', type="primary", use_container_width=True)
    if estimate:
        data = pd.DataFrame([{
            'DAERAH1': daerah1,
            'SKIM': selected_skim,
            'MUKIM1': selected_mukim,
            'TKT_DINILAI': tkt_dinilai,
            'LUAS_LOT_BGN': luas_lot_bgn,
            'BILIK_TDR': bilik_tdr,
            'JENIS_PEGANGAN': jenis_pegang,
            'year': year
        }])

        data_enc = apply_label_encoders(data, label_encoders, ENCODER_CASEMAP, score_cutoff=85)
        data_model = ensure_model_columns(data_enc, scaler)  # jika model asal ada 'month', ia akan ditambah sebagai 0
        preds = safe_predict(data_model)
        st.success(f"💰 Anggaran Harga: **RM {preds.iloc[0]:,.2f}**")

# ==========================
# ====== BULK PREDICT ======
# ==========================
with tab2:
    st.subheader("Bulk Prediction")
    file = st.file_uploader("Upload CSV or Excel File", type=["csv", "xls", "xlsx"])

    if file:
        try:
            df_raw = pd.read_csv(file) if file.name.lower().endswith('.csv') else pd.read_excel(file)
        except Exception as e:
            st.error(f"Error loading file: {e}")
            df_raw = None

        if df_raw is not None:
            st.caption("Preview of uploaded data (first 5 rows)")
            st.dataframe(df_raw.head())

            # Pastikan 'year' 2022–2026
            if 'year' in df_raw.columns:
                invalid_mask = ~df_raw['year'].between(2022, 2026, inclusive='both')
                if int(invalid_mask.sum()) > 0:
                    st.warning("Terdapat rekod 'year' di luar julat 2022–2026. Nilai akan diclip.")
                    df_raw.loc[df_raw['year'] < 2022, 'year'] = 2022
                    df_raw.loc[df_raw['year'] > 2026, 'year'] = 2026
            else:
                st.info("Tiada kolum 'year' ditemui; menambah 'year' = 2024.")
                df_raw['year'] = 2024

            # Simpan NILAI_LPR sebelum transform
            nilai_lpr = pd.to_numeric(df_raw.get('NILAI_LPR', pd.Series([None] * len(df_raw))), errors='coerce')

            # Encode → align → predict
            df_enc = apply_label_encoders(df_raw, label_encoders, ENCODER_CASEMAP, score_cutoff=85)
            df_model = ensure_model_columns(df_enc, scaler)
            preds = safe_predict(df_model)

            # Output
            df_out = df_raw.copy()
            df_out['Predicted_Value'] = preds.values
            df_out['NILAI_LPR'] = nilai_lpr
            denom = df_out['NILAI_LPR'].replace(0, pd.NA)
            df_out['Percentage_Change'] = ((df_out['Predicted_Value'] - df_out['NILAI_LPR']) / denom) * 100
            df_out['Sample_Number'] = range(1, len(df_out) + 1)

            st.dataframe(df_out[['Sample_Number', 'year', 'NILAI_LPR', 'Predicted_Value', 'Percentage_Change']])

            total_lpr = df_out['NILAI_LPR'].sum(skipna=True)
            total_pred = df_out['Predicted_Value'].sum(skipna=True)
            st.markdown(f"**Total NILAI_LPR:** RM {total_lpr:,.2f}")
            st.markdown(f"**Total Predicted Value:** RM {total_pred:,.2f}")
            if pd.notna(total_lpr) and total_lpr != 0:
                overall_pct = ((total_pred - total_lpr) / total_lpr) * 100
                st.markdown(f"**Overall Percentage Change:** {overall_pct:.2f}%")

            # Muat turun
            csv_data = df_out.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download CSV", data=csv_data, file_name="prediction_results.csv", mime="text/csv")

            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
                df_out.to_excel(writer, index=False, sheet_name='Predictions')
            st.download_button(
                "📥 Download Excel",
                data=buffer.getvalue(),
                file_name="prediction_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

# ==========================
# ====== MODEL INFO ========
# ==========================
with tab3:
    st.subheader("Model Information")
    st.markdown("""
    - **Model Type:** Random Forest Regressor  
    - **Scaler Used:** StandardScaler  
    - **Inputs:** Atribut hartanah terpilih  
    - **Output:** Anggaran harga jualan servis apartmen
    """)
    if hasattr(current_model, "feature_importances_"):
        try:
            cols = list(getattr(scaler, "feature_names_in_", []))
            fi = pd.Series(current_model.feature_importances_, index=cols).sort_values(ascending=False)
            st.write("Top 10 Feature Importances:")
            st.dataframe(fi.head(10).reset_index(names=['Feature']).rename(columns={0: 'Importance'}))
        except Exception:
            pass
