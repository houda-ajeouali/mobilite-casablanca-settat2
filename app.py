# -*- coding: utf-8 -*-
"""
OBSERVATOIRE DE LA MOBILITÉ — CASABLANCA–SETTAT (2021–2025)
============================================================
Application Streamlit / Pandas / Plotly construite sur le fichier :
    mobilite_casa_settat_2021_2025_sources_reelles.csv

Principes (voir section 09 de l'application) :
  * aucune donnée n'est inventée, complétée ou corrigée ;
  * les valeurs 0 d'un réseau non encore en service (Busway avant mars 2024)
    sont conservées dans les colonnes brutes mais EXCLUES des statistiques
    (colonnes d'analyse = NaN) ;
  * les flux de passagers et de véhicules ne sont jamais additionnés entre eux ;
  * les données modélisées (IA) ne sont jamais présentées comme officielles.

Lancement :  streamlit run app.py
"""
from __future__ import annotations

import html
import inspect
import io
import math
import textwrap
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# =============================================================================
# 1. CONSTANTES
# =============================================================================
APP_TITLE = "OBSERVATOIRE DE LA MOBILITÉ — CASABLANCA–SETTAT"
CSV_NAME = "mobilite_casa_settat_2021_2025_sources_reelles.csv"

REQUIRED_COLUMNS = [
    "Date", "Annee", "Mois", "Trimestre", "Segment", "Zone", "Reseau_Km_Reel",
    "Capacite_Infra", "Usagers_ou_Vehicules_Jour_Estime",
    "Indice_Frequentation_Base100", "Temps_Trajet_Moyen_Min",
    "Taux_Saturation_Pct", "Tarif_Moyen_MAD", "Indicateur_Macro_Officiel",
    "Statut_Donnee", "Evenement_Reel_Verifie", "Source_Reference",
]
NUM_COLS = [
    "Annee", "Mois", "Reseau_Km_Reel", "Usagers_ou_Vehicules_Jour_Estime",
    "Indice_Frequentation_Base100", "Temps_Trajet_Moyen_Min",
    "Taux_Saturation_Pct", "Tarif_Moyen_MAD",
]
TEXT_COLS = [c for c in REQUIRED_COLUMNS if c not in NUM_COLS and c != "Date"]

# Libellés des réseaux (valeurs réelles de la colonne « Segment »)
NETWORK_LABELS = {
    "Tramway_Casa": "Tramway de Casablanca",
    "Busway_Casa": "Busway de Casablanca",
    "TNR_Casa_Settat": "Train Casa–Settat",
    "Autoroute_A3_A31": "Autoroutes A3–A31",
}
NETWORK_ORDER = list(NETWORK_LABELS.values())

# Statuts réels de la colonne « Statut_Donnee » -> type simplifié
STATUS_TYPE = {
    "Reelle_Officielle": "Officielle",
    "Modelisee_IA_sur_Reperes_Reels": "Modélisée (IA)",
    "Reelle_Officielle_et_Modelisee_IA": "Mixte",
}
TYPE_ORDER = ["Officielle", "Mixte", "Modélisée (IA)", "Non reconnu"]

MONTHS_FR = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet",
             "Août", "Septembre", "Octobre", "Novembre", "Décembre"]

# Palette : bleu marine, bleu pétrole, turquoise, gris
NAVY, PETROL, TURQ, SLATE, LIGHT = "#0B2545", "#13607A", "#1FB5A8", "#6B7C93", "#EAF0F5"
NETWORK_COLORS = {
    "Tramway de Casablanca": "#0B2545",
    "Busway de Casablanca": "#1FB5A8",
    "Train Casa–Settat": "#3F7CAC",
    "Autoroutes A3–A31": "#8A97A8",
}
FALLBACK_COLORS = ["#13607A", "#5DA9B8", "#4A5D75", "#9FB7C9", "#2C8C99"]
TYPE_COLORS = {
    "Officielle": "#0B2545", "Mixte": "#5DA9B8",
    "Modélisée (IA)": "#B9C6D3", "Non reconnu": "#D9A441",
}

# Registre des indicateurs. La clé = nom de la colonne d'analyse.
INDICATORS = {
    "Flux": dict(label="Flux journalier estimé", unit="usagers ou véhicules / jour", dec=0),
    "Indice": dict(label="Indice de fréquentation (base 100 propre au réseau)", unit="indice", dec=1),
    "Temps": dict(label="Temps de trajet moyen", unit="min", dec=1),
    "Saturation": dict(label="Taux de saturation", unit="%", dec=1),
    "Tarif": dict(label="Tarif moyen", unit="MAD", dec=1),
    "Km": dict(label="Longueur exploitée du réseau", unit="km", dec=1),
}
INDICATOR_SOURCE_COL = {
    "Flux": "Usagers_ou_Vehicules_Jour_Estime",
    "Indice": "Indice_Frequentation_Base100",
    "Temps": "Temps_Trajet_Moyen_Min",
    "Saturation": "Taux_Saturation_Pct",
    "Tarif": "Tarif_Moyen_MAD",
    "Km": "Reseau_Km_Reel",
}
FILTER_KEYS = ["f_years", "f_start", "f_end", "f_quarters", "f_months", "f_networks",
               "f_zones", "f_status", "f_types", "f_phases", "f_indicator"]


# =============================================================================
# 2. OUTILS DE FORMATAGE
# =============================================================================
def fnum(x, dec: int = 0) -> str:
    """Nombre au format français (espace fine, virgule décimale)."""
    if x is None or pd.isna(x):
        return "n.d."
    return f"{x:,.{dec}f}".replace(",", "\u202f").replace(".", ",")


def fpct(x, dec: int = 1, signed: bool = True) -> str:
    if x is None or pd.isna(x):
        return "n.d."
    s = f"{x:+,.{dec}f}" if signed else f"{x:,.{dec}f}"
    return s.replace(",", "\u202f").replace(".", ",") + " %"


def fmonth(ts) -> str:
    if ts is None or pd.isna(ts):
        return "n.d."
    return f"{MONTHS_FR[ts.month - 1].lower()} {ts.year}"


def esc(x) -> str:
    return html.escape(str(x))


def order_nets(names) -> list:
    names = list(dict.fromkeys(names))
    known = [n for n in NETWORK_ORDER if n in names]
    return known + sorted(n for n in names if n not in NETWORK_ORDER)


def color_map(names) -> dict:
    cmap, k = {}, 0
    for n in order_nets(names):
        if n in NETWORK_COLORS:
            cmap[n] = NETWORK_COLORS[n]
        else:
            cmap[n] = FALLBACK_COLORS[k % len(FALLBACK_COLORS)]
            k += 1
    return cmap


def flux_type_of(segment: str) -> str:
    s = str(segment).lower()
    return "Véhicules" if ("autoroute" in s or "a3" in s or "a31" in s) else "Passagers"


def unit_for(ind: str, frame: pd.DataFrame | None = None) -> str:
    """Unité d'un indicateur ; pour le flux, déduite du type de réseau."""
    if ind == "Flux" and frame is not None and not frame.empty:
        types = frame["Type_Flux"].dropna().unique()
        if len(types) == 1:
            return "véhicules / jour" if types[0] == "Véhicules" else "passagers / jour"
        return "passagers ou véhicules / jour (unités différentes)"
    return INDICATORS[ind]["unit"]


# =============================================================================
# 3. CHARGEMENT, VALIDATION ET PRÉPARATION DES DONNÉES
# =============================================================================
def read_csv_flexible(content: bytes) -> pd.DataFrame:
    """Lit un CSV (séparateur et encodage auto-détectés)."""
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(content), sep=None, engine="python", encoding=enc)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise ValueError(f"Lecture impossible : {last_err}")


@st.cache_data(show_spinner=False)
def read_csv_cached(content: bytes) -> pd.DataFrame:
    return read_csv_flexible(content)


def to_num(s: pd.Series) -> pd.Series:
    """Conversion numérique robuste (virgule décimale, espaces)."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = (s.astype("object").map(lambda v: v if isinstance(v, str) else (np.nan if pd.isna(v) else str(v)))
         .astype("object"))
    t = t.map(lambda v: v.replace("\u00a0", "").replace(" ", "").replace(",", ".") if isinstance(v, str) else v)
    return pd.to_numeric(t, errors="coerce")


def check_structure(df: pd.DataFrame) -> list[str]:
    """Retourne la liste des colonnes obligatoires manquantes."""
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def prepare(raw: pd.DataFrame, origin: str) -> tuple[pd.DataFrame, list[str]]:
    """
    Nettoie et enrichit le jeu de données SANS altérer les valeurs observées.
    Les colonnes brutes sont conservées ; des colonnes d'analyse (Flux, Indice,
    Temps, Saturation, Tarif, Km) sont dérivées. Elles valent NaN pour les mois
    où le réseau n'est pas exploité (0 simultané de flux, temps et saturation)
    et pour les valeurs négatives (invalides).
    """
    notes: list[str] = []
    df = raw.loc[:, REQUIRED_COLUMNS].copy()

    for c in TEXT_COLS:
        s = df[c].astype("object")
        s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
        df[c] = s.map(lambda v: np.nan if (isinstance(v, str) and v == "") else v)

    # --- Dates (format attendu AAAA-MM) ------------------------------------
    dstr = df["Date"].map(lambda v: v if isinstance(v, str)
                          else (v.strftime("%Y-%m") if hasattr(v, "strftime") else np.nan)).str.strip()
    dt = pd.to_datetime(dstr, format="%Y-%m", errors="coerce")
    if dt.isna().any():
        alt = pd.to_datetime(dstr, format="mixed", errors="coerce")
        dt = dt.fillna(alt.dt.to_period("M").dt.to_timestamp())

    # --- Numériques ----------------------------------------------------------
    for c in NUM_COLS:
        df[c] = to_num(df[c])

    # --- Cohérence période (avant toute complétion) ----------------------
    trim_calc = "T" + (((dt.dt.month - 1) // 3) + 1).astype("Int64").astype(str)
    coherent = (df["Annee"] == dt.dt.year) & (df["Mois"] == dt.dt.month) & (df["Trimestre"] == trim_calc)

    bad_rows = dt.isna() | df["Segment"].isna()
    if bad_rows.any():
        notes.append(f"{int(bad_rows.sum())} ligne(s) écartée(s) : date illisible ou réseau (Segment) absent.")
    keep = ~bad_rows
    df = df.loc[keep].copy()
    dt, coherent, trim_calc = dt.loc[keep], coherent.loc[keep], trim_calc.loc[keep]

    df["Date"] = dt
    df["Periode_Coherente"] = coherent.fillna(False).astype(bool)
    df["Annee"] = df["Annee"].fillna(df["Date"].dt.year).astype(int)
    df["Mois"] = df["Mois"].fillna(df["Date"].dt.month).astype(int)
    df["Trimestre"] = df["Trimestre"].fillna(trim_calc)
    df["Zone"] = df["Zone"].fillna("Non renseignée")
    df["Statut_Donnee"] = df["Statut_Donnee"].fillna("Non renseigné")
    df["Fin_Mois"] = df["Date"] + pd.offsets.MonthEnd(0)

    # --- Colonnes dérivées ---------------------------------------------------
    df["Reseau"] = df["Segment"].map(NETWORK_LABELS)
    df["Reseau"] = df["Reseau"].fillna(df["Segment"].astype(str).str.replace("_", " "))
    df["Type_Flux"] = df["Segment"].map(flux_type_of)
    df["Unite_Flux"] = np.where(df["Type_Flux"] == "Véhicules", "véhicules/jour", "passagers/jour")
    df["Type_Donnee"] = df["Statut_Donnee"].map(STATUS_TYPE).fillna("Non reconnu")
    df["Origine"] = origin

    flux, temps, sat = (df["Usagers_ou_Vehicules_Jour_Estime"], df["Temps_Trajet_Moyen_Min"],
                        df["Taux_Saturation_Pct"])
    hors = flux.eq(0) & temps.eq(0) & sat.eq(0)
    df["En_Service"] = ~hors
    df["Phase"] = np.where(df["En_Service"], "En service", "Hors exploitation (travaux)")

    n_neg = 0
    for key, src in INDICATOR_SOURCE_COL.items():
        v = df[src].copy()
        neg = v < 0
        n_neg += int(neg.sum())
        v = v.mask(neg)
        if key != "Km":                       # le linéaire 0 km reste une valeur valide
            v = v.where(df["En_Service"])
        df[key] = v
    if n_neg:
        notes.append(f"{n_neg} valeur(s) négative(s) jugée(s) invalide(s) : exclue(s) des calculs (NaN).")

    # --- Capacité : extraction numérique à partir du TEXTE de Capacite_Infra ---
    cap = df["Capacite_Infra"].astype("object").map(lambda v: v if isinstance(v, str) else "")
    cap = pd.Series(cap, index=df.index, dtype="object")
    df["Nb_Lignes"] = pd.to_numeric(cap.str.extract(r"(\d+)\s*lignes?", expand=False), errors="coerce")
    df["Nb_Stations"] = pd.to_numeric(cap.str.extract(r"(\d+)\s*stations?", expand=False), errors="coerce")
    df["Voies_par_sens"] = pd.to_numeric(cap.str.extract(r"2\s*x\s*(\d)", expand=False), errors="coerce")
    df["Trains_par_heure"] = pd.to_numeric(cap.str.extract(r"(\d+)\s*trains?\s*/\s*heure", expand=False),
                                           errors="coerce")

    idx = {n: i for i, n in enumerate(NETWORK_ORDER)}
    df["_ordre"] = df["Reseau"].map(idx).fillna(99)
    df = df.sort_values(["Date", "_ordre", "Reseau"]).drop(columns="_ordre").reset_index(drop=True)
    return df, notes


@st.cache_data(show_spinner=False)
def prepare_cached(raw: pd.DataFrame, origin: str):
    return prepare(raw, origin)


def validate_import(raw: pd.DataFrame, existing: pd.DataFrame, filename: str) -> dict:
    """Contrôle un fichier complémentaire. Ne modifie jamais le fichier principal."""
    rep = dict(errors=[], warnings=[], clean=None, n_total=len(raw), n_kept=0)
    if raw.empty:
        rep["errors"].append("Le fichier est vide.")
        return rep
    missing = check_structure(raw)
    if missing:
        rep["errors"].append("Colonnes obligatoires manquantes : " + ", ".join(missing))
        return rep
    try:
        df, notes = prepare(raw, f"Import : {filename}")
    except Exception as exc:  # noqa: BLE001
        rep["errors"].append(f"Fichier illisible ou structure invalide : {exc}")
        return rep
    rep["warnings"].extend(notes)
    if df.empty:
        rep["errors"].append("Aucune ligne exploitable (dates au format AAAA-MM attendues).")
        return rep

    n_inc = int((~df["Periode_Coherente"]).sum())
    if n_inc:
        rep["warnings"].append(f"{n_inc} ligne(s) avec Annee/Mois/Trimestre incohérents avec la Date.")
    unk = sorted(set(df.loc[df["Type_Donnee"] == "Non reconnu", "Statut_Donnee"].astype(str)))
    if unk:
        rep["warnings"].append("Statuts non reconnus (traités comme « Non reconnu », jamais comme officiels) : "
                               + ", ".join(unk))
    new_nets = sorted(set(df["Reseau"]) - set(existing["Reseau"]))
    if new_nets:
        rep["warnings"].append("Nouveaux réseaux (type de flux déduit du nom) : " + ", ".join(new_nets))

    dup_int = df.duplicated(["Date", "Segment"], keep="first")
    if dup_int.any():
        rep["warnings"].append(f"{int(dup_int.sum())} doublon(s) (Date, Segment) internes : première occurrence conservée.")
        df = df.loc[~dup_int]
    keys_exist = set(zip(existing["Date"], existing["Segment"]))
    conflict = pd.Series([(a, b) in keys_exist for a, b in zip(df["Date"], df["Segment"])], index=df.index)
    if conflict.any():
        rep["warnings"].append(f"{int(conflict.sum())} ligne(s) déjà présentes dans les données chargées : "
                               "ignorées (les données existantes restent prioritaires).")
        df = df.loc[~conflict]
    if df.empty:
        rep["errors"].append("Aucune ligne nouvelle à intégrer après contrôle des doublons.")
        return rep
    rep["clean"], rep["n_kept"] = df.reset_index(drop=True), len(df)
    return rep


def combine(main_df: pd.DataFrame, imports: list) -> pd.DataFrame:
    frames = [main_df] + [d for _, d in imports]
    full = pd.concat(frames, ignore_index=True)
    idx = {n: i for i, n in enumerate(NETWORK_ORDER)}
    full["_o"] = full["Reseau"].map(idx).fillna(99)
    return full.sort_values(["Date", "_o", "Reseau"]).drop(columns="_o").reset_index(drop=True)


# =============================================================================
# 4. FILTRES
# =============================================================================
def build_options(df: pd.DataFrame) -> dict:
    return dict(
        years=sorted(int(y) for y in df["Annee"].unique()),
        min_date=df["Date"].min().date(), max_date=df["Date"].max().date(),
        quarters=sorted(df["Trimestre"].dropna().unique().tolist()),
        months=sorted(int(m) for m in df["Mois"].unique()),
        networks=order_nets(df["Reseau"].unique()),
        zones=sorted(df["Zone"].unique().tolist()),
        status=sorted(df["Statut_Donnee"].unique().tolist()),
        types=[t for t in TYPE_ORDER if t in set(df["Type_Donnee"])],
        phases=[p for p in ["En service", "Hors exploitation (travaux)"] if p in set(df["Phase"])],
        indicators=list(INDICATORS),
    )


def default_filters(o: dict) -> dict:
    return {"f_years": list(o["years"]), "f_start": o["min_date"], "f_end": o["max_date"],
            "f_quarters": list(o["quarters"]), "f_months": list(o["months"]),
            "f_networks": list(o["networks"]), "f_zones": list(o["zones"]),
            "f_status": list(o["status"]), "f_types": list(o["types"]),
            "f_phases": list(o["phases"]), "f_indicator": "Saturation"}


def reset_filters() -> None:
    """Callback du bouton de réinitialisation."""
    o = st.session_state.get("_opts")
    if o:
        for k, v in default_filters(o).items():
            st.session_state[k] = v


def init_filters(o: dict) -> None:
    st.session_state["_opts"] = o
    if st.session_state.pop("_reset_pending", False):
        for k in FILTER_KEYS:
            st.session_state.pop(k, None)
    for k, v in default_filters(o).items():
        if k not in st.session_state:
            st.session_state[k] = v
    # Nettoyage des sélections devenues invalides (changement de données)
    for k, opt in [("f_years", o["years"]), ("f_quarters", o["quarters"]), ("f_months", o["months"]),
                   ("f_networks", o["networks"]), ("f_zones", o["zones"]), ("f_status", o["status"]),
                   ("f_types", o["types"]), ("f_phases", o["phases"])]:
        cur = st.session_state[k]
        ok = [v for v in cur if v in opt]
        if len(ok) != len(cur):
            st.session_state[k] = ok if ok else list(opt)
    for k, dflt in [("f_start", o["min_date"]), ("f_end", o["max_date"])]:
        v = st.session_state[k]
        if not isinstance(v, date) or v < o["min_date"] or v > o["max_date"]:
            st.session_state[k] = dflt
    if st.session_state["f_indicator"] not in INDICATORS:
        st.session_state["f_indicator"] = "Saturation"


def current_filters() -> dict:
    return {k: st.session_state[k] for k in FILTER_KEYS}


def apply_filters(df: pd.DataFrame, f: dict) -> pd.DataFrame:
    """Applique TOUS les filtres. Un mois est retenu s'il chevauche la période choisie."""
    start, end = pd.Timestamp(f["f_start"]), pd.Timestamp(f["f_end"])
    m = (
        df["Annee"].isin(f["f_years"]) & df["Trimestre"].isin(f["f_quarters"])
        & df["Mois"].isin(f["f_months"]) & df["Reseau"].isin(f["f_networks"])
        & df["Zone"].isin(f["f_zones"]) & df["Statut_Donnee"].isin(f["f_status"])
        & df["Type_Donnee"].isin(f["f_types"]) & df["Phase"].isin(f["f_phases"])
        & (df["Fin_Mois"] >= start) & (df["Date"] <= end)
    )
    return df.loc[m].copy()


def active_filter_chips(f: dict, o: dict) -> list[str]:
    """Libellés des filtres qui s'écartent des valeurs par défaut."""
    chips, dflt = [], default_filters(o)

    def differs(k):
        return sorted(f[k]) != sorted(dflt[k])

    if differs("f_years"):
        chips.append("Années : " + ", ".join(str(y) for y in sorted(f["f_years"])))
    if f["f_start"] != dflt["f_start"] or f["f_end"] != dflt["f_end"]:
        chips.append(f"Période : {f['f_start']:%m/%Y} → {f['f_end']:%m/%Y}")
    if differs("f_quarters"):
        chips.append("Trimestres : " + ", ".join(sorted(f["f_quarters"])))
    if differs("f_months"):
        chips.append("Mois : " + ", ".join(MONTHS_FR[m - 1][:4] + "." for m in sorted(f["f_months"])))
    if differs("f_networks"):
        chips.append("Réseaux : " + ", ".join(f["f_networks"]))
    if differs("f_zones"):
        chips.append("Zones : " + ", ".join(f["f_zones"]))
    if differs("f_status"):
        chips.append("Statuts : " + ", ".join(f["f_status"]))
    if differs("f_types"):
        chips.append("Types : " + ", ".join(f["f_types"]))
    if differs("f_phases"):
        chips.append("Phase : " + ", ".join(f["f_phases"]))
    return chips


def render_sidebar(o: dict, n_imports: int) -> None:
    with st.sidebar:
        st.markdown("### 🧭 Filtres")
        st.caption("Tous les filtres s'appliquent à l'ensemble des sections.")
        st.multiselect("Année", o["years"], key="f_years")
        st.markdown("**Période personnalisée**")
        c1, c2 = st.columns(2)
        c1.date_input("Début", min_value=o["min_date"], max_value=o["max_date"], key="f_start")
        c2.date_input("Fin", min_value=o["min_date"], max_value=o["max_date"], key="f_end")
        if st.session_state["f_start"] > st.session_state["f_end"]:
            st.error("La date de début est postérieure à la date de fin.")
        st.multiselect("Trimestre", o["quarters"], key="f_quarters")
        st.multiselect("Mois", o["months"], key="f_months", format_func=lambda m: MONTHS_FR[m - 1])
        st.multiselect("Réseau de transport", o["networks"], key="f_networks")
        st.multiselect("Zone géographique", o["zones"], key="f_zones")
        st.multiselect("Statut de la donnée", o["status"], key="f_status")
        st.multiselect("Type de donnée", o["types"], key="f_types")
        st.multiselect("Phase d'exploitation", o["phases"], key="f_phases")
        st.selectbox("Indicateur à analyser", o["indicators"], key="f_indicator",
                     format_func=lambda k: f"{INDICATORS[k]['label']} ({INDICATORS[k]['unit']})")
        st.caption("L'indicateur choisi pilote les sections 07 (tendances, classement, atypiques) "
                   "et préremplit le comparateur.")
        st.button("↺ Réinitialiser les filtres", on_click=reset_filters, key="btn_reset",
                  **stretch_kw(st.button))
        if n_imports:
            st.success(f"{n_imports} fichier(s) complémentaire(s) intégré(s).")
            st.button("Retirer les imports", on_click=clear_imports, key="btn_clear_imports",
                      **stretch_kw(st.button))
        st.caption("« Statut » et « Type » sont deux lectures de la même colonne dans ce fichier "
                   "(correspondance 1-1) ; elles restent actives pour les fichiers importés.")


def clear_imports() -> None:
    st.session_state["imports"] = []
    st.session_state["_reset_pending"] = True


def integrate_import(name: str, df: pd.DataFrame) -> None:
    st.session_state.setdefault("imports", []).append((name, df))
    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
    st.session_state["_reset_pending"] = True


# =============================================================================
# 5. COMPATIBILITÉ STREAMLIT, STYLE ET COMPOSANTS D'AFFICHAGE
# =============================================================================
def stretch_kw(fn) -> dict:
    """Paramètre de pleine largeur selon la version de Streamlit."""
    params = inspect.signature(fn).parameters
    if "width" in params:
        return {"width": "stretch"}
    if "use_container_width" in params:
        return {"use_container_width": True}
    return {}


def inject_css() -> None:
    st.markdown(f"""
<style>
.stApp {{background: linear-gradient(180deg,#E6EEF4 0%,#EEF3F7 45%,#E4EDF2 100%);
  font-family:"Segoe UI","Inter","Helvetica Neue",Arial,sans-serif; color:#17283B;}}
.block-container {{padding-top:1.4rem; padding-bottom:3rem; max-width:1500px;}}
[data-testid="stSidebar"] {{background:linear-gradient(180deg,{NAVY} 0%,#0F3556 62%,{PETROL} 140%);}}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] .stMarkdown p,[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{color:#DCE9F2 !important;}}
[data-testid="stSidebar"] .stButton>button {{background:{TURQ}; color:{NAVY}; border:0; font-weight:600; border-radius:8px;}}
.hero {{background:linear-gradient(120deg,{NAVY} 0%,{PETROL} 70%,{TURQ} 140%); color:#fff;
  padding:26px 30px; border-radius:16px; margin-bottom:14px; box-shadow:0 4px 18px rgba(11,37,69,.18);}}
.hero h1 {{font-size:1.75rem; margin:0 0 4px 0; letter-spacing:.5px; color:#fff;}}
.hero p {{margin:0; color:#D6E8F0; font-size:1rem;}}
.chips {{margin:6px 0 14px 0;}}
.chip {{display:inline-block; background:#fff; border:1px solid #C9D8E3; color:{NAVY}; border-radius:999px;
  padding:3px 12px; margin:2px 6px 2px 0; font-size:.85rem;}}
.chip.base {{background:{NAVY}; color:#fff; border-color:{NAVY};}}
.kpi {{background:#fff; border-radius:14px; padding:16px 18px; border-left:5px solid {TURQ};
  box-shadow:0 1px 8px rgba(11,37,69,.08); min-height:112px; margin-bottom:10px;}}
.kpi-label {{font-size:.82rem; color:#5B6B7C; text-transform:uppercase; letter-spacing:.6px; font-weight:600;}}
.kpi-value {{font-size:1.9rem; font-weight:700; color:{NAVY}; line-height:1.25;}}
.kpi-sub {{font-size:.82rem; color:#5B6B7C;}}
.sec-title {{font-size:1.45rem; font-weight:700; color:{NAVY}; margin:.4rem 0 0 0;}}
.sec-sub {{color:#5B6B7C; margin:0 0 .8rem 0;}}
.note,.warn {{border-radius:10px; padding:12px 16px; margin:8px 0 14px 0; font-size:.95rem;}}
.note {{background:#E1F1F3; border-left:4px solid {PETROL}; color:#12384A;}}
.warn {{background:#FBF1DC; border-left:4px solid #D9A441; color:#5A4210;}}
[data-testid="stPlotlyChart"] {{background:#fff; border-radius:12px; padding:6px; box-shadow:0 1px 8px rgba(11,37,69,.07);}}
.stTabs [data-baseweb="tab-list"] {{gap:2px; overflow-x:auto;}}
.stTabs [data-baseweb="tab"] {{font-weight:600; color:{PETROL}; padding:8px 14px;}}
@media (max-width:900px){{ .kpi-value{{font-size:1.4rem}} .hero h1{{font-size:1.25rem}} }}
</style>""", unsafe_allow_html=True)


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, sub) in zip(cols, items):
        col.markdown(f'<div class="kpi"><div class="kpi-label">{esc(label)}</div>'
                     f'<div class="kpi-value">{esc(value)}</div><div class="kpi-sub">{esc(sub)}</div></div>',
                     unsafe_allow_html=True)


def section_header(title: str, sub: str) -> None:
    st.markdown(f'<div class="sec-title">{esc(title)}</div><div class="sec-sub">{esc(sub)}</div>',
                unsafe_allow_html=True)


def note(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="{"warn" if warn else "note"}">{text}</div>', unsafe_allow_html=True)


def comments_box(lines: list[str], title: str = "Lecture automatique (calculée sur les données filtrées)") -> None:
    if not lines:
        return
    with st.container(border=True):
        st.markdown(f"**🧠 {title}**")
        for ln in lines:
            st.markdown(f"- {ln}")


FIG_REGISTRY: dict = {}   # réinitialisé à chaque exécution du script


def style_fig(fig: go.Figure, title: str | None = None, height: int = 420, legend_below: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white", height=height, separators=", ",
        font=dict(family="Segoe UI, Inter, Arial, sans-serif", size=13, color="#17283B"),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        margin=dict(l=55, r=25, t=60 if title else 30, b=50),
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=12),
        title=dict(text=title, x=0.01, font=dict(size=16, color=NAVY)) if title else None,
    )
    if legend_below:
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title_text=""))
    fig.update_xaxes(gridcolor="#EDF1F5", zeroline=False)
    fig.update_yaxes(gridcolor="#EDF1F5", zeroline=False)
    return fig


def plot(fig: go.Figure, key: str, title: str | None = None) -> None:
    FIG_REGISTRY[key] = (title or key, fig)
    cfg = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
           "toImageButtonOptions": {"format": "png", "filename": key, "scale": 2}}
    st.plotly_chart(fig, key=key, config=cfg, **stretch_kw(st.plotly_chart))


def show_table(df: pd.DataFrame, key: str, filename: str, download: bool = True, height: int | None = None) -> None:
    kw = dict(hide_index=True, **stretch_kw(st.dataframe))
    if height:
        kw["height"] = height
    st.dataframe(df, **kw)
    if download and not df.empty:
        st.download_button("⬇ CSV du tableau", data=df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                           file_name=filename, mime="text/csv", key=f"dl_{key}")


# =============================================================================
# 6. FONCTIONS D'ANALYSE
# =============================================================================
def series_frame(d: pd.DataFrame, ind: str) -> pd.DataFrame:
    """Observations utilisables pour un indicateur (mois en service, valeur non manquante)."""
    base = d if ind == "Km" else d[d["En_Service"]]
    return base.dropna(subset=[ind])


def annual_table(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    g = frame.groupby(["Reseau", "Annee"]).agg(Valeur=(col, "mean"), n=(col, "count")).reset_index()
    g["Annee"] = g["Annee"].astype(int)
    return g


def add_variations(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    """Variations mensuelles (mois consécutifs uniquement) et annuelles (même mois, N-1)."""
    f = frame.sort_values(["Reseau", "Date"]).copy()
    f["_idx"] = f["Date"].dt.year * 12 + f["Date"].dt.month
    prev = f.groupby("Reseau")[[col, "_idx"]].shift(1)
    consecutive = (f["_idx"] - prev["_idx"]) == 1
    f["MoM_abs"] = np.where(consecutive, f[col] - prev[col], np.nan)
    f["MoM_pct"] = np.where(consecutive & (prev[col] > 0), (f[col] / prev[col] - 1) * 100, np.nan)
    ly = f[["Reseau", "_idx", col]].copy()
    ly["_idx"] = ly["_idx"] + 12
    ly = ly.rename(columns={col: "_ly"}).drop_duplicates(["Reseau", "_idx"])
    f = f.merge(ly, on=["Reseau", "_idx"], how="left")
    f["YoY_pct"] = np.where(f["_ly"] > 0, (f[col] / f["_ly"] - 1) * 100, np.nan)
    f["YoY_abs"] = f[col] - f["_ly"]
    return f.drop(columns=["_idx", "_ly"])


def normalise_first(frame: pd.DataFrame, col: str) -> pd.Series:
    """Valeur / première valeur strictement positive du réseau × 100 (transformation affichée, non stockée)."""
    out = pd.Series(np.nan, index=frame.index)
    for _, g in frame.sort_values("Date").groupby("Reseau"):
        pos = g[col][g[col] > 0]
        if not pos.empty:
            out.loc[g.index] = g[col] / pos.iloc[0] * 100
    return out


def event_near(d: pd.DataFrame, net: str, ts: pd.Timestamp) -> str | None:
    """Événement vérifié du même réseau, le même mois ou le mois précédent."""
    ev = d[(d["Reseau"] == net) & d["Evenement_Reel_Verifie"].notna()]
    ev = ev[(ev["Date"] == ts) | (ev["Date"] == ts - pd.DateOffset(months=1))]
    return None if ev.empty else str(ev.iloc[0]["Evenement_Reel_Verifie"])


def comments_series(frame: pd.DataFrame, ind: str) -> list[str]:
    """Commentaires descriptifs par réseau (niveau, extrêmes, évolution annuelle)."""
    out, dec = [], INDICATORS[ind]["dec"]
    for net in order_nets(frame["Reseau"].unique()):
        s = frame[frame["Reseau"] == net].sort_values("Date")
        if s.empty:
            continue
        unit = unit_for(ind, s)
        imax, imin = s[ind].idxmax(), s[ind].idxmin()
        txt = (f"**{net}** : moyenne {fnum(s[ind].mean(), dec)} {unit} (n = {len(s)} mois) ; "
               f"maximum {fnum(s.loc[imax, ind], dec)} en {fmonth(s.loc[imax, 'Date'])} ; "
               f"minimum {fnum(s.loc[imin, ind], dec)} en {fmonth(s.loc[imin, 'Date'])}.")
        ann = s.groupby("Annee")[ind].agg(["mean", "count"])
        if len(ann) >= 2 and ann["mean"].iloc[0] > 0:
            y0, y1 = ann.index[0], ann.index[-1]
            txt += f" Moyenne annuelle {y0} → {y1} : {fpct((ann['mean'].iloc[-1] / ann['mean'].iloc[0] - 1) * 100)}"
            if ann["count"].iloc[0] < 12 or ann["count"].iloc[-1] < 12:
                txt += f" (années partielles : {int(ann['count'].iloc[0])} et {int(ann['count'].iloc[-1])} mois)"
            txt += "."
        if len(s) < 12:
            txt += " ⚠️ Échantillon inférieur à 12 mois : lecture prudente."
        out.append(txt)
    return out


def comments_breaks(frame: pd.DataFrame, ind: str, d_all: pd.DataFrame) -> list[str]:
    """Plus forte variation mensuelle par réseau ; rapprochement avec un événement vérifié (sans causalité)."""
    out = []
    v = add_variations(frame, ind)
    for net in order_nets(v["Reseau"].unique()):
        s = v[(v["Reseau"] == net) & v["MoM_pct"].notna()]
        if len(s) < 3:
            continue
        r = s.loc[s["MoM_pct"].abs().idxmax()]
        ev = event_near(d_all, net, r["Date"])
        txt = f"**{net}** : plus forte variation mensuelle en {fmonth(r['Date'])} ({fpct(r['MoM_pct'])}, n = {len(s)} variations)."
        if ev:
            txt += f" Elle coïncide avec l'événement vérifié « {ev} » (coïncidence temporelle, pas une preuve de causalité)."
        out.append(txt)
    return out


def detect_outliers(frame: pd.DataFrame, col: str, thr: float, window: int = 5):
    """
    Valeurs atypiques DESCRIPTIVES : écart à la médiane glissante centrée (fenêtre 5 mois),
    score z modifié (MAD). Les ruptures de niveau durables (ouverture d'une ligne) ne sont pas
    des atypiques ; seuls les écarts ponctuels ressortent. Minimum 12 mois par réseau.
    """
    kept, short, constant = [], [], []
    for net, s in frame.sort_values("Date").groupby("Reseau"):
        s = s.dropna(subset=[col]).copy()
        if len(s) < 12:
            short.append(net)
            continue
        med = s[col].rolling(window, center=True, min_periods=3).median()
        res = s[col] - med
        mad = (res - res.median()).abs().median()
        if pd.isna(mad) or mad == 0:
            constant.append(net)
            continue
        s["Residu"] = res
        s["Score_z_modifie"] = 0.6745 * (res - res.median()) / mad
        s["Atypique"] = s["Score_z_modifie"].abs() > thr
        kept.append(s)
    return (pd.concat(kept) if kept else pd.DataFrame()), short, constant


def line_multiples(df: pd.DataFrame, ycol: str, ytitle: str, cmap: dict, key: str, title: str,
                   events: pd.DataFrame | None = None, cols: int = 2, row_h: int = 300) -> None:
    """Petits multiples : un graphique par réseau, axe Y indépendant (unités différentes)."""
    nets = order_nets(df["Reseau"].unique())
    if not nets:
        return
    ncols = min(cols, len(nets))
    nrows = math.ceil(len(nets) / ncols)
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=nets, vertical_spacing=0.16, horizontal_spacing=0.08)
    for i, net in enumerate(nets):
        r, c = divmod(i, ncols)
        sub = df[df["Reseau"] == net].sort_values("Date")
        fig.add_trace(go.Scatter(x=sub["Date"], y=sub[ycol], mode="lines+markers", name=net, showlegend=False,
                                 line=dict(color=cmap[net], width=2.5), marker=dict(size=5),
                                 hovertemplate="%{x|%b %Y} : %{y:,.1f}<extra>" + net + "</extra>"),
                      row=r + 1, col=c + 1)
        if events is not None:
            ev = events[(events["Reseau"] == net)].merge(sub[["Date", ycol]], on="Date", suffixes=("_e", ""))
            if not ev.empty:
                txt = ["<br>".join(textwrap.wrap(str(t), 45)) for t in ev["Evenement_Reel_Verifie"]]
                fig.add_trace(go.Scatter(x=ev["Date"], y=ev[ycol], mode="markers", showlegend=False,
                                         marker=dict(size=11, symbol="diamond", color="#FFFFFF",
                                                     line=dict(width=2, color="#D9A441")),
                                         text=txt, hovertemplate="%{x|%b %Y}<br>%{text}<extra>Événement vérifié</extra>"),
                              row=r + 1, col=c + 1)
    fig.update_yaxes(title_text=ytitle, title_font_size=11)
    style_fig(fig, title, height=140 + nrows * row_h, legend_below=False)
    plot(fig, key, title)


def annual_bars(ann: pd.DataFrame, ind: str, cmap: dict, key: str, title: str, facet: bool = False) -> None:
    ann = ann.copy()
    ann["Année"] = ann["Annee"].astype(str)
    ann["Libellé"] = [fnum(v, INDICATORS[ind]["dec"]) for v in ann["Valeur"]]
    order = order_nets(ann["Reseau"].unique())
    if facet:
        fig = px.bar(ann, x="Année", y="Valeur", color="Reseau", facet_col="Reseau", facet_col_wrap=2,
                     color_discrete_map=cmap, text="Libellé", category_orders={"Reseau": order},
                     hover_data={"n": True, "Valeur": ":,.1f", "Reseau": False, "Libellé": False},
                     facet_row_spacing=0.18)
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_layout(showlegend=False)
        nrows = math.ceil(len(order) / 2)
        style_fig(fig, title, height=140 + 300 * nrows, legend_below=False)
    else:
        fig = px.bar(ann, x="Année", y="Valeur", color="Reseau", barmode="group", color_discrete_map=cmap,
                     text="Libellé", category_orders={"Reseau": order},
                     hover_data={"n": True, "Valeur": ":,.1f", "Libellé": False})
        style_fig(fig, title, height=430)
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(title_text=f"{INDICATORS[ind]['unit']} (moyenne annuelle des valeurs mensuelles)", title_font_size=11)
    plot(fig, key, title)


def ranking_table(frame: pd.DataFrame, ind: str) -> pd.DataFrame:
    f = frame.sort_values("Date")
    g = f.groupby("Reseau").agg(Moyenne=(ind, "mean"), Minimum=(ind, "min"), Maximum=(ind, "max"),
                                Derniere_valeur=(ind, "last"), Dernier_mois=("Date", "last"),
                                n_mois=(ind, "count"), Type_Flux=("Type_Flux", "first")).reset_index()
    g["Dernier_mois"] = g["Dernier_mois"].dt.strftime("%Y-%m")
    return g


def line_chart(df: pd.DataFrame, ycol: str, ytitle: str, cmap: dict, key: str, title: str,
               hline: float | None = None, hline_label: str = "") -> None:
    """Courbes multi-réseaux sur un axe unique (à n'utiliser que pour des indicateurs de même unité)."""
    fig = px.line(df.sort_values("Date"), x="Date", y=ycol, color="Reseau", markers=True,
                  color_discrete_map=cmap, category_orders={"Reseau": order_nets(df["Reseau"].unique())})
    fig.update_traces(line_width=2.5, marker_size=5)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title_text=ytitle, title_font_size=11)
    fig.update_xaxes(title_text="")
    if hline is not None:
        fig.add_hline(y=hline, line_dash="dash", line_color="#D9A441", annotation_text=hline_label,
                      annotation_position="top left")
    style_fig(fig, title, height=440)
    plot(fig, key, title)


def extreme_tables(fr: pd.DataFrame, ind: str, key: str, n: int = 5) -> None:
    dec = INDICATORS[ind]["dec"]

    def fmt(t):
        t = t[["Date", "Reseau", ind]].copy()
        t["Date"] = t["Date"].dt.strftime("%Y-%m")
        t[ind] = t[ind].map(lambda v: fnum(v, dec))
        return t.rename(columns={"Reseau": "Réseau", ind: f"Valeur ({INDICATORS[ind]['unit']})"})

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{n} valeurs les plus élevées**")
        show_table(fmt(fr.nlargest(n, ind)), f"{key}_hi", f"{key}_plus_eleves.csv", download=False)
    with c2:
        st.markdown(f"**{n} valeurs les plus faibles**")
        show_table(fmt(fr.nsmallest(n, ind)), f"{key}_lo", f"{key}_plus_faibles.csv", download=False)


def variation_extremes(v: pd.DataFrame, ind: str, d_all: pd.DataFrame, key: str, n: int = 5) -> None:
    """Périodes de hausse et de baisse (variation mensuelle sur mois consécutifs)."""
    dec = INDICATORS[ind]["dec"]
    w = v.dropna(subset=["MoM_pct"]).copy()
    if w.empty:
        st.info("Pas assez de mois consécutifs pour calculer des variations.")
        return
    w["Événement vérifié (même mois ou mois précédent)"] = [
        event_near(d_all, r, t) or "" for r, t in zip(w["Reseau"], w["Date"])]

    def fmt(t):
        o = pd.DataFrame({"Mois": t["Date"].dt.strftime("%Y-%m"), "Réseau": t["Reseau"],
                          "Valeur": t[ind].map(lambda x: fnum(x, dec)),
                          "Var. mensuelle": t["MoM_pct"].map(fpct),
                          "Var. vs même mois N-1": t["YoY_pct"].map(fpct),
                          "Événement vérifié (même mois ou mois précédent)": t["Événement vérifié (même mois ou mois précédent)"]})
        return o

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{n} plus fortes hausses mensuelles** (n = {len(w)} variations)")
        show_table(fmt(w.nlargest(n, "MoM_pct")), f"{key}_up", f"{key}_hausses.csv", download=False)
    with c2:
        st.markdown(f"**{n} plus fortes baisses mensuelles**")
        show_table(fmt(w.nsmallest(n, "MoM_pct")), f"{key}_down", f"{key}_baisses.csv", download=False)
    st.caption("Variation calculée uniquement entre deux mois consécutifs présents dans la sélection ; "
               "le mois d'ouverture d'un réseau n'a pas de variation (base nulle).")


# =============================================================================
# 7. SECTIONS DU TABLEAU DE BORD
# =============================================================================
def section_overview(d, ds, cmap):
    section_header("01 — Vue générale", "Périmètre de la sélection, indicateurs moyens et nature des données.")
    last = d.sort_values("Date").groupby("Reseau").tail(1)
    km_total = last["Km"].sum(min_count=1)
    km_detail = " · ".join(f"{r['Reseau'].split(' ')[0]} {fnum(r['Km'], 1)}" for _, r in last.iterrows())
    kpi_row([
        ("Réseaux étudiés", fnum(d["Reseau"].nunique()), ", ".join(order_nets(d["Reseau"].unique()))[:70]),
        ("Observations", fnum(len(d)), f"{fnum(int(d['En_Service'].sum()))} en service · "
                                         f"{fnum(int((~d['En_Service']).sum()))} hors exploitation"),
        ("Périodes (mois)", fnum(d["Date"].nunique()), f"{fmonth(d['Date'].min())} → {fmonth(d['Date'].max())}"),
        ("Linéaire exploité (km)", fnum(km_total, 1), "Somme des derniers mois de chaque réseau. " + km_detail),
    ])
    sat, tps = ds["Saturation"].dropna(), ds["Temps"].dropna()
    n_mod = int((d["Type_Donnee"] == "Modélisée (IA)").sum())
    n_off = int((d["Type_Donnee"] == "Officielle").sum())
    n_off_meas = int(((d["Type_Donnee"] == "Officielle") & (d["Usagers_ou_Vehicules_Jour_Estime"] > 0)).sum())
    kpi_row([
        ("Saturation moyenne", fpct(sat.mean(), 1, signed=False), f"moyenne simple, n = {len(sat)} réseau-mois en service"),
        ("Temps de trajet moyen", f"{fnum(tps.mean(), 1)} min", f"moyenne simple, n = {len(tps)} réseau-mois en service"),
        ("Données modélisées (IA)", fpct(100 * n_mod / len(d), 1, signed=False), f"{fnum(n_mod)} observations sur {fnum(len(d))}"),
        ("Officielles avec mesure de flux", fnum(n_off_meas), f"sur {fnum(n_off)} observations « officielles »"),
    ])
    st.caption("Les moyennes ci-dessus mélangent des réseaux de nature différente : elles servent de repère global "
               "et ne remplacent pas la lecture réseau par réseau (sections 02 à 05).")
    if n_off > 0 and n_off_meas == 0:
        note(f"<b>Lecture importante.</b> Les {n_off} observations « officielles » de la sélection ne contiennent "
             "aucune mesure de fréquentation (valeurs à 0 d'un réseau en travaux). Toutes les valeurs de flux, de temps "
             "de trajet et de saturation analysées ici sont donc <b>modélisées ou mixtes</b>.", warn=True)
    elif n_mod / max(len(d), 1) > 0.5:
        note(f"{fpct(100 * n_mod / len(d), 1, signed=False)} des observations sont modélisées : "
             "à lire comme des ordres de grandeur, pas comme des mesures.", warn=True)

    c1, c2 = st.columns([1, 2])
    with c1:
        cnt = d["Type_Donnee"].value_counts().reindex(TYPE_ORDER).dropna().reset_index()
        cnt.columns = ["Type", "Observations"]
        fig = px.pie(cnt, names="Type", values="Observations", hole=0.55, color="Type", color_discrete_map=TYPE_COLORS)
        fig.update_traces(textinfo="percent+value", sort=False)
        style_fig(fig, "Répartition des statuts", height=380)
        plot(fig, "ov_status_pie", "Répartition des statuts")
    with c2:
        cs = d.groupby(["Reseau", "Type_Donnee"]).size().reset_index(name="Observations")
        fig = px.bar(cs, y="Reseau", x="Observations", color="Type_Donnee", orientation="h",
                     color_discrete_map=TYPE_COLORS, category_orders={"Reseau": order_nets(cs["Reseau"].unique())[::-1],
                                                                       "Type_Donnee": TYPE_ORDER})
        fig.update_layout(barmode="stack", yaxis_title="", xaxis_title="Nombre d'observations")
        style_fig(fig, "Statuts des données par réseau", height=380)
        plot(fig, "ov_status_bar", "Statuts par réseau")

    st.markdown("#### Synthèse par réseau")
    g = d.groupby("Reseau").agg(Zone=("Zone", lambda s: ", ".join(sorted(set(s)))), Unite=("Unite_Flux", "first"),
                                Observations=("Date", "count"), Mois_en_service=("En_Service", "sum")).reset_index()
    km_last = last.set_index("Reseau")["Km"]
    g["Km (dernier mois)"] = g["Reseau"].map(km_last)
    for key, name in [("Flux", "Flux moyen"), ("Temps", "Temps moyen (min)"), ("Saturation", "Saturation moy. (%)"),
                      ("Tarif", "Tarif moyen (MAD)")]:
        g[name] = g["Reseau"].map(ds.groupby("Reseau")[key].mean())
    g["_o"] = g["Reseau"].map({n: i for i, n in enumerate(order_nets(g["Reseau"]))})
    g = g.sort_values("_o").drop(columns="_o")
    out = g.rename(columns={"Reseau": "Réseau", "Unite": "Unité du flux"}).copy()
    out["Mois_en_service"] = out["Mois_en_service"].astype(int)
    for c, dec in [("Flux moyen", 0), ("Temps moyen (min)", 1), ("Saturation moy. (%)", 1), ("Tarif moyen (MAD)", 1),
                   ("Km (dernier mois)", 1)]:
        out[c] = out[c].round(dec)
    show_table(out, "ov_synth", "synthese_reseaux.csv")
    st.caption("Moyennes calculées sur les seuls mois en service. Flux en passagers/jour (tramway, busway, train) "
               "ou véhicules/jour (autoroutes) : ne pas additionner ni comparer directement ces deux natures.")


def section_flux(d, ds, cmap):
    section_header("02 — Fréquentation et flux", "Flux journaliers estimés : évolution, comparaisons et variations.")
    note("<b>Unités.</b> Le flux est exprimé en <b>passagers/jour</b> (tramway, busway, train) ou en <b>véhicules/jour</b> "
         "(autoroutes). Ces deux grandeurs ne sont jamais additionnées. Les valeurs sont des <b>estimations</b> issues "
         "de repères réels, pas des comptages.", warn=True)
    fr = series_frame(d, "Flux")
    if fr.empty:
        st.info("Aucune observation de flux en service dans la sélection.")
        return
    c1, c2 = st.columns([3, 1])
    mode = c1.radio("Représentation", ["Valeurs estimées (axe indépendant par réseau)",
                                       "Évolution normalisée (100 = premier mois en service de la sélection)"],
                    horizontal=True, key="flux_mode")
    show_ev = c2.checkbox("Événements vérifiés", value=True, key="flux_events")
    if mode.startswith("Valeurs"):
        ev = fr[fr["Evenement_Reel_Verifie"].notna()] if show_ev else None
        line_multiples(fr, "Flux", "usagers ou véhicules / jour", cmap, "flux_monthly", "Évolution mensuelle des flux", ev)
        if show_ev:
            st.caption("◇ = mois associé à un événement vérifié du fichier (survolez pour lire l'événement).")
    else:
        fr2 = fr.copy()
        fr2["Flux_norm"] = normalise_first(fr2, "Flux")
        line_chart(fr2.dropna(subset=["Flux_norm"]), "Flux_norm", "Indice normalisé (100 = 1er mois)", cmap,
                   "flux_norm", "Évolution normalisée des flux (comparable entre réseaux)", hline=100)
        st.caption("Chaque réseau est rapporté à son propre premier mois : la comparaison porte sur les évolutions "
                   "relatives, pas sur les volumes. Ce n'est pas l'indice « base 100 » du fichier (base propre et non documentée).")

    st.markdown("#### Évolution annuelle")
    ann = annual_table(fr, "Flux")
    annual_bars(ann, "Flux", cmap, "flux_annual", "Flux journalier moyen par année", facet=True)
    piv = ann.pivot(index="Reseau", columns="Annee", values="Valeur").round(0)
    pivn = ann.pivot(index="Reseau", columns="Annee", values="n")
    tab = piv.copy()
    for c in tab.columns:
        tab[c] = [f"{fnum(v)} (n={int(n) if pd.notna(n) else 0})" if pd.notna(v) else "—" for v, n in zip(piv[c], pivn[c])]
    tab = tab.reset_index().rename(columns={"Reseau": "Réseau"})
    tab.columns = [str(c) for c in tab.columns]
    show_table(tab, "flux_ann_tab", "flux_annuel.csv")
    st.caption("Moyenne des valeurs mensuelles de chaque année ; n = nombre de mois utilisés (année partielle si n < 12).")

    st.markdown("#### Comparaison entre réseaux")
    c1, c2 = st.columns(2)
    means = fr.groupby(["Reseau", "Type_Flux"]).agg(Moyenne=("Flux", "mean"), n=("Flux", "count")).reset_index()
    with c1:
        pas = means[means["Type_Flux"] == "Passagers"]
        if len(pas) >= 1:
            fig = px.bar(pas, y="Reseau", x="Moyenne", orientation="h", color="Reseau", color_discrete_map=cmap,
                         text=[fnum(v) for v in pas["Moyenne"]], hover_data={"n": True})
            fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="passagers / jour (moyenne mensuelle)")
            fig.update_traces(textposition="outside", cliponaxis=False)
            style_fig(fig, "Réseaux de passagers : flux moyen", height=330, legend_below=False)
            plot(fig, "flux_cmp_pas", "Flux moyen passagers")
        else:
            st.info("Aucun réseau de passagers dans la sélection.")
    with c2:
        veh = means[means["Type_Flux"] == "Véhicules"]
        if veh.empty:
            st.info("Aucun réseau routier dans la sélection.")
        for _, r in veh.iterrows():
            kpi_row([(f"{r['Reseau']} — véhicules / jour", fnum(r["Moyenne"]), f"moyenne mensuelle, n = {int(r['n'])} mois")])
        st.caption("Les véhicules ne sont pas comparés aux passagers (unités et nature différentes).")

    st.markdown("#### Comparaison entre zones")
    z = (d.groupby(["Date", "Zone", "Type_Flux"])
         .agg(Flux=("Usagers_ou_Vehicules_Jour_Estime", "sum"), Reseaux=("Reseau", "nunique")).reset_index())
    z = z[z["Flux"] > 0]
    if z.empty:
        st.info("Pas de flux par zone dans la sélection.")
    else:
        fig = px.line(z, x="Date", y="Flux", color="Zone", facet_col="Type_Flux", markers=True,
                      color_discrete_sequence=[NAVY, TURQ, "#3F7CAC", SLATE])
        fig.update_yaxes(matches=None, showticklabels=True, title_text="")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        style_fig(fig, "Flux cumulé par zone, par nature de flux (axes indépendants)", height=400)
        plot(fig, "flux_zone", "Flux par zone")
        zt = z.groupby(["Zone", "Type_Flux"]).agg(Flux_moyen=("Flux", "mean"), Mois=("Date", "nunique"),
                                                  Reseaux_max=("Reseaux", "max")).reset_index()
        zt["Flux_moyen"] = zt["Flux_moyen"].round(0)
        show_table(zt.rename(columns={"Type_Flux": "Nature", "Flux_moyen": "Flux moyen (par jour)",
                                      "Reseaux_max": "Nb réseaux (max)"}), "flux_zone_tab", "flux_zones.csv")
        st.caption("Somme des réseaux de même nature présents dans la zone (valeurs mensuelles brutes). "
                   "Limite : dans ce fichier la zone est strictement liée au réseau (2 zones seulement), et la somme de "
                   "passagers de plusieurs réseaux peut compter deux fois un même voyageur en correspondance.")

    st.markdown("#### Variations et périodes de hausse / baisse")
    v = add_variations(fr, "Flux")
    vv = v.dropna(subset=["MoM_pct"])
    if not vv.empty:
        line_multiples(vv, "MoM_pct", "Variation mensuelle (%)", cmap, "flux_mom", "Variation mensuelle des flux (%)")
    variation_extremes(v, "Flux", d, "flux_var")
    comments_box(comments_series(fr, "Flux") + comments_breaks(fr, "Flux", d))


def section_infra(d, ds, cmap):
    section_header("03 — Infrastructures", "Longueur, capacité et évolution des réseaux, d'après le fichier.")
    note("Le fichier ne contient <b>aucune capacité chiffrée</b> (places, véhicules/heure) : la colonne "
         "<i>Capacite_Infra</i> est un texte. Seuls les éléments explicitement écrits dans ce texte (lignes, stations, "
         "voies, fréquence) sont extraits ; rien n'est estimé.")
    last = d.sort_values("Date").groupby("Reseau").tail(1).copy()
    kpi_cols = []
    for _, r in last.iterrows():
        kpi_cols.append((r["Reseau"], f"{fnum(r['Km'], 1)} km", f"au {fmonth(r['Date'])}"))
    for i in range(0, len(kpi_cols), 4):
        kpi_row(kpi_cols[i:i + 4])
    fig = px.line(d.sort_values("Date"), x="Date", y="Km", color="Reseau", color_discrete_map=cmap, line_shape="hv",
                  markers=True, category_orders={"Reseau": order_nets(d["Reseau"].unique())})
    fig.update_traces(line_width=2.5, marker_size=4)
    fig.update_yaxes(title_text="Longueur exploitée (km)", title_font_size=11)
    fig.update_xaxes(title_text="")
    style_fig(fig, "Évolution de la longueur exploitée (0 km = réseau pas encore en exploitation)", height=420)
    plot(fig, "infra_km", "Longueur exploitée")

    st.markdown("#### Comparaison des réseaux (dernier mois de la sélection)")
    tab = last[["Reseau", "Zone", "Date", "Km", "Capacite_Infra", "Nb_Lignes", "Nb_Stations", "Voies_par_sens",
                "Trains_par_heure"]].copy()
    tab["Date"] = tab["Date"].dt.strftime("%Y-%m")
    tab = tab.rename(columns={"Reseau": "Réseau", "Date": "Mois", "Km": "Km exploités", "Capacite_Infra": "Capacité (texte du fichier)",
                              "Nb_Lignes": "Lignes", "Nb_Stations": "Stations", "Voies_par_sens": "Voies par sens",
                              "Trains_par_heure": "Trains/heure"})
    show_table(tab, "infra_tab", "infrastructures.csv")
    st.caption("Colonnes Lignes / Stations / Voies / Trains par heure : extraites par expression régulière du texte de "
               "« Capacite_Infra » ; vides si le texte n'en parle pas.")

    st_df = d.dropna(subset=["Nb_Stations"])
    c1, c2 = st.columns(2)
    with c1:
        if st_df.empty:
            st.info("Aucun nombre de stations disponible dans la sélection.")
        else:
            fig = px.line(st_df.sort_values("Date"), x="Date", y="Nb_Stations", color="Reseau", color_discrete_map=cmap,
                          line_shape="hv", markers=True)
            fig.update_yaxes(title_text="Stations", title_font_size=11)
            fig.update_xaxes(title_text="")
            style_fig(fig, "Nombre de stations (tramway, busway)", height=360)
            plot(fig, "infra_stations", "Stations")
    with c2:
        z = last.groupby(["Zone", "Reseau"], as_index=False)["Km"].sum()
        fig = px.bar(z, x="Zone", y="Km", color="Reseau", color_discrete_map=cmap, text=[fnum(v, 1) for v in z["Km"]])
        fig.update_layout(barmode="stack", xaxis_title="", yaxis_title="Km exploités")
        style_fig(fig, "Répartition géographique du linéaire (par zone)", height=360)
        plot(fig, "infra_zone", "Linéaire par zone")
    st.caption("Répartition limitée aux 2 zones du fichier. Aucune coordonnée géographique n'est fournie : "
               "aucune carte n'est tracée (elle devrait être inventée). Les corridors du train et de l'autoroute "
               "peuvent se recouper : leurs km ne sont pas des surfaces de desserte distinctes.")

    st.markdown("#### Changements d'infrastructure détectés dans la sélection")
    f = d.sort_values(["Reseau", "Date"]).copy()
    f["Km_prec"] = f.groupby("Reseau")["Km"].shift(1)
    f["Cap_prec"] = f.groupby("Reseau")["Capacite_Infra"].shift(1)
    ch = f[f["Km_prec"].notna() & ((f["Km"] != f["Km_prec"]) | (f["Capacite_Infra"] != f["Cap_prec"]))]
    if ch.empty:
        st.info("Aucun changement de longueur ou de capacité dans la sélection.")
    else:
        t = pd.DataFrame({"Mois": ch["Date"].dt.strftime("%Y-%m"), "Réseau": ch["Reseau"],
                          "Km avant → après": [f"{fnum(a, 1)} → {fnum(b, 1)}" for a, b in zip(ch["Km_prec"], ch["Km"])],
                          "Capacité (texte) après": ch["Capacite_Infra"],
                          "Événement vérifié": ch["Evenement_Reel_Verifie"].fillna("")}).sort_values("Mois")
        show_table(t, "infra_changes", "changements_infrastructure.csv")
        st.caption("Changements calculés entre deux mois consécutifs de la sélection (si des mois sont filtrés, "
                   "un changement peut apparaître avec retard).")
    lines = []
    for _, r in last.iterrows():
        first = d[d["Reseau"] == r["Reseau"]].sort_values("Date").iloc[0]
        if r["Km"] != first["Km"]:
            lines.append(f"**{r['Reseau']}** : {fnum(first['Km'], 1)} km en {fmonth(first['Date'])} → {fnum(r['Km'], 1)} km en {fmonth(r['Date'])}.")
        else:
            lines.append(f"**{r['Reseau']}** : linéaire stable à {fnum(r['Km'], 1)} km sur la sélection.")
    comments_box(lines)


def section_temps(d, ds, cmap):
    section_header("04 — Temps de trajet", "Temps moyen de trajet (minutes) par réseau.")
    note("La définition précise du temps de trajet (trajet type, distance, porte-à-porte) n'est <b>pas documentée</b> dans "
         "le fichier. Comparer des minutes entre réseaux revient à comparer des trajets de longueurs différentes ; "
         "les évolutions dans le temps d'un même réseau sont plus fiables que les écarts entre réseaux.", warn=True)
    fr = series_frame(d, "Temps")
    if fr.empty:
        st.info("Aucun temps de trajet en service dans la sélection.")
        return
    line_chart(fr, "Temps", "minutes", cmap, "temps_monthly", "Évolution mensuelle du temps de trajet moyen")
    ann = annual_table(fr, "Temps")
    annual_bars(ann, "Temps", cmap, "temps_annual", "Temps de trajet moyen par année")
    c1, c2 = st.columns(2)
    with c1:
        g = fr.groupby("Reseau").agg(Moyenne=("Temps", "mean"), Ecart_type=("Temps", "std"), n=("Temps", "count")).reset_index()
        fig = px.bar(g, y="Reseau", x="Moyenne", orientation="h", color="Reseau", color_discrete_map=cmap,
                     error_x="Ecart_type", text=[fnum(v, 1) for v in g["Moyenne"]], hover_data={"n": True})
        fig.update_layout(showlegend=False, yaxis_title="", xaxis_title="minutes (moyenne ± écart-type mensuel)")
        fig.update_traces(textposition="inside")
        style_fig(fig, "Comparaison des réseaux", height=340, legend_below=False)
        plot(fig, "temps_cmp", "Comparaison temps de trajet")
    with c2:
        g2 = g.copy()
        for c in ["Moyenne", "Ecart_type"]:
            g2[c] = g2[c].round(1)
        show_table(g2.rename(columns={"Reseau": "Réseau", "Moyenne": "Moyenne (min)", "Ecart_type": "Écart-type (min)",
                                      "n": "n (mois)"}), "temps_cmp_tab", "temps_comparaison.csv")
    st.markdown("#### Valeurs extrêmes")
    extreme_tables(fr, "Temps", "temps_ext")
    st.markdown("#### Variations")
    v = add_variations(fr, "Temps")
    vv = v.dropna(subset=["MoM_abs"])
    if not vv.empty:
        line_multiples(vv, "MoM_abs", "Variation mensuelle (min)", cmap, "temps_mom", "Variation mensuelle du temps de trajet (minutes)")
    variation_extremes(v, "Temps", d, "temps_var")
    comments_box(comments_series(fr, "Temps") + comments_breaks(fr, "Temps", d))


def section_saturation(d, ds, cmap):
    section_header("05 — Saturation", "Taux de saturation (%) : niveaux, saisonnalité et périodes de forte charge.")
    note("La méthode de calcul du taux de saturation n'est pas précisée dans le fichier (rapport flux/capacité supposé). "
         "Le seuil de « saturation élevée » ci-dessous est un <b>paramètre d'analyse choisi par vous</b>, pas un seuil officiel.", warn=True)
    fr = series_frame(d, "Saturation")
    if fr.empty:
        st.info("Aucun taux de saturation en service dans la sélection.")
        return
    thr = st.slider("Seuil de saturation élevée (%)", 50, 100, 85, 1, key="sat_thr")
    line_chart(fr, "Saturation", "% de saturation", cmap, "sat_monthly", "Évolution mensuelle du taux de saturation",
               hline=thr, hline_label=f"Seuil {thr} %")
    ann = annual_table(fr, "Saturation")
    annual_bars(ann, "Saturation", cmap, "sat_annual", "Saturation moyenne par année")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(fr, x="Reseau", y="Saturation", color="Reseau", color_discrete_map=cmap, points="all",
                     category_orders={"Reseau": order_nets(fr["Reseau"].unique())})
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="% de saturation")
        style_fig(fig, "Distribution mensuelle par réseau", height=400, legend_below=False)
        plot(fig, "sat_box", "Distribution saturation")
    with c2:
        net = st.selectbox("Réseau (carte de chaleur année × mois)", order_nets(fr["Reseau"].unique()), key="sat_heat_net")
        h = fr[fr["Reseau"] == net].pivot_table(index="Annee", columns="Mois", values="Saturation", aggfunc="mean")
        h = h.reindex(columns=range(1, 13))
        fig = go.Figure(go.Heatmap(z=h.values, x=[m[:3] + "." for m in MONTHS_FR], y=[str(y) for y in h.index],
                                   colorscale=[[0, "#E1F1F3"], [0.5, "#3F7CAC"], [1, NAVY]], colorbar=dict(title="%"),
                                   hovertemplate="%{y} %{x} : %{z:.1f} %<extra></extra>", xgap=2, ygap=2))
        style_fig(fig, f"Saturation — {net}", height=400, legend_below=False)
        fig.update_yaxes(autorange="reversed")
        plot(fig, "sat_heat", "Saturation année×mois")
    st.markdown("#### Périodes de saturation élevée")
    hi = fr.assign(Elevee=fr["Saturation"] >= thr)
    g = hi.groupby("Reseau").agg(Mois_observes=("Saturation", "count"), Mois_au_dessus=("Elevee", "sum"),
                                 Moyenne=("Saturation", "mean"), Maximum=("Saturation", "max")).reset_index()
    g["Part (%)"] = (100 * g["Mois_au_dessus"] / g["Mois_observes"]).round(1)
    g["Moyenne"], g["Maximum"] = g["Moyenne"].round(1), g["Maximum"].round(1)
    show_table(g.rename(columns={"Reseau": "Réseau", "Mois_observes": "Mois observés (n)",
                                 "Mois_au_dessus": f"Mois ≥ {thr} %", "Moyenne": "Moyenne (%)", "Maximum": "Maximum (%)"}),
               "sat_hi_tab", "saturation_periodes.csv")
    m = hi[hi["Elevee"]]
    if not m.empty:
        mm = m.groupby("Mois").size().reindex(range(1, 13), fill_value=0)
        top = mm[mm == mm.max()].index.tolist()
        st.caption(f"Mois du calendrier les plus fréquemment au-dessus du seuil : {', '.join(MONTHS_FR[i - 1] for i in top)} "
                   f"({int(mm.max())} réseau-année(s)).")
    st.markdown("#### Valeurs extrêmes")
    extreme_tables(fr, "Saturation", "sat_ext")
    lines = comments_series(fr, "Saturation")
    for _, r in g.iterrows():
        if r["Mois_au_dessus"] > 0:
            lines.append(f"**{r['Reseau']}** : {int(r['Mois_au_dessus'])} mois sur {int(r['Mois_observes'])} "
                         f"({fnum(r['Part (%)'], 1)} %) atteignent ou dépassent {thr} %.")
        else:
            lines.append(f"**{r['Reseau']}** : aucun mois n'atteint {thr} % (n = {int(r['Mois_observes'])}).")
    lines += comments_breaks(fr, "Saturation", d)
    lines.append("Une baisse de saturation après une extension de capacité (ex. ouverture de lignes) est cohérente avec "
                 "une capacité accrue, mais le fichier ne permet pas d'en établir la cause.")
    comments_box(lines)


def fix_multi(key: str, options: list) -> None:
    """Retire d'une sélection mémorisée les valeurs qui ne sont plus proposées."""
    if key in st.session_state:
        st.session_state[key] = [v for v in st.session_state[key] if v in options]


def fix_single(key: str, options: list) -> None:
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]


CMP_INDICATORS = ["Flux", "Indice", "Temps", "Saturation", "Tarif", "Km"]


def section_compare(d, ds, cmap, sel_ind):
    section_header("06 — Comparateur interactif des réseaux",
                   "Choisissez deux réseaux ou plus et les indicateurs à confronter. Chaque indicateur garde son unité.")
    nets = order_nets(d["Reseau"].unique())
    if len(nets) < 2:
        st.info("Le comparateur nécessite au moins deux réseaux dans la sélection (voir les filtres).")
        return
    fix_multi("cmp_nets", nets)
    fix_multi("cmp_inds", CMP_INDICATORS)
    st.session_state.setdefault("cmp_nets", nets[:2])
    st.session_state.setdefault("cmp_inds", list(dict.fromkeys([sel_ind, "Temps", "Saturation"])))
    c1, c2 = st.columns(2)
    sel_nets = c1.multiselect("Réseaux à comparer", nets, key="cmp_nets")
    sel_inds = c2.multiselect("Indicateurs", CMP_INDICATORS, key="cmp_inds",
                              format_func=lambda k: INDICATORS[k]["label"])
    if len(sel_nets) < 2:
        st.info("Sélectionnez au moins deux réseaux.")
        return
    if not sel_inds:
        st.info("Sélectionnez au moins un indicateur.")
        return
    d_sel = d[d["Reseau"].isin(sel_nets)]
    flux_mixed = d_sel["Type_Flux"].nunique() > 1
    cm = {k: v for k, v in cmap.items() if k in sel_nets}
    stats, lines = [], []

    for ind in sel_inds:
        info = INDICATORS[ind]
        st.markdown(f"#### {info['label']} ({info['unit']})")
        fr = series_frame(d_sel, ind)
        absent = [n for n in sel_nets if n not in set(fr["Reseau"])]
        if fr.empty:
            st.info("Aucune donnée en service pour ce(s) réseau(x) sur cet indicateur.")
            continue
        if absent:
            st.caption("Sans donnée exploitable pour cet indicateur : " + ", ".join(absent) + ".")
        y, ytitle = ind, info["unit"]
        if ind == "Flux" and flux_mixed:
            fr = fr.copy()
            fr["_y"] = normalise_first(fr, "Flux")
            y, ytitle = "_y", "Indice normalisé (100 = 1er mois)"
            note("Les réseaux choisis mêlent <b>passagers et véhicules</b> : le flux est affiché normalisé "
                 "(100 = premier mois de chaque réseau) et seuls les profils d'évolution sont comparables.", warn=True)
        if ind == "Indice":
            st.caption("L'indice du fichier a une base propre à chaque réseau : comparer ses niveaux entre réseaux n'a pas de sens ; "
                       "lisez ses évolutions.")
        if ind == "Tarif":
            st.caption("Le tarif désigne un titre de transport pour tramway, busway et train, et vraisemblablement un péage pour l'autoroute : "
                       "nature différente, unité identique (MAD).")
        line_chart(fr, y, ytitle, cm, f"cmp_{ind}", f"{info['label']} — comparaison")
        g = fr.sort_values("Date").groupby("Reseau").agg(Moyenne=(ind, "mean"), Minimum=(ind, "min"), Maximum=(ind, "max"),
                                                        Derniere=(ind, "last"), n=(ind, "count")).reset_index()
        g["Indicateur"], g["ind"] = f"{info['label']} ({info['unit']})", ind
        stats.append(g)
        if not (ind == "Flux" and flux_mixed) and len(g) >= 2:
            hi, lo = g.loc[g["Moyenne"].idxmax()], g.loc[g["Moyenne"].idxmin()]
            txt = (f"**{info['label']}** : moyenne la plus élevée pour **{hi['Reseau']}** ({fnum(hi['Moyenne'], info['dec'])} {info['unit']}, n = {int(hi['n'])}), "
                   f"la plus faible pour **{lo['Reseau']}** ({fnum(lo['Moyenne'], info['dec'])}, n = {int(lo['n'])})")
            if lo["Moyenne"] > 0:
                txt += f", soit un écart de {fpct((hi['Moyenne'] / lo['Moyenne'] - 1) * 100, 0)} entre les deux."
            else:
                txt += "."
            lines.append(txt)
        elif ind == "Flux":
            lines.append("**Flux** : passagers et véhicules ne sont pas comparables en niveau ; seule l'évolution normalisée est lisible.")

    if not stats:
        return
    st_all = pd.concat(stats, ignore_index=True)

    st.markdown("#### Tableau comparatif")
    wide = st_all.pivot(index="Reseau", columns="Indicateur", values="Moyenne")
    wide = wide.reindex(order_nets(wide.index)).round(1).reset_index().rename(columns={"Reseau": "Réseau (moyennes)"})
    show_table(wide, "cmp_wide", "comparateur_moyennes.csv")
    det = st_all[["Reseau", "Indicateur", "Moyenne", "Minimum", "Maximum", "Derniere", "n"]].copy()
    for c in ["Moyenne", "Minimum", "Maximum", "Derniere"]:
        det[c] = det[c].round(2)
    with st.expander("Détail : moyenne, minimum, maximum, dernière valeur et effectif"):
        show_table(det.rename(columns={"Reseau": "Réseau", "Derniere": "Dernière valeur", "n": "n (mois)"}),
                   "cmp_det", "comparateur_detail.csv")

    rel = []
    for ind in sel_inds:
        if ind == "Indice" or (ind == "Flux" and flux_mixed):
            continue
        sub = st_all[st_all["ind"] == ind]
        if len(sub) >= 2 and sub["Moyenne"].mean() > 0:
            for _, r in sub.iterrows():
                rel.append({"Indicateur": INDICATORS[ind]["label"], "Reseau": r["Reseau"],
                            "Position relative": r["Moyenne"] / sub["Moyenne"].mean() * 100})
    if rel:
        fig = px.bar(pd.DataFrame(rel), x="Indicateur", y="Position relative", color="Reseau", barmode="group",
                     color_discrete_map=cm)
        fig.add_hline(y=100, line_dash="dash", line_color=SLATE)
        fig.update_yaxes(title_text="100 = moyenne des réseaux comparés", title_font_size=11)
        style_fig(fig, "Profil relatif multi-indicateurs (sans unité)", height=400)
        plot(fig, "cmp_profile", "Profil relatif")
        st.caption("Chaque indicateur est rapporté à la moyenne des réseaux comparés : ce graphique situe les réseaux les uns "
                   "par rapport aux autres, il ne note pas leur performance (une saturation élevée n'est pas « meilleure »).")

    st.markdown("#### Capacité et infrastructure (dernier mois de la sélection)")
    cap = d_sel.sort_values("Date").groupby("Reseau").tail(1)
    capt = cap[["Reseau", "Date", "Km", "Capacite_Infra", "Nb_Lignes", "Nb_Stations", "Voies_par_sens", "Trains_par_heure"]].copy()
    capt["Date"] = capt["Date"].dt.strftime("%Y-%m")
    show_table(capt.rename(columns={"Reseau": "Réseau", "Date": "Mois", "Capacite_Infra": "Capacité (texte)", "Nb_Lignes": "Lignes",
                                    "Nb_Stations": "Stations", "Voies_par_sens": "Voies/sens", "Trains_par_heure": "Trains/h"}),
               "cmp_cap", "comparateur_capacite.csv", download=False)
    st.caption("La capacité n'est pas chiffrée en unités comparables (places/heure) dans le fichier : "
               "seule une lecture qualitative est possible.")
    comments_box(lines, "Interprétation automatique")


def section_trends(d, ds, cmap, ind):
    info = INDICATORS[ind]
    section_header("07 — Tendances et évolutions",
                   f"Indicateur analysé : {info['label']} ({info['unit']}) — choisi dans la barre latérale.")
    fr = series_frame(d, ind)
    if fr.empty:
        st.info("Aucune donnée exploitable pour cet indicateur dans la sélection.")
        return
    if ind == "Flux":
        note("Flux : passagers et véhicules sont traités séparément (axes indépendants, classements distincts).", warn=True)
    dec = info["dec"]

    st.markdown("#### Tendances annuelles")
    ann = annual_table(fr, ind)
    annual_bars(ann, ind, cmap, "tr_annual", f"{info['label']} — moyenne annuelle", facet=(ind == "Flux"))
    rows = []
    for net in order_nets(ann["Reseau"].unique()):
        s = ann[ann["Reseau"] == net].sort_values("Annee")
        prev_y, prev_v = None, None
        for _, r in s.iterrows():
            var = np.nan
            if prev_y is not None and r["Annee"] - prev_y == 1 and prev_v and prev_v > 0:
                var = (r["Valeur"] / prev_v - 1) * 100
            rows.append({"Réseau": net, "Année": int(r["Annee"]), f"Moyenne ({info['unit']})": round(r["Valeur"], dec + 1),
                         "n (mois)": int(r["n"]), "Variation vs N-1": fpct(var),
                         "Remarque": "année partielle" if r["n"] < 12 else ""})
            prev_y, prev_v = r["Annee"], r["Valeur"]
    show_table(pd.DataFrame(rows), "tr_ann_tab", "tendances_annuelles.csv")
    st.caption("« n.d. » : année précédente absente de la sélection ou base nulle. Une année partielle "
               "(moins de 12 mois, ou réseau ouvert en cours d'année) n'est pas strictement comparable aux années complètes.")

    st.markdown("#### Comparaison entre deux périodes (années)")
    years = sorted(int(y) for y in fr["Annee"].unique())
    if len(years) < 2:
        st.info("Deux années au moins sont nécessaires pour comparer deux périodes.")
    else:
        fix_single("tr_a", years)
        fix_single("tr_b", years)
        c1, c2 = st.columns(2)
        ya = c1.selectbox("Période de référence", years, index=0, key="tr_a")
        yb = c2.selectbox("Période comparée", years, index=len(years) - 1, key="tr_b")
        if ya == yb:
            st.info("Choisissez deux années différentes.")
        else:
            a = ann[ann["Annee"] == ya].set_index("Reseau")
            b = ann[ann["Annee"] == yb].set_index("Reseau")
            cmp_rows = []
            for net in order_nets(set(a.index) | set(b.index)):
                va = a["Valeur"].get(net, np.nan)
                vb = b["Valeur"].get(net, np.nan)
                na, nb = int(a["n"].get(net, 0)), int(b["n"].get(net, 0))
                pct = (vb / va - 1) * 100 if pd.notna(va) and pd.notna(vb) and va > 0 else np.nan
                cmp_rows.append({"Réseau": net, f"Moyenne {ya}": va, f"Moyenne {yb}": vb, "Écart absolu": vb - va if pd.notna(va) and pd.notna(vb) else np.nan,
                                 "Écart (%)": pct, f"n {ya}": na, f"n {yb}": nb})
            cdf = pd.DataFrame(cmp_rows)
            plot_df = cdf.dropna(subset=["Écart (%)"])
            if plot_df.empty:
                st.info("Aucun réseau n'a de valeur exploitable aux deux périodes.")
            else:
                fig = px.bar(plot_df, x="Réseau", y="Écart (%)", color="Réseau", color_discrete_map=cmap,
                             text=[fpct(v) for v in plot_df["Écart (%)"]])
                fig.update_layout(showlegend=False, xaxis_title="")
                fig.update_traces(textposition="outside", cliponaxis=False)
                style_fig(fig, f"Variation des moyennes {ya} → {yb} (%)", height=380, legend_below=False)
                plot(fig, "tr_cmp", "Comparaison de deux périodes")
            show_df = cdf.copy()
            for c in show_df.columns[1:5]:
                show_df[c] = show_df[c].round(dec + 1)
            show_table(show_df, "tr_cmp_tab", "comparaison_periodes.csv")
            partial = [r["Réseau"] for r in cmp_rows if (r[f"n {ya}"] and r[f"n {ya}"] < 12) or (r[f"n {yb}"] and r[f"n {yb}"] < 12)]
            if partial:
                st.caption("⚠️ Année(s) partielle(s) pour : " + ", ".join(partial) + " — interpréter avec prudence.")

    st.markdown("#### Classement des réseaux")
    asc = st.radio("Ordre", ["Décroissant (valeur la plus élevée en premier)", "Croissant"], horizontal=True, key="rk_order").startswith("Crois")
    rk_all = ranking_table(fr, ind)
    groups = [("", rk_all)] if ind != "Flux" else [(t, rk_all[rk_all["Type_Flux"] == t]) for t in ["Passagers", "Véhicules"]]
    for name, rk in groups:
        if rk.empty:
            continue
        rk = rk.copy()
        rk["Rang"] = rk["Moyenne"].rank(ascending=asc, method="min").astype(int)
        rk = rk.sort_values("Rang")
        if name:
            st.markdown(f"**Classement — {name}** ({unit_for(ind, fr[fr['Type_Flux'] == name])})")
        fig = px.bar(rk, y="Reseau", x="Moyenne", orientation="h", color="Reseau", color_discrete_map=cmap,
                     text=[fnum(v, dec) for v in rk["Moyenne"]], hover_data={"n_mois": True})
        fig.update_layout(showlegend=False, yaxis_title="", xaxis_title=f"{info['unit']} (moyenne des valeurs mensuelles)",
                          yaxis=dict(categoryorder="array", categoryarray=list(rk["Reseau"])[::-1]))
        fig.update_traces(textposition="outside", cliponaxis=False)
        style_fig(fig, None, height=120 + 70 * len(rk), legend_below=False)
        plot(fig, f"rk_{ind}_{name or 'all'}", f"Classement {info['label']} {name}")
        t = rk[["Rang", "Reseau", "Moyenne", "Minimum", "Maximum", "Derniere_valeur", "Dernier_mois", "n_mois"]].copy()
        for c in ["Moyenne", "Minimum", "Maximum", "Derniere_valeur"]:
            t[c] = t[c].round(dec + 1)
        show_table(t.rename(columns={"Reseau": "Réseau", "Derniere_valeur": "Dernière valeur", "Dernier_mois": "Dernier mois",
                                     "n_mois": "n (mois)"}), f"rk_tab_{name or 'all'}", f"classement_{ind}_{name or 'all'}.csv", download=False)
    st.caption("Le classement décrit des niveaux moyens ; il n'indique ni qualité de service ni causalité.")

    st.markdown("#### Valeurs atypiques (détection descriptive)")
    thr = st.slider("Seuil du score z modifié", 2.0, 6.0, 3.5, 0.5, key="out_thr")
    det, short, const = detect_outliers(fr, ind, thr)
    if short:
        st.caption("Échantillon insuffisant (< 12 mois), non analysé : " + ", ".join(short) + ".")
    if const:
        st.caption("Aucune variation locale (série constante ou par paliers), non analysé : " + ", ".join(const) + ".")
    if det.empty:
        st.info("Détection impossible : aucune série n'a assez de mois ou de variations locales.")
    else:
        flagged = det[det["Atypique"]]
        nets = order_nets(det["Reseau"].unique())
        ncols = min(2, len(nets))
        nrows = math.ceil(len(nets) / ncols)
        fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=nets, vertical_spacing=0.16, horizontal_spacing=0.08)
        for i, net in enumerate(nets):
            r, c = divmod(i, ncols)
            s = det[det["Reseau"] == net]
            fig.add_trace(go.Scatter(x=s["Date"], y=s[ind], mode="lines", showlegend=False,
                                     line=dict(color=cmap.get(net, PETROL), width=2)), row=r + 1, col=c + 1)
            fl = s[s["Atypique"]]
            if not fl.empty:
                fig.add_trace(go.Scatter(x=fl["Date"], y=fl[ind], mode="markers", showlegend=False,
                                         marker=dict(size=11, color="#D9A441", line=dict(width=1.5, color=NAVY)),
                                         hovertemplate="%{x|%b %Y} : %{y:,.1f}<extra>Atypique</extra>"), row=r + 1, col=c + 1)
        fig.update_yaxes(title_text=info["unit"], title_font_size=11)
        style_fig(fig, f"Valeurs atypiques (score z modifié > {thr})", height=140 + 300 * nrows, legend_below=False)
        plot(fig, "tr_outliers", "Valeurs atypiques")
        if flagged.empty:
            st.success(f"Aucune valeur atypique au seuil {thr} (n = {len(det)} mois analysés).")
        else:
            t = pd.DataFrame({"Mois": flagged["Date"].dt.strftime("%Y-%m"), "Réseau": flagged["Reseau"],
                              "Valeur": flagged[ind].round(dec + 1), "Écart à la médiane glissante": flagged["Residu"].round(dec + 1),
                              "Score z modifié": flagged["Score_z_modifie"].round(2),
                              "Événement vérifié proche": [event_near(d, r, dt) or "" for r, dt in zip(flagged["Reseau"], flagged["Date"])]})
            show_table(t, "tr_out_tab", "valeurs_atypiques.csv")
        st.caption("Méthode : écart de chaque mois à la médiane glissante centrée sur 5 mois, puis score z modifié (médiane et MAD). "
                   "Détection purement descriptive : une valeur atypique n'est pas une erreur, et les ruptures durables "
                   "(ouverture d'une ligne) ne sont pas signalées.")
    comments_box(comments_series(fr, ind))


def quality_checks(q: pd.DataFrame) -> list[tuple]:
    """Contrôles de qualité calculés sur les données (aucune valeur codée en dur)."""
    res = []
    n = len(q)
    res.append(("Lignes analysées", fnum(n), ""))
    res.append(("Lignes entièrement dupliquées", fnum(int(q.duplicated(subset=REQUIRED_COLUMNS).sum())),
                "Doublon = toutes les colonnes d'origine identiques."))
    res.append(("Doublons de clé (Date, Réseau)", fnum(int(q.duplicated(["Date", "Segment"]).sum())),
                "Doit valoir 0 : une observation par réseau et par mois."))
    for src in INDICATOR_SOURCE_COL.values():
        miss = int(q[src].isna().sum())
        neg = int((q[src] < 0).sum())
        res.append((f"{src} — manquantes / négatives", f"{miss} / {neg}", "Valeurs manquantes ou négatives exclues des calculs."))
    z_out = int(((q["Usagers_ou_Vehicules_Jour_Estime"] == 0) & ~q["En_Service"]).sum())
    z_in = int((q["Usagers_ou_Vehicules_Jour_Estime"].eq(0) & q["En_Service"]).sum())
    res.append(("Flux = 0 : réseau hors exploitation", fnum(z_out),
                "Zéros simultanés de flux, temps et saturation : traités comme « non exploité » (NaN), pas comme un trafic nul."))
    res.append(("Flux = 0 : réseau en service", fnum(z_in), "Zéros isolés suspects ; exclus (invalides) si présents."))
    res.append(("Périodes incohérentes (Annee/Mois/Trimestre ≠ Date)", fnum(int((~q["Periode_Coherente"]).sum())), ""))
    res.append(("Saturation > 100 %", fnum(int((q["Taux_Saturation_Pct"] > 100).sum())),
                "Conservée si présente (surcharge possible), signalée ici."))
    res.append(("Statuts non reconnus", fnum(int((q["Type_Donnee"] == "Non reconnu").sum())), "Jamais assimilés à de l'officiel."))
    return res


def status_timeline(q: pd.DataFrame) -> None:
    codes = {t: i for i, t in enumerate(TYPE_ORDER)}
    q = q.assign(_c=q["Type_Donnee"].map(codes))
    piv = q.pivot_table(index="Reseau", columns="Date", values="_c", aggfunc="first")
    piv = piv.reindex(order_nets(piv.index)[::-1])
    labels = np.vectorize(lambda v: TYPE_ORDER[int(v)] if pd.notna(v) else "pas d'observation")(piv.values)
    colors = [TYPE_COLORS[t] for t in TYPE_ORDER]
    scale = []
    for i, c in enumerate(colors):
        scale += [[i / 4, c], [(i + 1) / 4, c]]
    fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=list(piv.index), zmin=-0.5, zmax=3.5, colorscale=scale,
                               showscale=False, customdata=labels, xgap=1, ygap=3,
                               hovertemplate="%{y}<br>%{x|%b %Y}<br>%{customdata}<extra></extra>"))
    for t in TYPE_ORDER:
        if t in set(q["Type_Donnee"]):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=t, marker=dict(size=12, color=TYPE_COLORS[t], symbol="square")))
    style_fig(fig, "Statut de chaque observation (réseau × mois)", height=300 + 20 * len(piv))
    plot(fig, "q_timeline", "Chronologie des statuts")


def import_ui(full, main_df):
    st.markdown("#### Importer un fichier complémentaire")
    st.caption("Fichier CSV avec exactement la structure du fichier principal. Colonnes obligatoires : " + ", ".join(REQUIRED_COLUMNS) + ".")
    nonce = st.session_state.get("uploader_nonce", 0)
    up = st.file_uploader("Choisir un fichier CSV", type=["csv"], key=f"uploader_{nonce}")
    if up is None:
        return
    try:
        raw = read_csv_flexible(up.getvalue())
    except Exception as exc:  # noqa: BLE001
        st.error(f"Fichier invalide : {exc}")
        return
    rep = validate_import(raw, full, up.name)
    for e in rep["errors"]:
        st.error(e)
    for w in rep["warnings"]:
        st.warning(w)
    if rep["clean"] is not None:
        st.success(f"{rep['n_kept']} ligne(s) valide(s) sur {rep['n_total']} prête(s) à être intégrée(s).")
        st.dataframe(rep["clean"][["Date", "Reseau", "Statut_Donnee", "Type_Donnee", "Flux", "Temps", "Saturation"]].head(10),
                     hide_index=True, **stretch_kw(st.dataframe))
        st.button("✅ Intégrer au tableau de bord", on_click=integrate_import, args=(up.name, rep["clean"]), key=f"btn_integrate_{nonce}")
        st.caption("L'import est conservé pendant la session. Les données importées gardent leur statut déclaré ; "
                   "elles sont repérées dans la colonne « Origine ».")


def section_quality(full, d, main_df, cmap):
    section_header("08 — Qualité et traçabilité des données", "Nature des données, anomalies, références et limites.")
    scope = st.radio("Portée de l'audit", ["Sélection filtrée", "Jeu de données complet"], horizontal=True, key="q_scope")
    q = d if scope.startswith("Sél") else full
    total = max(len(q), 1)
    cnt = q["Type_Donnee"].value_counts()
    items = [(lbl, fnum(int(cnt.get(t, 0))), f"{fpct(100 * cnt.get(t, 0) / total, 1, False)} des observations")
             for t, lbl in [("Officielle", "Données officielles"), ("Modélisée (IA)", "Données modélisées par IA"), ("Mixte", "Données mixtes")]]
    if cnt.get("Non reconnu", 0):
        items.append(("Non reconnues", fnum(int(cnt["Non reconnu"])), f"{fpct(100 * cnt['Non reconnu'] / total, 1, False)}"))
    kpi_row(items)

    off = q[q["Type_Donnee"] == "Officielle"]
    if len(off):
        meas = int((off["Usagers_ou_Vehicules_Jour_Estime"] > 0).sum())
        zero_share = 100 * (~off["En_Service"]).sum() / len(off)
        nets = ", ".join(sorted(off["Reseau"].unique()))
        note(f"<b>Données « officielles » :</b> {len(off)} observations ({nets}). {fpct(zero_share, 0, False)} d'entre elles correspondent "
             f"à un réseau hors exploitation (valeurs à 0). Observations officielles avec une mesure de flux positive : <b>{meas}</b>. "
             "Dans ce fichier, la dimension « officielle » porte sur l'état d'avancement des réseaux, "
             "pas sur la fréquentation mesurée.", warn=meas == 0)
    mix = q[q["Type_Donnee"] == "Mixte"]
    if len(mix):
        st.caption(f"Données mixtes : {len(mix)} observations ; {fpct(100 * mix['Evenement_Reel_Verifie'].notna().mean(), 0, False)} sont associées à un "
                   "événement vérifié. Le fichier ne précise pas quelle part de la valeur est officielle.")

    status_timeline(q)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Valeurs manquantes par colonne**")
        miss = pd.DataFrame({"Colonne": REQUIRED_COLUMNS, "Manquantes": [int(q[c].isna().sum()) for c in REQUIRED_COLUMNS]})
        miss["% des lignes"] = (100 * miss["Manquantes"] / total).round(1)
        show_table(miss, "q_missing", "valeurs_manquantes.csv", height=320)
        st.caption("« Evenement_Reel_Verifie » est vide hors des mois documentés : absence attendue, pas une anomalie.")
    with c2:
        st.markdown("**Contrôles de cohérence**")
        chk = pd.DataFrame(quality_checks(q), columns=["Contrôle", "Résultat", "Interprétation"])
        show_table(chk, "q_checks", "controles_qualite.csv", height=320)

    st.markdown("#### Références et sources")
    src = (q.groupby("Source_Reference").agg(Observations=("Date", "count"), Reseaux=("Reseau", lambda s: ", ".join(order_nets(s.unique()))),
                                           Premier_mois=("Date", "min"), Dernier_mois=("Date", "max")).reset_index()
           .sort_values("Observations", ascending=False))
    src["Premier_mois"], src["Dernier_mois"] = src["Premier_mois"].dt.strftime("%Y-%m"), src["Dernier_mois"].dt.strftime("%Y-%m")
    show_table(src.rename(columns={"Source_Reference": "Référence", "Reseaux": "Réseaux", "Premier_mois": "Premier mois",
                                   "Dernier_mois": "Dernier mois"}), "q_sources", "references_sources.csv", height=300)
    st.markdown("#### Événements vérifiés")
    ev = q[q["Evenement_Reel_Verifie"].notna()].sort_values("Date")
    if ev.empty:
        st.info("Aucun événement vérifié dans cette portée.")
    else:
        show_table(pd.DataFrame({"Mois": ev["Date"].dt.strftime("%Y-%m"), "Réseau": ev["Reseau"], "Événement": ev["Evenement_Reel_Verifie"],
                                 "Statut": ev["Type_Donnee"], "Source": ev["Source_Reference"]}), "q_events", "evenements_verifies.csv", height=320)

    st.markdown("#### Tableau de traçabilité")
    c1, c2, c3 = st.columns([2, 1, 1])
    txt = c1.text_input("Rechercher (source, événement, indicateur macro, capacité)", key="tr_search")
    only_ev = c2.checkbox("Avec événement vérifié", key="tr_only_ev")
    types = [t for t in TYPE_ORDER if t in set(q["Type_Donnee"])]
    fix_multi("tr_types", types)
    st.session_state.setdefault("tr_types", list(types))
    sel_t = c3.multiselect("Type", types, key="tr_types")
    tr = q[q["Type_Donnee"].isin(sel_t)]
    if only_ev:
        tr = tr[tr["Evenement_Reel_Verifie"].notna()]
    if txt.strip():
        hay = (tr["Source_Reference"].fillna("") + " " + tr["Evenement_Reel_Verifie"].fillna("") + " "
               + tr["Indicateur_Macro_Officiel"].fillna("") + " " + tr["Capacite_Infra"].fillna(""))
        tr = tr[hay.str.contains(txt.strip(), case=False, regex=False)]
    tdf = pd.DataFrame({"Mois": tr["Date"].dt.strftime("%Y-%m"), "Réseau": tr["Reseau"], "Statut (fichier)": tr["Statut_Donnee"],
                        "Type": tr["Type_Donnee"], "Source_Reference": tr["Source_Reference"],
                        "Événement vérifié": tr["Evenement_Reel_Verifie"], "Indicateur macro (texte)": tr["Indicateur_Macro_Officiel"],
                        "Origine": tr["Origine"]})
    st.caption(f"{len(tdf)} observation(s) affichée(s).")
    show_table(tdf, "q_trace", "tracabilite.csv", height=380)

    st.markdown("#### Limites du jeu de données")
    lim = []
    r = full[full["En_Service"] & (full["Indice"] > 0) & full["Flux"].notna()].assign(rt=lambda x: x["Flux"] / x["Indice"])
    if not r.empty:
        sp = r.groupby("Reseau")["rt"].agg(lambda s: (s.max() / s.min() - 1) * 100).max()
        bases = r.groupby("Reseau")["rt"].mean().round(0)
        if sp < 1:
            lim.append("L'<b>indice de fréquentation « base 100 »</b> est égal au flux divisé par une constante propre à chaque réseau "
                       f"(écart maximal observé {fnum(sp, 2)} %, bases : " + ", ".join(f"{k} ≈ {fnum(v)}" for k, v in bases.items()) +
                       "). Il n'apporte aucune information indépendante du flux et ne se compare pas d'un réseau à l'autre.")
    off_meas = int(((full["Type_Donnee"] == "Officielle") & (full["Usagers_ou_Vehicules_Jour_Estime"] > 0)).sum())
    lim.append(f"<b>Aucune observation officielle ne porte de mesure de fréquentation</b> ({off_meas} avec flux positif sur {len(full)}) : "
               "flux, temps de trajet et saturation sont modélisés ou mixtes.")
    lim.append("Les valeurs sont des <b>estimations journalières mensuelles</b> (colonne « …_Estime ») : leur précision n'est pas documentée, "
               "aucune marge d'erreur n'est fournie.")
    lim.append("<b>Échantillon réduit</b> : au plus 60 mois par réseau ; le busway n'a que 22 mois d'exploitation, avec saisonnalité sur 2 cycles seulement."
               if (full["Reseau"] == "Busway de Casablanca").any() else "<b>Échantillon réduit</b> : au plus 60 mois par réseau.")
    if full.groupby("Reseau")["Zone"].nunique().max() == 1:
        lim.append("<b>Zone et réseau sont confondus</b> : chaque réseau n'appartient qu'à une zone, et il n'y a que 2 zones. "
                   "Un écart « entre zones » ne peut pas être séparé d'un écart entre réseaux. Aucune coordonnée géographique.")
    lim.append("La colonne « Indicateur_Macro_Officiel » est un <b>texte descriptif</b> (par ex. chiffres ONCF nationaux), pas une série "
               "numérique régionale ; elle ne sert pas aux calculs.")
    lim.append("Les <b>tarifs</b> varient par paliers (quelques valeurs distinctes par réseau) : peu informatifs pour les tendances.")
    lim.append("Flux en <b>passagers/jour</b> (tramway, busway, train) et <b>véhicules/jour</b> (autoroutes) : l'unité exacte est déduite "
               "du nom du réseau ; elle devrait être confirmée auprès de la source.")
    lim.append("Les ruptures de série (ouverture du busway en mars 2024, des lignes T3/T4 en septembre 2024, de l'A31 en novembre 2025) "
               "modifient durablement les niveaux : les comparaisons avant/après ne mesurent pas un effet causal.")
    for t in lim:
        st.markdown(f"- {t}", unsafe_allow_html=True)

    st.divider()
    import_ui(full, main_df)


def section_method(full, o):
    section_header("09 — Cadre méthodologique", "Périmètre, définitions, méthodes et précautions d'interprétation.")
    nets = order_nets(full["Reseau"].unique())
    st.markdown(f"""
**Périmètre géographique.** Zones présentes dans le fichier : {", ".join(f"« {z} »" for z in o['zones'])}. Aucune géométrie n'est fournie.

**Période d'étude.** {fmonth(full['Date'].min())} → {fmonth(full['Date'].max())}, pas **mensuel** ({full['Date'].nunique()} mois).
Une période personnalisée retient les mois qui chevauchent l'intervalle choisi.

**Réseaux étudiés.** {", ".join(nets)} (colonne *Segment* du fichier).
""")
    st.markdown("#### Définitions des indicateurs")
    defs = pd.DataFrame([
        ("Flux journalier estimé", "Usagers_ou_Vehicules_Jour_Estime", "Passagers/jour (tramway, busway, train) ou véhicules/jour (autoroutes), estimation mensuelle.", "Jamais additionné entre natures différentes."),
        ("Indice de fréquentation", "Indice_Frequentation_Base100", "Flux rapporté à une base propre à chaque réseau (= 100).", "Redondant avec le flux ; non comparable entre réseaux."),
        ("Temps de trajet moyen", "Temps_Trajet_Moyen_Min", "Minutes ; définition du trajet non précisée.", "Comparaison entre réseaux prudente."),
        ("Taux de saturation", "Taux_Saturation_Pct", "Pourcentage de charge ; méthode non précisée.", "Seuil d'alerte = paramètre utilisateur."),
        ("Tarif moyen", "Tarif_Moyen_MAD", "Dirhams ; titre de transport ou péage selon le réseau.", "Nature différente selon le réseau."),
        ("Longueur exploitée", "Reseau_Km_Reel", "Kilomètres du réseau ; 0 = pas encore exploité.", "Les 0 sont conservés pour le linéaire."),
        ("Capacité", "Capacite_Infra", "Texte libre ; lignes, stations, voies, trains/heure extraits s'ils sont écrits.", "Pas de capacité chiffrée."),
    ], columns=["Indicateur", "Colonne source", "Définition", "Précaution"])
    show_table(defs, "m_defs", "definitions_indicateurs.csv", download=False)
    st.markdown("""
#### Règles de traitement
- **Valeurs manquantes ou négatives** : exclues des calculs concernés (jamais remplacées).
- **Réseau hors exploitation** : lorsque flux, temps et saturation valent simultanément 0 (busway avant mars 2024), ces 0 signifient « non exploité ». Ils restent visibles dans les tableaux bruts mais sont exclus des moyennes, courbes et variations.
- **Effectifs** : l'effectif n (nombre de mois) accompagne les statistiques ; moins de 12 mois = lecture prudente, moins de 12 points = pas de détection d'atypiques.
- **Agrégation annuelle** : moyenne des valeurs mensuelles de l'année (pas une somme).
- **Variations** : mensuelles entre mois consécutifs ; annuelles par rapport au même mois de l'année précédente ; en % si la base est > 0.
- **Valeurs atypiques** : descriptif (score z modifié sur l'écart à la médiane glissante), sans correction.
- **Normalisation** (100 = premier mois en service) : transformation d'affichage, non stockée.

#### Données officielles, modélisées et mixtes
- **Officielle** (*Reelle_Officielle*) : information de source officielle ; dans ce fichier uniquement l'état « en travaux » du busway avant son ouverture.
- **Modélisée (IA)** (*Modelisee_IA_sur_Reperes_Reels*) : valeurs produites par un modèle à partir de repères réels (chiffres annuels, événements) ; ce sont des **estimations**, pas des observations.
- **Mixte** (*Reelle_Officielle_et_Modelisee_IA*) : repère officiel combiné à une modélisation, sans détail de la part de chacun.

#### Précautions d'interprétation
- Corrélation n'est pas causalité ; un événement vérifié proche d'une variation est une coïncidence temporelle.
- Aucun modèle prédictif n'est proposé : 60 observations mensuelles modélisées par réseau ne permettraient pas une prévision validée.
- Les données modélisées servent à lire des ordres de grandeur et des profils ; elles ne remplacent pas des comptages d'exploitation.

#### Fonctionnalités volontairement absentes
- **Carte géographique** : le fichier ne fournit aucune coordonnée.
- **Capacité chiffrée** : le fichier n'en contient pas (texte seulement).
- **Prévisions** : non justifiables ni validables avec ces données.
- **Comparaison officiel vs modélisé sur les flux** : impossible, aucune mesure officielle de flux n'existe.
""")


def section_data(d, full):
    section_header("10 — Données filtrées et exports", "Consultez, téléchargez et exportez les résultats de la sélection active.")
    cols = ["Date", "Reseau", "Zone", "Phase", "Type_Donnee", "Statut_Donnee", "Reseau_Km_Reel", "Capacite_Infra",
            "Usagers_ou_Vehicules_Jour_Estime", "Unite_Flux", "Indice_Frequentation_Base100", "Temps_Trajet_Moyen_Min",
            "Taux_Saturation_Pct", "Tarif_Moyen_MAD", "Indicateur_Macro_Officiel", "Evenement_Reel_Verifie", "Source_Reference", "Origine"]
    out = d[cols].copy()
    out["Date"] = out["Date"].dt.strftime("%Y-%m")
    st.caption(f"{len(out)} ligne(s) sur {len(full)} après application des filtres.")
    st.dataframe(out, hide_index=True, height=420, **stretch_kw(st.dataframe))
    fmt = st.radio("Format du CSV", ["Excel France (séparateur « ; », décimale « , »)", "Standard (séparateur « , », décimale « . »)"],
                   horizontal=True, key="csv_fmt")
    sep, dec = (";", ",") if fmt.startswith("Excel") else (",", ".")
    st.download_button("⬇ Télécharger les données filtrées (CSV)", data=out.to_csv(index=False, sep=sep, decimal=dec).encode("utf-8-sig"),
                       file_name="mobilite_casa_settat_filtre.csv", mime="text/csv", key="dl_filtered")
    st.caption("Le CSV contient les colonnes d'origine (valeurs brutes, y compris les 0 hors exploitation) plus « Phase », « Type_Donnee », « Unite_Flux » et « Origine ».")

    st.markdown("#### Export des graphiques")
    st.caption("Chaque graphique possède une icône appareil photo (en haut à droite) pour l'enregistrer en PNG. "
               "Vous pouvez aussi exporter plusieurs graphiques interactifs dans un seul fichier HTML (connexion internet requise à l'ouverture pour charger Plotly).")
    keys = list(FIG_REGISTRY)
    sel = st.multiselect("Graphiques à exporter", keys, default=keys, format_func=lambda k: FIG_REGISTRY[k][0])
    if sel and st.checkbox("Préparer le fichier HTML", key="exp_prepare"):
        parts = []
        for i, k in enumerate(sel):
            title, fig = FIG_REGISTRY[k]
            parts.append(f"<h2 style='font-family:Segoe UI,Arial;color:#0B2545'>{esc(title)}</h2>" + fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
        doc = ("<html><head><meta charset='utf-8'><title>Observatoire de la mobilité — graphiques</title></head>"
               "<body style='margin:24px;background:#EEF3F7'><h1 style='font-family:Segoe UI,Arial;color:#0B2545'>Observatoire de la mobilité — Casablanca–Settat</h1>"
               + "".join(parts) + "</body></html>")
        st.download_button("⬇ Télécharger les graphiques (HTML)", data=doc.encode("utf-8"), file_name="graphiques_observatoire.html",
                           mime="text/html", key="dl_figs")


# =============================================================================
# 8. PROGRAMME PRINCIPAL
# =============================================================================
def find_main_csv():
    here = Path(__file__).resolve().parent
    for p in (here / CSV_NAME, Path.cwd() / CSV_NAME, here / "data" / CSV_NAME):
        if p.exists():
            return p.read_bytes(), p.name
    return None, None


def run_section(label, fn, *args):
    """Isole chaque section : une erreur n'arrête pas tout le tableau de bord."""
    try:
        fn(*args)
    except Exception as exc:  # noqa: BLE001
        st.error(f"La section « {label} » a rencontré une erreur : {exc}")
        with st.expander("Détails techniques"):
            st.exception(exc)


def main() -> None:
    st.set_page_config(page_title="Observatoire de la mobilité — Casablanca–Settat", page_icon="🚆", layout="wide",
                       initial_sidebar_state="expanded")
    inject_css()

    content, fname = find_main_csv()
    if content is None:
        content = st.session_state.get("main_bytes")
        fname = st.session_state.get("main_name")
    if content is None:
        st.markdown(f'<div class="hero"><h1>{esc(APP_TITLE)}</h1><p>Chargez le fichier principal pour démarrer.</p></div>', unsafe_allow_html=True)
        st.warning(f"Le fichier « {CSV_NAME} » est introuvable à côté de app.py. Placez-le dans le dossier du projet ou chargez-le ici.")
        up = st.file_uploader("Fichier principal (CSV)", type=["csv"], key="main_uploader")
        if up is not None:
            st.session_state["main_bytes"], st.session_state["main_name"] = up.getvalue(), up.name
            st.rerun()
        st.stop()
    try:
        raw = read_csv_cached(content)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Impossible de lire le fichier principal : {exc}")
        st.stop()
    missing = check_structure(raw)
    if missing:
        st.error("Structure invalide — colonnes obligatoires manquantes : " + ", ".join(missing))
        st.stop()
    main_df, notes = prepare_cached(raw, "Fichier principal")
    if main_df.empty:
        st.error("Aucune ligne exploitable dans le fichier principal.")
        st.stop()

    imports = st.session_state.setdefault("imports", [])
    full = combine(main_df, imports)
    o = build_options(full)
    init_filters(o)
    render_sidebar(o, len(imports))
    f = current_filters()
    d = apply_filters(full, f)
    cmap = color_map(o["networks"])

    st.markdown(f'<div class="hero"><h1>{esc(APP_TITLE)}</h1>'
                f'<p>Infrastructures et indicateurs de mobilité · {fmonth(full["Date"].min())} → {fmonth(full["Date"].max())} · '
                f'source : {esc(fname)}</p></div>', unsafe_allow_html=True)
    chips = active_filter_chips(f, o)
    chip_html = f'<span class="chip base">{len(d)} / {len(full)} observations</span>' + "".join(
        f'<span class="chip">{esc(c)}</span>' for c in chips)
    if not chips:
        chip_html += '<span class="chip">Aucun filtre restrictif</span>'
    st.markdown(f'<div class="chips">{chip_html}</div>', unsafe_allow_html=True)
    for n in notes:
        st.warning(n)
    if f["f_start"] > f["f_end"]:
        st.error("La période est invalide (début postérieur à la fin). Corrigez les dates ou réinitialisez les filtres.")
        st.stop()
    if d.empty:
        st.warning("Aucune observation ne correspond aux filtres actifs. Élargissez la sélection ou cliquez sur « Réinitialiser les filtres ».")
        st.stop()

    ds = d[d["En_Service"]]
    ind = f["f_indicator"]
    tabs = st.tabs(["01 Vue générale", "02 Flux", "03 Infrastructures", "04 Temps de trajet", "05 Saturation",
                    "06 Comparateur", "07 Tendances", "08 Qualité", "09 Méthode", "10 Données"])
    with tabs[0]:
        run_section("Vue générale", section_overview, d, ds, cmap)
    with tabs[1]:
        run_section("Flux", section_flux, d, ds, cmap)
    with tabs[2]:
        run_section("Infrastructures", section_infra, d, ds, cmap)
    with tabs[3]:
        run_section("Temps de trajet", section_temps, d, ds, cmap)
    with tabs[4]:
        run_section("Saturation", section_saturation, d, ds, cmap)
    with tabs[5]:
        run_section("Comparateur", section_compare, d, ds, cmap, ind)
    with tabs[6]:
        run_section("Tendances", section_trends, d, ds, cmap, ind)
    with tabs[7]:
        run_section("Qualité", section_quality, full, d, main_df, cmap)
    with tabs[8]:
        run_section("Méthode", section_method, full, o)
    with tabs[9]:
        run_section("Données", section_data, d, full)


main()
