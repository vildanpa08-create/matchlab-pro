# -*- coding: utf-8 -*-
"""
team_history.py - MatchLab Pro için "Takım geçmişi" modülü

Takımı seç; geçmiş maç sonuçlarını ve oranlarını gör. Oran aralığına göre
(favori / underdog) performansı ve benzer oranlı geçmiş maçları karşılaştır.

Mevcut Streamlit uygulamana ekle:

    from team_history import render_team_history

    tab_filtre, tab_takim = st.tabs(["Filtre", "Takım geçmişi"])
    with tab_filtre:
        ...                                   # mevcut filtre sistemin
    with tab_takim:
        render_team_history(tum_gecmis_df)    # FİLTRELENMEMİŞ tam geçmiş veri

df verilmezse CSV / Excel yükleme kutusu açılır. Sütun adlarını otomatik tanır
(football-data.co.uk formatı ve Türkçe başlıklar dahil); tanıyamazsa
"Sütun eşleştirme" bölümünden elle seçebilirsin.

Tek başına çalıştırmak için:  streamlit run team_history.py
Gerekenler: streamlit, pandas (2.0+ önerilir), numpy (Excel için openpyxl)
"""
from __future__ import annotations

import io
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
_TR_MAP = str.maketrans(
    {"ı": "i", "İ": "i", "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u",
     "ş": "s", "Ş": "s", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c"}
)


def _norm(text) -> str:
    """Sütun adını karşılaştırma için sadeleştirir: 'Ev Sahibi' -> 'evsahibi'."""
    t = str(text).translate(_TR_MAP).lower()
    return re.sub(r"[\s_\-\.\(\)/,:]+", "", t)


_ALIASES = {
    "date": ["date", "tarih", "matchdate", "mactarihi", "datetime", "kickoff"],
    "home": ["hometeam", "home", "evsahibi", "evsahibitakim", "ev", "team1", "hometeamname"],
    "away": ["awayteam", "away", "deplasman", "deplasmantakim", "misafir", "konuk", "team2", "awayteamname"],
    "hg": ["fthg", "hg", "homegoals", "homescore", "evgol", "evsahibigol", "evskor"],
    "ag": ["ftag", "ag", "awaygoals", "awayscore", "depgol", "deplasmangol", "depskor"],
    "score": ["score", "skor", "ms", "finalscore", "macsonucu", "sonuc"],
    "league": ["div", "league", "lig", "competition", "turnuva"],
    "season": ["season", "sezon"],
}
_ALIASES = {k: [_norm(a) for a in v] for k, v in _ALIASES.items()}

_GENERIC_1X2 = [
    ("1", "x", "2"), ("ms1", "msx", "ms2"), ("ms1", "ms0", "ms2"),
    ("oran1", "oranx", "oran2"), ("odds1", "oddsx", "odds2"),
    ("homeodds", "drawodds", "awayodds"), ("evoran", "beraberlikoran", "deporan"),
    ("mac1", "macx", "mac2"), ("o1", "ox", "o2"), ("h", "d", "a"),
]
_GENERIC_OU = [("over25", "under25"), ("ust25", "alt25"), ("25ust", "25alt"), ("o25", "u25")]

_BOOKS = {
    "B365": "Bet365", "BW": "Bwin", "IW": "Interwetten", "PS": "Pinnacle", "P": "Pinnacle",
    "WH": "William Hill", "VC": "VC Bet", "BF": "Betfair", "LB": "Ladbrokes",
    "SB": "Sportingbet", "GB": "Gamebookers", "SJ": "Stan James", "BS": "Blue Square",
    "1XB": "1xBet", "Max": "Piyasa en yüksek", "Avg": "Piyasa ortalaması",
}
_BOOKS_LOWER = {k.lower(): v for k, v in _BOOKS.items()}
_PREF = ["Piyasa ortalaması", "Bet365", "Pinnacle", "Oran"]

_BIN_EDGES = [0, 1.40, 1.70, 2.10, 3.00, 1000]
_BIN_LABELS = ["≤1.40", "1.41–1.70", "1.71–2.10", "2.11–3.00", "3.01+"]
_EMOJI = {"G": "🟩 G", "B": "🟨 B", "M": "🟥 M"}
_NONE = "—"
_PD2 = int(pd.__version__.split(".")[0]) >= 2


# ---------------------------------------------------------------------------
# Veri okuma ve yardımcılar
# ---------------------------------------------------------------------------
def _num(s: pd.Series) -> pd.Series:
    """Sayıya çevirir; '1,74' gibi virgüllü ondalıkları da okur."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    txt = s.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(txt, errors="coerce")


def _is_odds(s: pd.Series) -> bool:
    x = _num(s).dropna()
    if len(x) < max(3, int(0.3 * len(s))):
        return False
    return 1.0 < float(x.median()) < 200.0


def _looks_like_score(s: pd.Series) -> bool:
    smp = s.dropna().astype(str).head(60)
    if smp.empty:
        return False
    return bool(smp.str.match(r"^\s*\d+\s*[-:–]\s*\d+\s*$").mean() >= 0.6)


def _parse_dates(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    smp = s.dropna().astype(str).head(30)
    iso = len(smp) > 0 and all(re.match(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", x) for x in smp)
    if _PD2:  # pandas 2+: karışık tarih biçimlerini (gg/aa/yy ve gg/aa/yyyy) birlikte okur
        try:
            return pd.to_datetime(s, dayfirst=not iso, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            pass
    return pd.to_datetime(s, dayfirst=not iso, errors="coerce")


def _sniff_sep(first_line: str) -> str:
    return max([",", ";", "\t"], key=first_line.count)


@st.cache_data(show_spinner=False)
def _read_bytes(name: str, data: bytes) -> pd.DataFrame:
    """Yüklenen CSV / Excel dosyasını okur."""
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "cp1254", "latin-1"):
        try:
            head = data[:4096].decode(enc, errors="ignore").splitlines()
            sep = _sniff_sep(head[0] if head else ",")
            return pd.read_csv(io.BytesIO(data), sep=sep, encoding=enc,
                               engine="python", on_bad_lines="skip")
        except UnicodeDecodeError as exc:
            last_err = exc
    raise ValueError(f"{name} okunamadı: {last_err}")


# ---------------------------------------------------------------------------
# Sütun tanıma
# ---------------------------------------------------------------------------
def detect_columns(df: pd.DataFrame) -> Dict[str, str]:
    """Tarih, takımlar, gol/skor, lig ve sezon sütunlarını bulur."""
    lookup: Dict[str, str] = {}
    for c in df.columns:
        lookup.setdefault(_norm(c), c)
    found: Dict[str, str] = {}
    for key, names in _ALIASES.items():
        for n in names:
            if n in lookup:
                found[key] = lookup[n]
                break
    for key in ("home", "away"):
        if key in found and pd.api.types.is_numeric_dtype(df[found[key]]):
            found.pop(key)
    for key in ("hg", "ag"):
        if key in found and _num(df[found[key]]).notna().mean() < 0.5:
            found.pop(key)
    if "score" in found and not _looks_like_score(df[found["score"]]):
        found.pop("score")
    return found


def _book_label(prefix: str) -> str:
    p = prefix.strip()
    low = p.lower()
    closing = low.endswith("c") and low[:-1] in _BOOKS_LOWER
    base = low[:-1] if closing else low
    name = _BOOKS_LOWER.get(base, p)
    return f"{name} (kapanış)" if closing else name


def _rank(label: str) -> Tuple[int, int, str]:
    base = label.replace(" (kapanış)", "")
    r = _PREF.index(base) if base in _PREF else len(_PREF)
    return (1 if "kapanış" in label else 0, r, label)


def detect_1x2_sets(df: pd.DataFrame) -> Dict[str, Tuple[str, str, str]]:
    """1-X-2 oran sütun gruplarını bulur (B365H/D/A, AvgH/D/A, MS1/MSX/MS2 ...)."""
    cols = list(df.columns)
    colset = set(cols)
    sets: Dict[str, Tuple[str, str, str]] = {}
    for c in cols:
        if c.endswith("H") and len(c) > 1:
            p = c[:-1]
            d, a = p + "D", p + "A"
            if d in colset and a in colset and all(_is_odds(df[x]) for x in (c, d, a)):
                sets[_book_label(p)] = (c, d, a)
    lookup: Dict[str, str] = {}
    for c in cols:
        lookup.setdefault(_norm(c), c)
    for a, b, c in _GENERIC_1X2:
        if a in lookup and b in lookup and c in lookup:
            trio = (lookup[a], lookup[b], lookup[c])
            if all(_is_odds(df[x]) for x in trio):
                sets["Oran" if "Oran" not in sets else f"Oran ({'/'.join(trio)})"] = trio
                break
    return dict(sorted(sets.items(), key=lambda kv: _rank(kv[0])))


def detect_ou_sets(df: pd.DataFrame) -> Dict[str, Tuple[str, str]]:
    """2.5 üst / alt oran sütun çiftlerini bulur."""
    lookup: Dict[str, str] = {}
    for c in df.columns:
        lookup.setdefault(_norm(c), c)
    sets: Dict[str, Tuple[str, str]] = {}
    for nc, c in lookup.items():
        if nc.endswith(">25") and len(nc) > 3:
            under = lookup.get(nc[:-3] + "<25")
            if under and _is_odds(df[c]) and _is_odds(df[under]):
                sets[_book_label(str(c).split(">")[0])] = (c, under)
    if not sets:
        for a, b in _GENERIC_OU:
            if a in lookup and b in lookup and _is_odds(df[lookup[a]]) and _is_odds(df[lookup[b]]):
                sets["Oran"] = (lookup[a], lookup[b])
                break
    return dict(sorted(sets.items(), key=lambda kv: _rank(kv[0])))


# ---------------------------------------------------------------------------
# Hazırlama ve hesaplama
# ---------------------------------------------------------------------------
def prepare_matches(
    df: pd.DataFrame,
    cols: Dict[str, Optional[str]],
    odds: Optional[Tuple[str, str, str]] = None,
    ou: Optional[Tuple[str, str]] = None,
) -> pd.DataFrame:
    """Ham tabloyu standart maç tablosuna çevirir (Tarih, Ev, Dep, HG, AG, oranlar)."""
    if not (cols.get("home") and cols.get("away")):
        raise ValueError("Ev sahibi ve deplasman takım sütunlarını seçmelisin.")
    n = pd.DataFrame(index=df.index)
    if cols.get("date"):
        n["Tarih"] = _parse_dates(df[cols["date"]])
    else:
        n["Tarih"] = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    n["Ev"] = df[cols["home"]].astype(str).str.strip()
    n["Dep"] = df[cols["away"]].astype(str).str.strip()

    if cols.get("hg") and cols.get("ag"):
        n["HG"] = _num(df[cols["hg"]])
        n["AG"] = _num(df[cols["ag"]])
    elif cols.get("score"):
        sc = df[cols["score"]].astype(str).str.extract(r"(\d+)\s*[-:–]\s*(\d+)")
        n["HG"] = pd.to_numeric(sc[0], errors="coerce")
        n["AG"] = pd.to_numeric(sc[1], errors="coerce")
    else:
        raise ValueError("Gol sütunlarını (ev / deplasman) ya da skor sütununu seçmelisin.")

    if cols.get("league"):
        n["Lig"] = df[cols["league"]].astype(str).str.strip()
    if cols.get("season"):
        n["Sezon"] = df[cols["season"]].astype(str).str.strip()

    for i, name in enumerate(("O1", "OX", "O2")):
        n[name] = _num(df[odds[i]]).where(lambda x: x > 1.0) if odds else np.nan
    for i, name in enumerate(("OUst", "OAlt")):
        n[name] = _num(df[ou[i]]).where(lambda x: x > 1.0) if ou else np.nan

    n = n.dropna(subset=["HG", "AG"])
    bad = {"", "nan", "None", "NaN"}
    n = n[~n["Ev"].isin(bad) & ~n["Dep"].isin(bad)]
    n["HG"] = n["HG"].astype(int)
    n["AG"] = n["AG"].astype(int)
    return n.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def _prepared(df: pd.DataFrame, cols: tuple, odds, ou) -> pd.DataFrame:
    return prepare_matches(df, dict(cols), odds, ou)


def team_view(m: pd.DataFrame, team: str) -> pd.DataFrame:
    """Seçilen takımın bakış açısıyla maç listesi (en yeni üstte)."""
    parts: List[pd.DataFrame] = []
    home = m[m["Ev"] == team].copy()
    away = m[m["Dep"] == team].copy()
    if not home.empty:
        home["Yer"], home["Rakip"] = "Ev", home["Dep"]
        home["GF"], home["GA"] = home["HG"], home["AG"]
        home["O_Takim"], home["O_Rakip"] = home["O1"], home["O2"]
        parts.append(home)
    if not away.empty:
        away["Yer"], away["Rakip"] = "Dep", away["Ev"]
        away["GF"], away["GA"] = away["AG"], away["HG"]
        away["O_Takim"], away["O_Rakip"] = away["O2"], away["O1"]
        parts.append(away)
    if not parts:
        return pd.DataFrame()
    v = pd.concat(parts, ignore_index=True)
    v = v.sort_values("Tarih", ascending=False, na_position="last", kind="mergesort")
    v = v.reset_index(drop=True)

    v["Sonuc"] = np.where(v["GF"] > v["GA"], "G", np.where(v["GF"] == v["GA"], "B", "M"))
    v["Mac"] = v["Ev"] + " " + v["HG"].astype(str) + "-" + v["AG"].astype(str) + " " + v["Dep"]
    v["ToplamGol"] = v["HG"] + v["AG"]
    v["KG"] = (v["HG"] > 0) & (v["AG"] > 0)
    v["Ust25"] = v["ToplamGol"] >= 3

    # Oranın ima ettiği ihtimal (bahisçi payı çıkarılmış); 1-X-2 eksikse ham 1/oran
    inv1, invx, inv2 = 1 / v["O1"], 1 / v["OX"], 1 / v["O2"]
    tot = inv1 + invx + inv2
    p_home, p_away = inv1 / tot, inv2 / tot
    p_norm = np.where(v["Yer"] == "Ev", p_home, p_away)
    v["p_takim"] = np.where(np.isfinite(p_norm), p_norm, 1 / v["O_Takim"])
    v["ROI"] = np.where(v["O_Takim"].notna(),
                        np.where(v["Sonuc"] == "G", v["O_Takim"] - 1, -1.0), np.nan)
    v["Rol"] = np.where(
        v["O_Takim"].notna() & v["O_Rakip"].notna(),
        np.where(v["O_Takim"] < v["O_Rakip"], "Favori", "Underdog"), "")
    return v


def summarize(v: pd.DataFrame) -> Dict[str, object]:
    n = len(v)
    if n == 0:
        return {}
    w, d = int((v["Sonuc"] == "G").sum()), int((v["Sonuc"] == "B").sum())
    out: Dict[str, object] = {
        "n": n, "gbm": f"{w}-{d}-{n - w - d}", "win_pct": 100 * w / n,
        "gf": float(v["GF"].mean()), "ga": float(v["GA"].mean()),
        "over25": 100 * float(v["Ust25"].mean()), "btts": 100 * float(v["KG"].mean()),
        "cs": 100 * float((v["GA"] == 0).mean()),
        "avg_odds": float(v["O_Takim"].mean()) if v["O_Takim"].notna().any() else None,
        "roi": 100 * float(v["ROI"].mean()) if v["ROI"].notna().any() else None,
    }
    return out


def band_table(v: pd.DataFrame) -> pd.DataFrame:
    """Takımın kendi galibiyet oranına göre aralıklara bölünmüş sonuç tablosu."""
    t = v.dropna(subset=["O_Takim"]).copy()
    if t.empty:
        return pd.DataFrame()
    t["Aralik"] = pd.cut(t["O_Takim"], bins=_BIN_EDGES, labels=_BIN_LABELS)
    rows = []
    for label in _BIN_LABELS:
        g = t[t["Aralik"] == label]
        if g.empty:
            continue
        n = len(g)
        w, d = int((g["Sonuc"] == "G").sum()), int((g["Sonuc"] == "B").sum())
        rows.append({
            "Oran aralığı": label,
            "Maç": n,
            "G-B-M": f"{w}-{d}-{n - w - d}",
            "Galibiyet %": round(100 * w / n, 1),
            "Oranın ima ettiği %": round(100 * float(g["p_takim"].mean()), 1),
            "ROI %": round(100 * float(g["ROI"].mean()), 1),
        })
    return pd.DataFrame(rows)


def form_string(v: pd.DataFrame, k: int = 5) -> str:
    return " ".join(_EMOJI[x].split()[0] for x in v["Sonuc"].head(k))


# ---------------------------------------------------------------------------
# Arayüz
# ---------------------------------------------------------------------------
def _show(df: pd.DataFrame, config: Optional[dict] = None) -> None:
    """st.dataframe'i Streamlit sürümüne göre güvenli çağırır."""
    kw = {}
    if config and hasattr(st, "column_config"):
        kw["column_config"] = config
    for extra in ({"width": "stretch", "hide_index": True},
                  {"use_container_width": True, "hide_index": True}, {}):
        try:
            st.dataframe(df, **kw, **extra)
            return
        except Exception:
            continue


def _pick(container, label: str, options: List[str], default: Optional[str], key: str) -> Optional[str]:
    idx = options.index(default) if default in options else 0
    val = container.selectbox(label, options, index=idx, key=key)
    return None if val == _NONE else val


def _mapping_ui(df: pd.DataFrame, kp: str):
    """Sütunları otomatik tanır; gerekirse elle seçtirir."""
    det = detect_columns(df)
    sets1 = detect_1x2_sets(df)
    sets_ou = detect_ou_sets(df)
    has_goals = (det.get("hg") and det.get("ag")) or det.get("score")
    needs_fix = not (det.get("home") and det.get("away") and has_goals)
    options = [_NONE] + [str(c) for c in df.columns]

    with st.expander("Sütun eşleştirme", expanded=needs_fix):
        if needs_fix:
            st.caption("Bazı sütunları tanıyamadım. Takım ve skor sütunlarını seç.")
        else:
            st.caption("Sütunlar otomatik tanındı. Yanlışsa buradan düzelt.")
        c1, c2 = st.columns(2)
        cols = {
            "date": _pick(c1, "Tarih", options, det.get("date"), f"{kp}_m_date"),
            "home": _pick(c1, "Ev sahibi", options, det.get("home"), f"{kp}_m_home"),
            "away": _pick(c1, "Deplasman", options, det.get("away"), f"{kp}_m_away"),
            "hg": _pick(c2, "Ev sahibi gol", options, det.get("hg"), f"{kp}_m_hg"),
            "ag": _pick(c2, "Deplasman gol", options, det.get("ag"), f"{kp}_m_ag"),
            "score": _pick(c2, "Skor (2-1 gibi; gol sütunu yoksa)", options, det.get("score"), f"{kp}_m_score"),
            "league": _pick(c1, "Lig (isteğe bağlı)", options, det.get("league"), f"{kp}_m_league"),
            "season": _pick(c2, "Sezon (isteğe bağlı)", options, det.get("season"), f"{kp}_m_season"),
        }

        names = list(sets1) + ["Elle seç", "Oran kullanma"]
        src = st.selectbox("1-X-2 oran kaynağı", names,
                           index=0 if sets1 else len(names) - 1, key=f"{kp}_m_src")
        if src == "Elle seç":
            o1 = _pick(st, "Ev sahibi oranı (1)", options, None, f"{kp}_m_o1")
            ox = _pick(st, "Beraberlik oranı (X)", options, None, f"{kp}_m_ox")
            o2 = _pick(st, "Deplasman oranı (2)", options, None, f"{kp}_m_o2")
            odds = (o1, ox, o2) if (o1 and ox and o2) else None
        elif src == "Oran kullanma":
            odds = None
        else:
            odds = sets1[src]

        ou_names = list(sets_ou) + ["Kullanma"]
        ou_default = ou_names.index(src) if src in sets_ou else (0 if sets_ou else len(ou_names) - 1)
        ou_src = st.selectbox("2.5 üst / alt oran kaynağı", ou_names, index=ou_default, key=f"{kp}_m_ou")
        ou = sets_ou.get(ou_src)
    return cols, odds, ou, (src if odds else None)


def render_team_history(df: Optional[pd.DataFrame] = None, key_prefix: str = "th") -> None:
    """Takım seçip geçmiş maç sonuçlarını ve oranlarını gösterir."""
    kp = key_prefix
    st.subheader("Takım geçmişi")
    st.caption("Takımı seç; geçmiş maç sonuçlarını ve oranlarını gör.")

    if df is None:
        files = st.file_uploader("Geçmiş maç verisi (CSV veya Excel)", type=["csv", "xlsx", "xls"],
                                 accept_multiple_files=True, key=f"{kp}_upload")
        if not files:
            st.info("Başlamak için sezon dosyalarını yükle. Birden fazla sezonu birlikte yükleyebilirsin.")
            return
        try:
            df = pd.concat([_read_bytes(f.name, f.getvalue()) for f in files], ignore_index=True)
        except Exception as exc:  # okuma hatası kullanıcıya açıkça gösterilir
            st.error(f"Dosya okunamadı: {exc}")
            return

    df = df.copy()
    df.columns = [str(c) for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    if df.empty:
        st.warning("Veri boş. Geçmiş maçları içeren bir tablo ver.")
        return

    cols, odds, ou, odds_name = _mapping_ui(df, kp)
    try:
        m = _prepared(df, tuple(sorted((k, v) for k, v in cols.items() if v)), odds, ou)
    except ValueError as exc:
        st.warning(str(exc))
        return
    if m.empty:
        st.warning("Skoru olan maç bulunamadı. Gol veya skor sütununu kontrol et.")
        return

    has_odds = bool(m["O1"].notna().any() or m["O2"].notna().any())
    has_ou = bool(m["OUst"].notna().any())

    teams = sorted(set(m["Ev"]) | set(m["Dep"]), key=lambda t: t.casefold())
    c1, c2 = st.columns(2)
    team = c1.selectbox("Takım", ["Takım seç"] + teams, key=f"{kp}_team")
    if team == "Takım seç":
        st.caption(f"{len(m):,} maç ve {len(teams)} takım yüklendi. Bir takım seç.".replace(",", "."))
        return
    v_all = team_view(m, team)
    opps = sorted(v_all["Rakip"].unique(), key=lambda t: t.casefold())
    opp = c2.selectbox("Rakip (isteğe bağlı)", ["Hepsi"] + opps, key=f"{kp}_opp")

    c3, c4 = st.columns(2)
    venue = c3.radio("Yer", ["Hepsi", "Ev", "Deplasman"], horizontal=True, key=f"{kp}_venue")
    last_n = c4.select_slider("Son maç sayısı", options=[5, 10, 20, 50, 100, 0], value=20,
                              format_func=lambda x: "Tümü" if x == 0 else str(x), key=f"{kp}_n")

    v = v_all
    with st.expander("Daha fazla filtre"):
        if "Lig" in v.columns and v["Lig"].nunique() > 1:
            sel = st.multiselect("Lig", sorted(v["Lig"].unique()), key=f"{kp}_league")
            if sel:
                v = v[v["Lig"].isin(sel)]
        if "Sezon" in v.columns and v["Sezon"].nunique() > 1:
            sel = st.multiselect("Sezon", sorted(v["Sezon"].unique()), key=f"{kp}_season")
            if sel:
                v = v[v["Sezon"].isin(sel)]
        if v["Tarih"].notna().any():
            dmin, dmax = v["Tarih"].min().date(), v["Tarih"].max().date()
            rng = st.date_input("Tarih aralığı", value=(dmin, dmax), min_value=dmin,
                                max_value=dmax, key=f"{kp}_dates")
            if isinstance(rng, (tuple, list)) and len(rng) == 2:
                lo, hi = pd.Timestamp(rng[0]), pd.Timestamp(rng[1])
                v = v[v["Tarih"].isna() | ((v["Tarih"] >= lo) & (v["Tarih"] <= hi))]
        if has_odds:
            role = st.radio("Oran rolü", ["Hepsi", "Favori", "Underdog"], horizontal=True, key=f"{kp}_role")
            if role != "Hepsi":
                v = v[v["Rol"] == role]
            if st.checkbox("Benzer oranlı maçlar (takımın kendi galibiyet oranı)", key=f"{kp}_sim"):
                s1, s2 = st.columns(2)
                lo_o = s1.number_input("En düşük oran", min_value=1.01, max_value=100.0,
                                       value=1.50, step=0.05, key=f"{kp}_lo")
                hi_o = s2.number_input("En yüksek oran", min_value=1.01, max_value=100.0,
                                       value=2.00, step=0.05, key=f"{kp}_hi")
                v = v[v["O_Takim"].between(lo_o, hi_o)]

    if opp != "Hepsi":
        v = v[v["Rakip"] == opp]
    if venue != "Hepsi":
        v = v[v["Yer"] == ("Ev" if venue == "Ev" else "Dep")]
    v_filtered = v
    v = v.head(last_n) if last_n else v

    if v.empty:
        st.warning("Bu filtrelerle maç bulunamadı. Filtreleri gevşet ya da son maç sayısını artır.")
        return

    s = summarize(v)
    st.caption(f"Son 5 (en yeni solda): {form_string(v)}")
    a1, a2, a3 = st.columns(3)
    a1.metric("G-B-M", s["gbm"], help=f"{s['n']} maç")
    a2.metric("Galibiyet", f"%{s['win_pct']:.0f}")
    a3.metric("Gol ort.", f"{s['gf']:.1f} - {s['ga']:.1f}", help="Atılan - yenilen")
    b1, b2, b3 = st.columns(3)
    b1.metric("2.5 üst", f"%{s['over25']:.0f}")
    b2.metric("KG var", f"%{s['btts']:.0f}")
    if s["roi"] is not None:
        b3.metric("ROI", f"%{s['roi']:.0f}",
                  help="Her maçta takımın galibiyetine 1 birim oynansaydı ortalama getiri.")
    else:
        b3.metric("Temiz kâğıt", f"%{s['cs']:.0f}")

    # Maç tablosu
    show = pd.DataFrame({
        "Tarih": v["Tarih"].dt.strftime("%d.%m.%Y").fillna(""),
        "Yer": v["Yer"],
        "Maç": v["Mac"],
        "Sonuç": v["Sonuc"].map(_EMOJI),
    })
    if "Lig" in v.columns:
        show.insert(1, "Lig", v["Lig"])
    config = {}
    if has_odds:
        show["Takım oranı"] = v["O_Takim"]
        show["Beraberlik"] = v["OX"]
        show["Rakip oranı"] = v["O_Rakip"]
    if has_ou:
        show["2.5 üst"] = v["OUst"]
        show["2.5 alt"] = v["OAlt"]
    if hasattr(st, "column_config"):
        for col in ("Takım oranı", "Beraberlik", "Rakip oranı", "2.5 üst", "2.5 alt"):
            if col in show.columns:
                config[col] = st.column_config.NumberColumn(col, format="%.2f")
    st.markdown("**Maçlar**")
    _show(show, config)
    st.download_button("CSV indir", show.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{team.replace(' ', '_')}_gecmis.csv", mime="text/csv",
                       key=f"{kp}_dl")

    # Oran aralığına göre performans
    if has_odds:
        bt = band_table(v_filtered)
        if not bt.empty:
            st.markdown("**Oran aralığına göre sonuçlar**")
            st.caption(
                "Takımın kendi galibiyet oranına göre. 'Oranın ima ettiği' sütunu bahisçi payı "
                "çıkarılmış ihtimaldir; galibiyet yüzdesi bundan yüksekse takım piyasanın "
                "beklentisini aşmıştır. 10 maçtan az örneklemde dikkatli yorumla."
                + (f" Oran kaynağı: {odds_name}." if odds_name else ""))
            _show(bt)
    else:
        st.info("Veride 1-X-2 oranı bulunamadı; oran analizi gizlendi. "
                "Sütun eşleştirme bölümünden oran sütunlarını seçebilirsin.")


def _main() -> None:
    st.set_page_config(page_title="Takım geçmişi", layout="wide")
    render_team_history()


if __name__ == "__main__":
    _main()
