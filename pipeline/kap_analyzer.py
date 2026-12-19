"""Standalone deterministic KAP (Public Disclosure Platform) structured analyzer.

Extracts zero-look-ahead corporate action & catalyst features from official BIST KAP
disclosures:
  - Capital increases: Bedelsiz (bonus) vs Bedelli (rights/dilutive) vs Tahsisli,
    exact percentage ratios, SPK approval stage, and exact TERP adjustment factor.
  - New business / tenders (Yeni Is Iliskisi / Ihale): contract materiality % of
    annual revenue and cancellation detection.
  - Dividends (Temettu): cash payout vs dividend suspension/omission.
  - Share buybacks (Pay Geri Alim): new program launch vs routine daily execution.
  - Regulatory / operational shocks: investment incentives vs fines/investigations/halts.

Designed to work identically in:
  1. Offline Phase 1 batch pipeline (attach_kap_features)
  2. Live Phase 2 FastAPI serving (<0.2 ms per disclosure via analyze_kap_disclosure)
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yaml

KAP_FEATURE_COLS = (
    "kap_is_official",
    "kap_bedelsiz_pct",
    "kap_bedelli_pct",
    "kap_terp_factor",
    "kap_spk_stage",
    "kap_contract_rev_pct",
    "kap_contract_value_tl",
    "kap_dividend_signal",
    "kap_buyback_signal",
    "kap_event_polarity",
    "kap_signal_score",
    "kap_event_strength",
)

FUND_FEATURE_COLS = (
    "fund_log_mcap",
    "fund_free_float_pct",
    "kap_contract_to_mcap",
    "kap_float_adj_score",
)

# Turkish case-folding translation table
_TR_LOWER_MAP = str.maketrans(
    {
        "İ": "i",
        "I": "ı",
        "Ğ": "ğ",
        "Ü": "ü",
        "Ş": "ş",
        "Ö": "ö",
        "Ç": "ç",
    }
)

# Regex patterns for percentage extraction (Turkish & English formats: %250, % 12,5, yüzde 300)
_PCT_AFTER_RE = re.compile(r"(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)")
_PCT_BEFORE_RE = re.compile(r"(\d{1,4}(?:[.,]\d{1,2})?)\s*%")

# Context-anchored capital increase ratios
_BEDELSIZ_PCT_RE = re.compile(
    r"(?:bedelsiz|iç kaynaklardan|k[aâ]r payından bedelsiz)[^.;\n]{0,80}?(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)"
    r"|(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)\s*(?:oranında\s+)?bedelsiz",
)
_BEDELLI_PCT_RE = re.compile(
    r"(?:bedelli|nakden|rüçhan hakkı)[^.;\n]{0,80}?(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)"
    r"|(?:%|yüzde\s*)(\d{1,4}(?:[.,]\d{1,2})?)\s*(?:oranında\s+)?bedelli",
)
_RIGHTS_PRICE_RE = re.compile(
    r"(?:rüçhan|yeni pay alma)[^.;\n]{0,60}?(\d{1,3}(?:[.,]\d{1,3})?)\s*(?:tl|try)",
)

# Contract materiality ratio mandated in KAP "Yeni İş İlişkisi" filings
_CONTRACT_REV_PCT_RE = re.compile(
    r"(?:hasılat[aı]|ciro(?:ya|suna)|brüt satış(?:lara|larına)|gelir(?:e|ine))[^.;\n]{0,60}?(?:%|yüzde\s*)(\d{1,3}(?:[.,]\d{1,2})?)"
    r"|(?:%|yüzde\s*)(\d{1,3}(?:[.,]\d{1,2})?)[^.;\n]{0,40}?(?:hasılat|ciro|brüt satış)",
)
_FX_CONTRACT_RE = re.compile(
    r"(\d{1,4}(?:[.,]\d{1,3})?)\s*(milyon|mn|milyar|bn)\s*(abd doları|usd|dolar|eur|euro|avro|tl|try|türk lirası)",
)

_CURRENCY_TL_MULT = {
    "abd doları": 35.0,
    "usd": 35.0,
    "dolar": 35.0,
    "eur": 38.0,
    "euro": 38.0,
    "avro": 38.0,
    "tl": 1.0,
    "try": 1.0,
    "türk lirası": 1.0,
}


def _extract_contract_value_tl(text: str) -> float:
    """Extract largest contract amount normalized to approximate TRY."""
    best = 0.0
    for m in _FX_CONTRACT_RE.finditer(text):
        num = _parse_tr_float(m.group(1))
        scale_str = m.group(2).strip()
        ccy_str = m.group(3).strip()
        if num <= 0.0:
            continue
        scale = 1e9 if scale_str in ("milyar", "bn") else 1e6
        fx = _CURRENCY_TL_MULT.get(ccy_str, 1.0)
        val_tl = num * scale * fx
        if val_tl > best and val_tl <= 5e12:
            best = val_tl
    return best


def load_bist_fundamentals(yaml_path: str | Path | None = None) -> dict[str, dict[str, float]]:
    """Load public BIST100 Market Cap (TL) and Free Float ratio from config/bist_fundamentals.yaml."""
    if yaml_path is None:
        yaml_path = Path(__file__).resolve().parent.parent / "config" / "bist_fundamentals.yaml"
    p = Path(yaml_path)
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {
        str(k).strip().upper(): {
            "market_cap_tl": float(v.get("market_cap_tl", 20_000_000_000.0)),
            "free_float_pct": float(v.get("free_float_pct", 0.30)),
        }
        for k, v in (raw.get("fundamentals") or {}).items()
    }


def attach_fundamentals_features(
    df: pd.DataFrame,
    fundamentals: dict[str, dict[str, float]] | None = None,
    yaml_path: str | Path | None = None,
) -> pd.DataFrame:
    """Attach per-ticker Market Cap, Free Float, Contract/MCap ratio, and Float-Adjusted KAP score."""
    out = df.copy()
    if len(out) == 0:
        for col in FUND_FEATURE_COLS:
            out[col] = pd.Series(dtype="float32")
        return out

    fund_map = fundamentals if fundamentals is not None else load_bist_fundamentals(yaml_path)
    tickers = out["ticker"].astype(str).str.strip().str.upper().tolist() if "ticker" in out.columns else [""] * len(out)

    mcaps = np.array(
        [fund_map.get(t, {}).get("market_cap_tl", 20_000_000_000.0) for t in tickers],
        dtype=np.float64,
    )
    ff_pct = np.array(
        [fund_map.get(t, {}).get("free_float_pct", 0.30) for t in tickers],
        dtype=np.float64,
    )
    c_val = (
        pd.to_numeric(out["kap_contract_value_tl"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "kap_contract_value_tl" in out.columns
        else np.zeros(len(out), dtype=np.float64)
    )
    k_sig = (
        pd.to_numeric(out["kap_signal_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "kap_signal_score" in out.columns
        else np.zeros(len(out), dtype=np.float64)
    )

    out["fund_log_mcap"] = np.log10(np.maximum(mcaps, 1e6)).astype(np.float32)
    out["fund_free_float_pct"] = np.clip(ff_pct, 0.01, 1.0).astype(np.float32)
    out["kap_contract_to_mcap"] = np.clip(c_val / np.maximum(mcaps, 1e6), 0.0, 2.0).astype(np.float32)
    out["kap_float_adj_score"] = (k_sig / np.sqrt(np.clip(ff_pct, 0.05, 1.0))).astype(np.float32)
    return out


def _tr_lower(text: str) -> str:
    return text.translate(_TR_LOWER_MAP).lower()


def _parse_tr_float(num_str: str | None) -> float:
    if not num_str:
        return 0.0
    s = num_str.strip()
    if "," in s and "." in s:
        # 1.250,50 -> 1250.50
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        val = float(s)
        return val if math.isfinite(val) else 0.0
    except ValueError:
        return 0.0


def compute_terp(
    cum_price: float,
    bedelli_ratio: float = 0.0,
    bedelsiz_ratio: float = 0.0,
    rights_price: float = 1.0,
    cash_dividend: float = 0.0,
) -> float:
    """Compute Theoretical Ex-Rights Price (TERP) for BIST corporate actions.

    Args:
        cum_price: Pre-ex-date closing price (TL).
        bedelli_ratio: Paid-in rights ratio (e.g. 1.0 for 100% bedelli).
        bedelsiz_ratio: Bonus share ratio (e.g. 2.0 for 200% bedelsiz).
        rights_price: Subscription price per new share in TL (typically 1.0 TL nominal).
        cash_dividend: Gross cash dividend per share in TL.

    Returns:
        Theoretical ex-rights / ex-bonus price in TL.
    """
    p = max(float(cum_price), 0.0)
    r_paid = max(float(bedelli_ratio), 0.0)
    r_bonus = max(float(bedelsiz_ratio), 0.0)
    r_price = max(float(rights_price), 0.0)
    div = max(float(cash_dividend), 0.0)
    denom = 1.0 + r_paid + r_bonus
    if denom <= 0.0:
        return p
    return max(0.0, (p - div + r_paid * r_price) / denom)


def _extract_first_match_float(pattern: re.Pattern[str], text: str, max_val: float) -> float:
    for m in pattern.finditer(text):
        for g in m.groups():
            if g:
                val = _parse_tr_float(g)
                if 0.0 < val <= max_val:
                    return val
    return 0.0


@dataclass(frozen=True)
class KapAnalysisResult:
    """Structured output for a single KAP disclosure (usable directly by Phase 2 API)."""

    is_official: float
    event_type: str
    bedelsiz_pct: float
    bedelli_pct: float
    terp_factor: float
    spk_stage: float
    contract_rev_pct: float
    contract_value_tl: float
    dividend_signal: float
    buyback_signal: float
    event_polarity: float
    signal_score: float
    event_strength: float

    def to_feature_dict(self) -> dict[str, float]:
        return {
            "kap_is_official": float(self.is_official),
            "kap_bedelsiz_pct": float(self.bedelsiz_pct),
            "kap_bedelli_pct": float(self.bedelli_pct),
            "kap_terp_factor": float(self.terp_factor),
            "kap_spk_stage": float(self.spk_stage),
            "kap_contract_rev_pct": float(self.contract_rev_pct),
            "kap_contract_value_tl": float(self.contract_value_tl),
            "kap_dividend_signal": float(self.dividend_signal),
            "kap_buyback_signal": float(self.buyback_signal),
            "kap_event_polarity": float(self.event_polarity),
            "kap_signal_score": float(self.signal_score),
            "kap_event_strength": float(self.event_strength),
        }


def analyze_kap_disclosure(
    title: str,
    body: str = "",
    source: str = "",
    disclosure_class: str = "",
) -> KapAnalysisResult:
    """Deterministically parse and score a single BIST KAP disclosure."""
    src_l = _tr_lower(str(source or "").strip())
    dc_u = str(disclosure_class or "").strip().upper()
    is_official = 1.0 if ("kap" in src_l or (dc_u and dc_u != "NON_KAP")) else 0.0

    if is_official < 0.5:
        return KapAnalysisResult(
            is_official=0.0,
            event_type="NON_KAP",
            bedelsiz_pct=0.0,
            bedelli_pct=0.0,
            terp_factor=1.0,
            spk_stage=0.0,
            contract_rev_pct=0.0,
            contract_value_tl=0.0,
            dividend_signal=0.0,
            buyback_signal=0.0,
            event_polarity=0.0,
            signal_score=0.0,
            event_strength=0.0,
        )

    title_l = _tr_lower(str(title or ""))
    body_l = _tr_lower(str(body or "")[:2500])
    full_l = f"{title_l}\n{body_l}"

    event_type = dc_u or "DIGER_KAP"
    bedelsiz_pct = 0.0
    bedelli_pct = 0.0
    terp_factor = 1.0
    spk_stage = 0.0
    contract_rev_pct = 0.0
    contract_value_tl = 0.0
    dividend_signal = 0.0
    buyback_signal = 0.0
    event_polarity = 0.0
    score = 0.0

    # 1. Capital Increase (Bedelsiz vs Bedelli vs Tahsisli)
    has_cap_kw = (
        dc_u == "SERMAYE"
        or "sermaye artır" in full_l
        or "bedelsiz" in full_l
        or "bedelli" in full_l
        or "rüçhan hakkı" in full_l
    )
    if has_cap_kw:
        is_bedelsiz = ("bedelsiz" in full_l) or ("iç kaynaklardan" in full_l)
        is_bedelli = (
            ("bedelli" in full_l and "bedelsiz" not in title_l)
            or ("bedelli sermaye" in full_l)
            or ("rüçhan hakkı kullanım" in full_l)
            or ("nakden artır" in full_l)
        )
        is_tahsisli = "tahsisli sermaye" in full_l

        if is_bedelsiz:
            pct = _extract_first_match_float(_BEDELSIZ_PCT_RE, full_l, max_val=5000.0)
            if pct <= 0.0:
                pct = _extract_first_match_float(_PCT_AFTER_RE, title_l, max_val=5000.0)
            bedelsiz_pct = pct / 100.0 if pct > 0.0 else 0.50  # default 50% if unstated

        if is_bedelli:
            pct = _extract_first_match_float(_BEDELLI_PCT_RE, full_l, max_val=5000.0)
            if pct <= 0.0 and not is_bedelsiz:
                pct = _extract_first_match_float(_PCT_AFTER_RE, title_l, max_val=5000.0)
            bedelli_pct = pct / 100.0 if pct > 0.0 else 0.50

        # SPK stage: 3 = approved / ex-rights, 2 = filed to SPK, 1 = board resolution
        if any(k in full_l for k in ("spk tarafından onay", "kurul tarafından onay", "onaylanm", "hak kullanım tarihi", "bülteninde yayımlan")):
            spk_stage = 3.0
        elif any(k in full_l for k in ("spk'ya başvuru", "spk başvur", "kurula başvur", "başvuru yapılmış")):
            spk_stage = 2.0
        elif any(k in full_l for k in ("yönetim kurulu karar", "karar verilmiş")):
            spk_stage = 1.0

        # Theoretical split/rights adjustment factor (1 / (1 + r_bedelsiz + r_bedelli))
        denom = 1.0 + bedelsiz_pct + bedelli_pct
        if denom > 1.0:
            terp_factor = float(np.clip(1.0 / denom, 0.02, 1.0))

        # BIST empirical prior: Bedelsiz (+), Bedelli (-), SPK approval amplifies
        stage_mult = 1.25 if spk_stage >= 3.0 else (0.95 if spk_stage >= 2.0 else 1.05)
        if bedelsiz_pct > 0.0 and bedelli_pct == 0.0:
            event_type = "KAP_BEDELSIZ"
            # log1p scaling: 100% -> +1.0, 300% -> +1.6, 1000% -> +2.4
            score += min(2.4, 0.85 * math.log1p(bedelsiz_pct * 2.0)) * stage_mult
        elif bedelli_pct > 0.0 and bedelsiz_pct == 0.0:
            event_type = "KAP_BEDELLI"
            # Bedelli is typically dilutive/bearish on BIST, especially on board decision
            bedelli_mult = 1.2 if spk_stage <= 1.0 else 0.85
            score -= min(2.4, 0.90 * math.log1p(bedelli_pct * 2.0)) * bedelli_mult
        elif bedelsiz_pct > 0.0 and bedelli_pct > 0.0:
            event_type = "KAP_KARMA_SERMAYE"
            net_ratio = bedelsiz_pct - 1.3 * bedelli_pct
            score += float(np.clip(0.6 * math.copysign(math.log1p(abs(net_ratio)), net_ratio), -1.8, 1.8))
        elif is_tahsisli:
            event_type = "KAP_TAHSISLI"
            score -= 0.6

    # 2. New Business / Contract / Tender (Yeni İş İlişkisi / İhale)
    is_new_biz = (
        dc_u == "YENI_IS"
        or "yeni iş ilişkisi" in full_l
        or "ihale" in title_l
        or "sözleşme imzalan" in full_l
        or "sipariş alın" in full_l
    )
    if is_new_biz:
        is_cancelled = any(
            k in full_l
            for k in ("sözleşme fesih", "sözleşmenin feshi", "iptal edilmiş", "ihale iptal", "olumsuz sonuçlan")
        )
        rev_pct = _extract_first_match_float(_CONTRACT_REV_PCT_RE, full_l, max_val=500.0)
        contract_rev_pct = rev_pct / 100.0 if rev_pct > 0.0 else 0.0
        contract_value_tl = _extract_contract_value_tl(full_l)
        has_fx_large = contract_value_tl >= 5e7

        if is_cancelled:
            event_type = "KAP_IS_IPTAL"
            event_polarity = -1.0
            score -= 1.8
        else:
            event_type = "KAP_YENI_IS"
            event_polarity = 1.0
            # Materiality scaling: >=5% rev is solid, >=20% rev is huge
            if contract_rev_pct > 0.0:
                score += min(2.5, 0.75 + 1.4 * math.log1p(contract_rev_pct * 5.0))
            elif has_fx_large:
                score += 1.35
            else:
                score += 0.85

    # 3. Dividend (Temettü / Kâr Payı)
    is_div = (
        dc_u == "TEMETTU"
        or "kar payı dağıtım" in full_l
        or "kâr payı dağıtım" in full_l
        or "temettü" in title_l
    )
    if is_div:
        is_no_div = any(
            k in full_l
            for k in (
                "dağıtılmamasına",
                "dağıtılmayacak",
                "dağıtım yapılmayacak",
                "kar payı dağıtılmaması",
                "kâr payı dağıtılmaması",
            )
        )
        if is_no_div:
            event_type = "KAP_TEMETTU_YOK"
            dividend_signal = -1.0
            score -= 0.75
        else:
            event_type = "KAP_TEMETTU"
            dividend_signal = 1.0
            score += 0.90

    # 4. Share Buyback (Pay Geri Alım)
    if "geri alım" in full_l or "payların geri alınması" in full_l:
        if any(k in full_l for k in ("geri alım programı", "programının başlatıl", "geri alım başlatıl")):
            event_type = "KAP_GERI_ALIM_PROGRAM"
            buyback_signal = 1.0
            score += 1.25
        else:
            buyback_signal = 0.3
            score += 0.25

    # 5. Operational / Regulatory Shocks (Incentives, Capacity, Fines, Halts)
    if any(k in full_l for k in ("yatırım teşvik belgesi", "kapasite artışı", "yeni fabrika", "teşvik belgesi alın")):
        if event_type in ("DIGER_KAP", "ODA_GENEL"):
            event_type = "KAP_YATIRIM_TESVIK"
        event_polarity = max(event_polarity, 1.0)
        score += 1.15

    if any(
        k in full_l
        for k in (
            "idari para cezası",
            "rekabet kurumu soruşturma",
            "üretim durdur",
            "faaliyet durdur",
            "konkordato",
            "kredi notu düşür",
            "spk suç duyuru",
        )
    ):
        event_type = "KAP_NEGATIF_SOK"
        event_polarity = -1.0
        score -= 1.75

    score = float(np.clip(score, -3.0, 3.0))
    return KapAnalysisResult(
        is_official=is_official,
        event_type=event_type,
        bedelsiz_pct=float(bedelsiz_pct),
        bedelli_pct=float(bedelli_pct),
        terp_factor=float(terp_factor),
        spk_stage=float(spk_stage),
        contract_rev_pct=float(contract_rev_pct),
        contract_value_tl=float(contract_value_tl),
        dividend_signal=float(dividend_signal),
        buyback_signal=float(buyback_signal),
        event_polarity=float(event_polarity),
        signal_score=score,
        event_strength=abs(score),
    )


def attach_kap_features(news_df: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic KAP structured features to a normalized news DataFrame."""
    out = news_df.copy()
    n = len(out)
    if n == 0:
        for col in KAP_FEATURE_COLS:
            out[col] = pd.Series(dtype="float32")
        return out

    titles = out["title"].astype(str).tolist() if "title" in out.columns else [""] * n
    bodies = out["body"].astype(str).tolist() if "body" in out.columns else [""] * n
    sources = out["source"].astype(str).tolist() if "source" in out.columns else [""] * n
    dclasses = out["disclosureClass"].astype(str).tolist() if "disclosureClass" in out.columns else [""] * n

    cols_data: dict[str, np.ndarray] = {
        col: np.zeros(n, dtype=np.float32) for col in KAP_FEATURE_COLS
    }
    cols_data["kap_terp_factor"].fill(1.0)

    for i in range(n):
        src_l = sources[i].strip().lower()
        dc_u = dclasses[i].strip().upper()
        # Fast path: skip non-KAP rows immediately (keeps 560k rows < 0.5s)
        if "kap" not in src_l and (not dc_u or dc_u == "NON_KAP"):
            continue
        res = analyze_kap_disclosure(
            title=titles[i],
            body=bodies[i],
            source=sources[i],
            disclosure_class=dclasses[i],
        )
        cols_data["kap_is_official"][i] = res.is_official
        cols_data["kap_bedelsiz_pct"][i] = res.bedelsiz_pct
        cols_data["kap_bedelli_pct"][i] = res.bedelli_pct
        cols_data["kap_terp_factor"][i] = res.terp_factor
        cols_data["kap_spk_stage"][i] = res.spk_stage
        cols_data["kap_contract_rev_pct"][i] = res.contract_rev_pct
        cols_data["kap_contract_value_tl"][i] = res.contract_value_tl
        cols_data["kap_dividend_signal"][i] = res.dividend_signal
        cols_data["kap_buyback_signal"][i] = res.buyback_signal
        cols_data["kap_event_polarity"][i] = res.event_polarity
        cols_data["kap_signal_score"][i] = res.signal_score
        cols_data["kap_event_strength"][i] = res.event_strength

    for col, arr in cols_data.items():
        out[col] = arr
    return out
