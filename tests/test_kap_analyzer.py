"""Unit tests for standalone KAP structured disclosure analyzer."""

from __future__ import annotations

import pandas as pd

from pipeline.kap_analyzer import (
    KAP_FEATURE_COLS,
    analyze_kap_disclosure,
    attach_kap_features,
    compute_terp,
)


def test_compute_terp_bedelsiz_and_bedelli() -> None:
    # 100% bedelsiz at 40 TL -> 20 TL
    assert abs(compute_terp(40.0, bedelsiz_ratio=1.0) - 20.0) < 1e-6
    # 100% bedelli at 10 TL with 1 TL rights price -> (10 + 1) / 2 = 5.5 TL
    assert abs(compute_terp(10.0, bedelli_ratio=1.0, rights_price=1.0) - 5.5) < 1e-6
    # 2 TL gross cash dividend at 50 TL -> 48 TL
    assert abs(compute_terp(50.0, cash_dividend=2.0) - 48.0) < 1e-6


def test_bedelsiz_spk_approval_is_strongly_bullish() -> None:
    res = analyze_kap_disclosure(
        title="Sermaye Artırımına İlişkin SPK Onayı",
        body="Şirketimizin iç kaynaklardan %400 oranında bedelsiz sermaye artırımı SPK tarafından onaylanmıştır.",
        source="KAP",
        disclosure_class="SERMAYE",
    )
    assert res.is_official == 1.0
    assert res.event_type == "KAP_BEDELSIZ"
    assert abs(res.bedelsiz_pct - 4.0) < 1e-6
    assert res.bedelli_pct == 0.0
    assert abs(res.terp_factor - 0.2) < 1e-6
    assert res.spk_stage == 3.0
    assert res.signal_score > 1.5


def test_bedelli_board_decision_is_bearish() -> None:
    res = analyze_kap_disclosure(
        title="Bedelli Sermaye Artırımı Yönetim Kurulu Kararı",
        body="Yönetim Kurulu kararı ile sermayemizin nakden %200 oranında bedelli artırılmasına karar verilmiştir.",
        source="KAP",
        disclosure_class="SERMAYE",
    )
    assert res.is_official == 1.0
    assert res.event_type == "KAP_BEDELLI"
    assert abs(res.bedelli_pct - 2.0) < 1e-6
    assert res.bedelsiz_pct == 0.0
    assert res.spk_stage == 1.0
    assert res.signal_score < -1.0


def test_yeni_is_revenue_ratio_and_cancellation() -> None:
    bull = analyze_kap_disclosure(
        title="Yeni İş İlişkisi",
        body="İmzalanan sözleşme tutarının son yıllık hasılata oranı %18,5 olarak hesaplanmıştır.",
        source="KAP",
        disclosure_class="YENI_IS",
    )
    assert bull.event_type == "KAP_YENI_IS"
    assert abs(bull.contract_rev_pct - 0.185) < 1e-6
    assert bull.signal_score > 1.5

    bear = analyze_kap_disclosure(
        title="Yeni İş İlişkisi Sözleşme Feshi",
        body="Daha önce duyurulan ihale iptal edilmiş olup sözleşmenin feshi gerçekleşmiştir.",
        source="KAP",
        disclosure_class="YENI_IS",
    )
    assert bear.event_type == "KAP_IS_IPTAL"
    assert bear.signal_score < -1.0


def test_dividend_and_no_dividend() -> None:
    pay = analyze_kap_disclosure(
        title="Kar Payı Dağıtım İşlemlerine İlişkin Bildirim",
        body="Hisse başına net 3,50 TL nakit kâr payı dağıtılmasına karar verilmiştir.",
        source="KAP",
        disclosure_class="TEMETTU",
    )
    assert pay.dividend_signal == 1.0
    assert pay.signal_score > 0.5

    cut = analyze_kap_disclosure(
        title="Kar Payı Dağıtım İşlemlerine İlişkin Bildirim",
        body="2025 yılı karından kar payı dağıtılmamasına karar verilmiştir.",
        source="KAP",
        disclosure_class="TEMETTU",
    )
    assert cut.dividend_signal == -1.0
    assert cut.signal_score < -0.5


def test_buyback_and_non_kap_fast_path() -> None:
    bb = analyze_kap_disclosure(
        title="Pay Geri Alım Programı",
        body="Yönetim kurulumuz pay geri alım programının başlatılmasına karar vermiştir.",
        source="KAP",
        disclosure_class="ODA_GENEL",
    )
    assert bb.buyback_signal == 1.0
    assert bb.signal_score > 1.0

    media = analyze_kap_disclosure(
        title="Bedelsiz beklentisi olan hisseler",
        body="Piyasada %300 bedelsiz beklentisi konuşuluyor.",
        source="BloombergHT",
        disclosure_class="NON_KAP",
    )
    assert media.is_official == 0.0
    assert media.signal_score == 0.0
    assert media.terp_factor == 1.0


def test_attach_kap_features_batch() -> None:
    df = pd.DataFrame(
        [
            {
                "source": "KAP",
                "disclosureClass": "SERMAYE",
                "title": "Bedelsiz Sermaye Artırımı",
                "body": "İç kaynaklardan %300 bedelsiz sermaye artırımı SPK tarafından onaylanmıştır.",
            },
            {
                "source": "Foreks",
                "disclosureClass": "NON_KAP",
                "title": "BIST100 açılış yorumu",
                "body": "Endeks güne yatay başladı.",
            },
        ]
    )
    out = attach_kap_features(df)
    for col in KAP_FEATURE_COLS:
        assert col in out.columns
    assert out["kap_is_official"].tolist() == [1.0, 0.0]
    assert out["kap_signal_score"].iloc[0] > 1.5
    assert out["kap_signal_score"].iloc[1] == 0.0
