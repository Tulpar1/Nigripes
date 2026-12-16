"""Offline A100-40GB structured financial news scorer using Qwen2.5-14B-Instruct-AWQ (with BF16/HF fallback)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LLM_SCORE_COLUMNS = (
    "llm_direction",
    "llm_surprise",
    "llm_materiality",
    "llm_is_catalyst",
    "llm_priced_in",
    "llm_confidence",
    "llm_impact_signed",
)

_SYSTEM_PROMPT = (
    "Sen Borsa İstanbul (BIST) kıdemli kurumsal hisse analistisin. "
    "Verilen hisse haberini veya KAP bildirimini kısa/orta vadeli fiyat etkisi, beklenti sürprizi ve fiyatlanmışlık açısından değerlendir. "
    "SADECE tek satırlık geçerli JSON döndür, başka hiçbir açıklama yazma:\n"
    '{"dir": <-2..2>, "surp": <0..3>, "mat": <0..3>, "cat": <0|1>, "priced": <0..2>, "conf": <0..3>}\n'
    "Kurallar (tam sayı):\n"
    "- dir: -2=çok olumsuz (zarar, ceza, iptal, borç krizi, bedelli baskısı), -1=olumsuz, 0=nötr/rutin, +1=olumlu, +2=çok olumlu (güçlü kâr, büyük ihale/yeni iş, yüksek temettü/bedelsiz, stratejik yatırım).\n"
    "- surp: 0=rutin/beklenen, 1=hafif sürpriz, 2=önemli sürpriz, 3=büyük beklenmedik şok.\n"
    "- mat: 0=önemsiz prosedür (genel kurul, adres, imza sirküleri, rutin pay bildirimi), 1=küçük etki, 2=orta etki, 3=hisseyi sert hareket ettirecek büyüklük.\n"
    "- cat: 1=gerçek fiyat katalizörü (yeni iş/ihale, bilanço/finansal rapor, temettü, sermaye artırımı, satın alma, yatırım, teşvik, kredi notu, soruşturma), 0=rutin prosedür.\n"
    "- priced: 0=tamamen yeni/fiyatlanmamış bilgi, 1=kısmen bilinen/devam haberi, 2=eski/tekrar/zaten fiyatlanmış özet.\n"
    "- conf: 0=belirsiz, 1=düşük güven, 2=orta güven, 3=yüksek kesinlik."
)

_JSON_RE = re.compile(r"\{[^{}]*\}")


def _parse_llm_json(text: str) -> tuple[float, float, float, float, float, float]:
    """Parse 6-field LLM JSON safely with numeric clamping."""
    if not text:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    m = _JSON_RE.search(text)
    if not m:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    try:
        obj = json.loads(m.group(0))
        d = float(np.clip(float(obj.get("dir", 0)), -2.0, 2.0))
        s = float(np.clip(float(obj.get("surp", 0)), 0.0, 3.0))
        mat = float(np.clip(float(obj.get("mat", 0)), 0.0, 3.0))
        cat = 1.0 if float(obj.get("cat", 0)) >= 0.5 else 0.0
        priced = float(np.clip(float(obj.get("priced", 0)), 0.0, 2.0))
        conf = float(np.clip(float(obj.get("conf", 1)), 0.0, 3.0))
        return d, s, mat, cat, priced, conf
    except Exception:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0


def _build_user_prompt(row: Any, max_body_chars: int = 900) -> str:
    source = str(getattr(row, "source", "") or "")
    disc = str(getattr(row, "disclosureClass", "") or "")
    title = str(getattr(row, "title", "") or "").strip()
    body = str(getattr(row, "body", "") or "").strip()[:max_body_chars]
    return f"Kaynak: {source} | Sınıf: {disc}\nBaşlık: {title}\nİçerik: {body}"


def _format_chat_prompts(tokenizer: Any, user_prompts: list[str]) -> list[str]:
    formatted: list[str] = []
    for up in user_prompts:
        msgs = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": up},
        ]
        formatted.append(
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        )
    return formatted


def _init_vllm_engine(model_name: str, gpu_memory_utilization: float) -> tuple[Any, Any, Any]:
    """Initialize vLLM on A100-40GB safely (AWQ 4-bit preferred, BF16 fallback)."""
    from vllm import LLM, SamplingParams

    is_awq = "awq" in model_name.lower()
    kwargs: dict[str, Any] = {
        "model": model_name,
        "dtype": "half" if is_awq else "bfloat16",
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "max_model_len": 1536,
        "max_num_seqs": 192 if is_awq else 96,
        "enforce_eager": False,
    }
    if is_awq:
        kwargs["quantization"] = "awq"

    try:
        logger.info("Loading %s with vLLM (awq=%s)...", model_name, is_awq)
        llm = LLM(**kwargs)
    except Exception as exc:
        if is_awq:
            fallback_model = model_name.replace("-AWQ", "").replace("-awq", "")
            logger.warning("AWQ load failed (%s); falling back to BF16 %s...", exc, fallback_model)
            llm = LLM(
                model=fallback_model,
                dtype="bfloat16",
                gpu_memory_utilization=float(gpu_memory_utilization),
                max_model_len=1536,
                max_num_seqs=96,
                enforce_eager=False,
            )
        else:
            raise

    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
        stop=["\n", "}"],
        include_stop_str_in_output=True,
    )
    return llm, tokenizer, sampling_params


def score_news_with_llm(
    news_df: pd.DataFrame,
    output_dir: Path,
    model_name: str = "Qwen/Qwen2.5-14B-Instruct-AWQ",
    chunk_size: int = 5000,
    max_body_chars: int = 900,
    scope_filter: str = "TICKER",
    gpu_memory_utilization: float = 0.88,
) -> Path:
    """Score ticker news offline on A100-40GB using vLLM (or HF fallback) with Drive chunk checkpointing."""
    out_dir = Path(output_dir)
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "llm_scores.parquet"

    work = news_df.copy()
    if scope_filter and "scope" in work.columns:
        work = work.loc[work["scope"].astype(str).str.upper() == scope_filter.upper()].copy()
    work = work.drop_duplicates(subset=["news_id"], keep="first").reset_index(drop=True)

    n_total = len(work)
    if n_total == 0:
        empty = pd.DataFrame(columns=["news_id", *LLM_SCORE_COLUMNS])
        empty.to_parquet(final_path, index=False)
        return final_path

    # Check if final_path already covers all news_ids with the full schema
    if final_path.exists():
        existing = pd.read_parquet(final_path)
        has_all_cols = all(c in existing.columns for c in LLM_SCORE_COLUMNS)
        existing_ids = set(existing["news_id"].astype(str).tolist())
        needed_ids = set(work["news_id"].astype(str).tolist())
        if has_all_cols and needed_ids.issubset(existing_ids):
            logger.info("LLM scores cache already complete (%d rows): %s", len(existing), final_path)
            return final_path

    n_chunks = (n_total + chunk_size - 1) // chunk_size
    pending_chunks: list[int] = []
    for c_idx in range(n_chunks):
        c_path = chunks_dir / f"chunk_{c_idx:04d}.parquet"
        if not c_path.exists():
            pending_chunks.append(c_idx)

    if pending_chunks:
        llm = None
        sampling_params = None
        tokenizer = None
        use_vllm = False

        try:
            llm, tokenizer, sampling_params = _init_vllm_engine(
                model_name=model_name,
                gpu_memory_utilization=gpu_memory_utilization,
            )
            use_vllm = True
        except Exception as exc:
            logger.warning("vLLM unavailable (%s); falling back to transformers BF16.", exc)
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            hf_name = model_name.replace("-AWQ", "").replace("-awq", "")
            tokenizer = AutoTokenizer.from_pretrained(hf_name, padding_side="left")
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            hf_model = AutoModelForCausalLM.from_pretrained(
                hf_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            hf_model.eval()
            llm = hf_model

        for c_idx in pending_chunks:
            start = c_idx * chunk_size
            end = min(n_total, start + chunk_size)
            sub = work.iloc[start:end]
            user_prompts = [
                _build_user_prompt(row, max_body_chars=max_body_chars)
                for row in sub.itertuples(index=False)
            ]
            chat_prompts = _format_chat_prompts(tokenizer, user_prompts)

            raw_texts: list[str] = []
            if use_vllm:
                outputs = llm.generate(chat_prompts, sampling_params, use_tqdm=True)
                raw_texts = [out.outputs[0].text if out.outputs else "" for out in outputs]
            else:
                import torch

                bs = 32
                for b_start in range(0, len(chat_prompts), bs):
                    batch_p = chat_prompts[b_start : b_start + bs]
                    enc = tokenizer(
                        batch_p,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1280,
                    ).to(llm.device)
                    with torch.no_grad():
                        gen = llm.generate(
                            **enc,
                            max_new_tokens=64,
                            do_sample=False,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    in_len = enc["input_ids"].shape[1]
                    decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
                    raw_texts.extend(decoded)

            dirs = np.zeros(len(sub), dtype=np.float32)
            surps = np.zeros(len(sub), dtype=np.float32)
            mats = np.zeros(len(sub), dtype=np.float32)
            cats = np.zeros(len(sub), dtype=np.float32)
            priceds = np.zeros(len(sub), dtype=np.float32)
            confs = np.zeros(len(sub), dtype=np.float32)
            for i, txt in enumerate(raw_texts):
                d, s, m, c, pr, cf = _parse_llm_json(txt)
                dirs[i], surps[i], mats[i], cats[i], priceds[i], confs[i] = d, s, m, c, pr, cf

            impact_signed = (
                dirs
                * mats
                * (1.0 + 0.5 * surps)
                * (1.0 - 0.35 * priceds)
                * (0.5 + 0.25 * confs)
            ).astype(np.float32)

            chunk_df = pd.DataFrame(
                {
                    "news_id": sub["news_id"].to_numpy(),
                    "llm_direction": dirs,
                    "llm_surprise": surps,
                    "llm_materiality": mats,
                    "llm_is_catalyst": cats,
                    "llm_priced_in": priceds,
                    "llm_confidence": confs,
                    "llm_impact_signed": impact_signed,
                }
            )
            c_path = chunks_dir / f"chunk_{c_idx:04d}.parquet"
            tmp_path = c_path.with_suffix(".parquet.tmp")
            chunk_df.to_parquet(tmp_path, index=False)
            tmp_path.replace(c_path)
            print(
                f"[LLM-14B] Chunk {c_idx + 1}/{n_chunks} saved ({end:,}/{n_total:,} rows) | "
                f"catalysts={(cats > 0.5).mean():.1%}, fresh={(priceds == 0).mean():.1%}, high_conf={(confs >= 2).mean():.1%}"
            )

        # Free GPU VRAM cleanly before downstream stages
        del llm
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # Merge all chunks atomically into final_path
    chunk_files = sorted(chunks_dir.glob("chunk_*.parquet"))
    merged = pd.concat([pd.read_parquet(p) for p in chunk_files], ignore_index=True)
    merged = merged.drop_duplicates(subset=["news_id"], keep="last").reset_index(drop=True)
    tmp_final = final_path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp_final, index=False)
    tmp_final.replace(final_path)
    return final_path


def merge_llm_scores(news_df: pd.DataFrame, llm_scores_df: pd.DataFrame) -> pd.DataFrame:
    """Left-join offline LLM scores onto normalized news DataFrame with zero-fill for non-ticker rows."""
    if len(llm_scores_df) == 0:
        return news_df
    keep_cols = ["news_id"] + [c for c in LLM_SCORE_COLUMNS if c in llm_scores_df.columns]
    right = llm_scores_df[keep_cols].drop_duplicates(subset=["news_id"], keep="last")
    drop_existing = [c for c in LLM_SCORE_COLUMNS if c in news_df.columns]
    left = news_df.drop(columns=drop_existing) if drop_existing else news_df
    out = left.merge(right, on="news_id", how="left")
    for col in LLM_SCORE_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0).astype(np.float32)
    return out
