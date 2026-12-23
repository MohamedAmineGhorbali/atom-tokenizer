"""Reproducible comparison of ATOM vs HF BPE, SP BPE, and SP Unigram."""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

from atom_tokenizer import SegmentationConfig, TrainerConfig
from atom_tokenizer.data import split_corpus
from atom_tokenizer.evaluation import (
    AtomTokenizerAdapter,
    HuggingFaceBPEAdapter,
    SentencePieceBPEAdapter,
    SentencePieceUnigramAdapter,
    evaluate_tokenizer,
)
from atom_tokenizer.evaluation.lm_eval import LMConfig, run_lm_benchmark


def build_synthetic_multidomain_corpus(seed: int = 42, num_docs: int = 1200) -> list[str]:
    """Generate a deterministic, multi-domain corpus (prose, code, math, multilingual)."""
    rng = random.Random(seed)
    nouns = ["model", "tokenizer", "sequence", "algorithm", "gradient", "matrix", "vocabulary", "corpus", "entropy", "prefix"]
    verbs = ["optimizes", "segments", "compresses", "evaluates", "learns", "transforms", "predicts", "reconstructs"]
    adjs = ["efficient", "deterministic", "probabilistic", "adaptive", "multilingual", "compact", "neural", "minimum"]
    langs = [
        "Les modèles de langage modernes nécessitent une tokenisation efficace.",
        "تتطلب النماذج اللغوية الحديثة تقسيما دقيقا للنصوص.",
        "現代の言語モデルは効率的なトークン化を必要としています。",
        "Современные языковые модели требуют эффективной токенизации.",
    ]

    docs: list[str] = []
    for i in range(num_docs):
        kind = i % 4
        if kind == 0:
            s1 = f"The {rng.choice(adjs)} {rng.choice(nouns)} {rng.choice(verbs)} the {rng.choice(adjs)} {rng.choice(nouns)}."
            s2 = f"In practice, {rng.choice(nouns)} quality affects {rng.choice(nouns)} convergence and {rng.choice(nouns)} throughput."
            docs.append(f"{s1} {s2}")
        elif kind == 1:
            fn = rng.choice(["compute_loss", "encode_batch", "segment_trie", "update_weights", "eval_perplexity"])
            var = rng.choice(["tokens", "scores", "indices", "weights", "logits"])
            val = rng.randint(1, 512)
            docs.append(
                f"def {fn}({var}: list[int], scale: float = {val / 10:.1f}) -> float:\n"
                f"    total = sum(x * scale for x in {var})\n"
                f"    return total / max(len({var}), 1)"
            )
        elif kind == 2:
            a = rng.randint(10, 9999)
            b = rng.randint(10, 9999)
            docs.append(f"Arithmetic check #{i}: {a} + {b} = {a + b}; {a} * {b} = {a * b}; ratio = {a / b:.4f}.")
        else:
            docs.append(f"{rng.choice(langs)} Reference ID {i}: {rng.choice(adjs)} {rng.choice(nouns)}.")
    return docs


def main() -> None:
    vocab_size = 1200
    docs = build_synthetic_multidomain_corpus(seed=42, num_docs=1200)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_path = tmp_dir / "full_corpus.txt"
        raw_path.write_text("\n".join(docs), encoding="utf-8")

        train_docs, eval_docs, stats = split_corpus([raw_path], eval_ratio=0.15, seed=42, deduplicate=True)
        train_path = tmp_dir / "train.txt"
        train_path.write_text("\n".join(train_docs), encoding="utf-8")

        print(
            f"Corpus stats: total={stats.num_documents}, unique={stats.num_nonempty_documents}, "
            f"train={len(train_docs)}, eval={len(eval_docs)}, bytes={stats.total_bytes}"
        )

        # Train all tokenizers on the exact same train_path & vocab_size
        models: list[tuple[object, float]] = []
        models.append(
            AtomTokenizerAdapter.train(
                "ATOM-UnigramMDL",
                train_path,
                TrainerConfig(
                    vocab_size=vocab_size,
                    algorithm="unigram_mdl",
                    segmentation=SegmentationConfig(objective="probabilistic"),
                ),
            )
        )
        models.append(
            AtomTokenizerAdapter.train(
                "ATOM-PMIMinPiece",
                train_path,
                TrainerConfig(
                    vocab_size=vocab_size,
                    algorithm="pmi_minpiece",
                    segmentation=SegmentationConfig(objective="min_piece"),
                ),
            )
        )
        models.append(HuggingFaceBPEAdapter.train("HF-ByteLevelBPE", train_path, vocab_size))
        models.append(SentencePieceBPEAdapter.train("SP-BPE", train_path, tmp_dir / "sp_bpe", vocab_size))
        models.append(SentencePieceUnigramAdapter.train("SP-Unigram", train_path, tmp_dir / "sp_uni", vocab_size))

        eval_reports = []
        lm_results = []
        lm_cfg = LMConfig(d_model=128, n_heads=4, n_layers=3, block_size=96, batch_size=16, steps=80, seed=42)

        print("\n=== Tokenizer Evaluation (Compression, Coverage, Performance) ===")
        header = (
            f"{'Tokenizer':<20} | {'Vocab':>5} | {'Tok/Byte':>8} | {'B/Tok':>6} | "
            f"{'ExactRT':>7} | {'Train(s)':>8} | {'Enc(KB/s)':>9} | {'Mem(MB)':>7}"
        )
        print(header)
        print("-" * len(header))

        for adapter, train_sec in models:
            rep = evaluate_tokenizer(adapter, eval_docs, train_time_sec=train_sec)  # type: ignore[arg-type]
            eval_reports.append(rep.to_dict())
            c = rep.compression
            cov = rep.coverage
            p = rep.performance
            print(
                f"{rep.name:<20} | {rep.vocab_size:>5} | {c.tokens_per_byte:>8.4f} | "
                f"{c.compression_ratio_bytes_per_token:>6.2f} | {cov.roundtrip_exact_rate:>7.3f} | "
                f"{p.train_time_sec:>8.2f} | {p.encode_bytes_per_sec/1024:>9.1f} | {p.peak_encode_memory_mb:>7.2f}"
            )

            lm_res = run_lm_benchmark(adapter, train_docs, eval_docs, lm_cfg)  # type: ignore[arg-type]
            lm_results.append(lm_res.to_dict())

        print("\n=== Downstream Small Transformer LM Evaluation ===")
        lm_header = (
            f"{'Tokenizer':<20} | {'ValLoss':>7} | {'BPB':>6} | {'BytePPL':>8} | "
            f"{'Ctx(B/win)':>10} | {'Inf(KB/s)':>9} | {'GFLOPs':>8}"
        )
        print(lm_header)
        print("-" * len(lm_header))
        for r in lm_results:
            print(
                f"{r['tokenizer_name']:<20} | {r['val_token_loss']:>7.3f} | {r['val_bits_per_byte']:>6.3f} | "
                f"{r['val_byte_perplexity']:>8.3f} | {r['context_bytes_per_window']:>10.1f} | "
                f"{r['inference_bytes_per_sec']/1024:>9.1f} | {r['approx_train_flops']/1e9:>8.2f}"
            )

        out_path = Path("experiments/results.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"evaluation": eval_reports, "lm_benchmark": lm_results}, indent=2),
            encoding="utf-8",
        )
        print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
