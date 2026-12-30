"""Reproducible comparison on a real public corpus (roneneldan/TinyStories).

Includes:
  1. ATOM 2x2 algorithm x objective ablation (unigram_mdl / pmi_minpiece x probabilistic / min_piece)
  2. Same-vocabulary Greedy Longest-Match vs. Exact DP ablation
  3. Pre-tokenizer ablation (mode="atom" vs mode="whitespace")
  4. Baselines: HF Byte-Level BPE, SentencePiece BPE, SentencePiece Unigram
  5. Downstream Transformer LM evaluation on CUDA/CPU reporting BPB, BytePPL, and bytes seen
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from atom_tokenizer import PreTokenizationConfig, SegmentationConfig, Tokenizer, TrainerConfig
from atom_tokenizer.data import split_corpus
from atom_tokenizer.evaluation import (
    AtomTokenizerAdapter,
    HuggingFaceBPEAdapter,
    SentencePieceBPEAdapter,
    SentencePieceUnigramAdapter,
    evaluate_tokenizer,
)
from atom_tokenizer.evaluation.lm_eval import LMConfig, run_lm_benchmark
from atom_tokenizer.segmentation.native import is_native_available


EXP_DIR = Path(__file__).resolve().parent
CACHE_DIR = EXP_DIR / ".cache"


class GreedySameVocabAdapter:
    """Greedy longest-match encoder over a trained ATOM vocabulary (ablation baseline)."""

    def __init__(self, name: str, tokenizer: Tokenizer) -> None:
        self.name = name
        self.tokenizer = tokenizer
        self._trie = tokenizer.engine.trie

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    @property
    def unk_token_id(self) -> int | None:
        return self.tokenizer.unk_token_id

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        norm = self.tokenizer.normalizer.normalize(text)
        ids: list[int] = []
        for chunk in self.tokenizer.pre_tokenizer.iter_split(norm):
            data = chunk.encode("utf-8")
            i = 0
            n = len(data)
            while i < n:
                best_end = i + 1
                best_tid = -1
                for end_idx, tid, _ in self._trie.iter_prefixes(data, i):
                    if end_idx > best_end or best_tid == -1:
                        best_end = end_idx
                        best_tid = tid
                ids.append(best_tid)
                i = best_end
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)


def prepare_real_corpus(max_stories: int = 5000) -> Path:
    """Download roneneldan/TinyStories validation split and cache as JSONL."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = CACHE_DIR / f"tinystories_{max_stories}.jsonl"
    if jsonl_path.exists():
        return jsonl_path

    raw_path = Path(
        hf_hub_download(
            repo_id="roneneldan/TinyStories",
            filename="TinyStoriesV2-GPT4-valid.txt",
            repo_type="dataset",
            local_dir=str(CACHE_DIR),
        )
    )
    raw_text = raw_path.read_text(encoding="utf-8", errors="replace")
    stories = [s.strip() for s in raw_text.split("<|endoftext|>") if s.strip()][:max_stories]
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as f:
        for s in stories:
            f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
    return jsonl_path


def main() -> None:
    vocab_size = 4096
    jsonl_path = prepare_real_corpus(max_stories=5000)
    backend = "C11 native" if is_native_available() else "pure Python"

    train_docs, eval_docs, stats = split_corpus(
        [jsonl_path], eval_ratio=0.15, seed=42, deduplicate=True, text_field="text"
    )
    print(
        f"Real Corpus (roneneldan/TinyStories, backend={backend}): "
        f"unique={stats.num_nonempty_documents}, train={len(train_docs)}, "
        f"eval={len(eval_docs)}, bytes={stats.total_bytes:,}"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        train_path = tmp_dir / "train.txt"
        train_path.write_text("\n".join(train_docs), encoding="utf-8")

        # 2x2 ATOM ablation + pre-tokenizer ablation + baselines
        atom_uni_prob, t_u_p = AtomTokenizerAdapter.train(
            "ATOM-UniMDL-Prob",
            train_path,
            TrainerConfig(
                vocab_size=vocab_size,
                algorithm="unigram_mdl",
                segmentation=SegmentationConfig(objective="probabilistic"),
            ),
        )
        atom_uni_min, t_u_m = AtomTokenizerAdapter.train(
            "ATOM-UniMDL-MinP",
            train_path,
            TrainerConfig(
                vocab_size=vocab_size,
                algorithm="unigram_mdl",
                segmentation=SegmentationConfig(objective="min_piece"),
            ),
        )
        atom_pmi_prob, t_p_p = AtomTokenizerAdapter.train(
            "ATOM-PMI-Prob",
            train_path,
            TrainerConfig(
                vocab_size=vocab_size,
                algorithm="pmi_minpiece",
                segmentation=SegmentationConfig(objective="probabilistic"),
            ),
        )
        atom_pmi_min, t_p_m = AtomTokenizerAdapter.train(
            "ATOM-PMI-MinP",
            train_path,
            TrainerConfig(
                vocab_size=vocab_size,
                algorithm="pmi_minpiece",
                segmentation=SegmentationConfig(objective="min_piece"),
            ),
        )
        atom_ws, t_ws = AtomTokenizerAdapter.train(
            "ATOM-UniMDL-WS",
            train_path,
            TrainerConfig(
                vocab_size=vocab_size,
                algorithm="unigram_mdl",
                pre_tokenization=PreTokenizationConfig(mode="whitespace"),
                segmentation=SegmentationConfig(objective="probabilistic"),
            ),
        )
        greedy_same_vocab = GreedySameVocabAdapter("ATOM-UniMDL-Greedy", atom_uni_prob.tokenizer)

        hf_bpe, t_hf = HuggingFaceBPEAdapter.train("HF-ByteLevelBPE", train_path, vocab_size)
        sp_bpe, t_sp_b = SentencePieceBPEAdapter.train("SP-BPE", train_path, tmp_dir / "sp_bpe", vocab_size)
        sp_uni, t_sp_u = SentencePieceUnigramAdapter.train("SP-Unigram", train_path, tmp_dir / "sp_uni", vocab_size)

        models: list[tuple[object, float]] = [
            (atom_uni_prob, t_u_p),
            (atom_uni_min, t_u_m),
            (atom_pmi_prob, t_p_p),
            (atom_pmi_min, t_p_m),
            (atom_ws, t_ws),
            (greedy_same_vocab, t_u_p),
            (hf_bpe, t_hf),
            (sp_bpe, t_sp_b),
            (sp_uni, t_sp_u),
        ]

        eval_reports = []
        lm_results = []
        lm_cfg = LMConfig(d_model=128, n_heads=4, n_layers=3, block_size=128, batch_size=16, steps=120, seed=42)

        print("\n=== Intrinsic Evaluation (Eval Split: 719 stories) ===")
        header = (
            f"{'Tokenizer':<20} | {'Vocab':>5} | {'Tok/Byte':>8} | {'EvalB/Tok':>9} | "
            f"{'ExactRT':>7} | {'Train(s)':>8} | {'Enc(KB/s)':>9} | {'Dec(M/s)':>8}"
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
                f"{c.compression_ratio_bytes_per_token:>9.2f} | {cov.roundtrip_exact_rate:>7.3f} | "
                f"{p.train_time_sec:>8.2f} | {p.encode_bytes_per_sec/1024:>9.1f} | "
                f"{p.decode_tokens_per_sec/1e6:>8.2f}"
            )

            # Run LM benchmark on the primary models (skipping redundant greedy wrapper)
            if adapter is not greedy_same_vocab:
                lm_res = run_lm_benchmark(adapter, train_docs, eval_docs, lm_cfg)  # type: ignore[arg-type]
                lm_results.append(lm_res.to_dict())

        print("\n=== Downstream Transformer LM Evaluation (Fixed 120 Steps / 1672.46 GFLOPs) ===")
        lm_header = (
            f"{'Tokenizer':<20} | {'ValLoss':>7} | {'BPB':>6} | {'BytePPL':>8} | "
            f"{'BytesSeen':>9} | {'Ctx(B/win)':>10} | {'Inf(KB/s)':>9}"
        )
        print(lm_header)
        print("-" * len(lm_header))
        for r in lm_results:
            print(
                f"{r['tokenizer_name']:<20} | {r['val_token_loss']:>7.3f} | {r['val_bits_per_byte']:>6.3f} | "
                f"{r['val_byte_perplexity']:>8.3f} | {r['train_bytes_seen']:>9,} | "
                f"{r['context_bytes_per_window']:>10.1f} | {r['inference_bytes_per_sec']/1024:>9.1f}"
            )

        out_path = EXP_DIR / "results.json"
        out_path.write_text(
            json.dumps(
                {
                    "corpus": "roneneldan/TinyStories (TinyStoriesV2-GPT4-valid.txt, 5000 stories)",
                    "backend": backend,
                    "evaluation": eval_reports,
                    "lm_benchmark": lm_results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
