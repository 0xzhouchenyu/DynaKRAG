"""Command-line interface for DynaKRAG training and evaluation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from dynakrag.controller import AdvantageScorer, ContinuationGate
from dynakrag.engine import DynaKRAGRunner, RunnerConfig
from dynakrag.llm import OpenAICompatibleLLM
from dynakrag.metrics import evaluate_prediction
from dynakrag.retrieval import HybridFAISSRetriever, InMemoryRetriever
from dynakrag.state import EvidenceState, LOOP_ACTIONS

LOGGER = logging.getLogger("dynakrag")


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_runner_config(cfg: dict[str, Any]) -> RunnerConfig:
    ctrl = cfg.get("controller", {})
    comp = ctrl.get("compression", {})
    ans = ctrl.get("final_answer", {})
    gen = cfg.get("generation", {})
    return RunnerConfig(
        action_set=tuple(ctrl.get("action_set", LOOP_ACTIONS)),
        max_steps=int(ctrl.get("max_steps", 4)),
        step_top_k=int(ctrl.get("step_top_k", 3)),
        final_context_k=int(ctrl.get("final_context_k", 12)),
        dense_pool_top_k=int(ctrl.get("dense_pool_top_k", 10)),
        max_retrieval_calls=ctrl.get("max_retrieval_calls"),
        action_selection=str(ctrl.get("action_selection", "learned")),
        fixed_horizon=bool(ctrl.get("fixed_horizon", False)),
        compression_enabled=bool(comp.get("enabled", True)),
        compression_style=str(comp.get("prompt_style", "answer_focused")),
        compression_max_snippets=int(comp.get("max_snippets", 8)),
        compression_max_tokens=int(comp.get("max_new_tokens", 256)),
        control_max_tokens=int(ctrl.get("control_max_tokens", 192)),
        answer_max_tokens=int(ans.get("max_new_tokens", 48)),
        answer_prompt_style=str(ans.get("prompt_style", "strict_multihop")),
        temperature=float(gen.get("temperature", 0.0)),
        retrieval_call_cost=float(ctrl.get("retrieval_call_cost", 128.0)),
        control_llm_cost=float(ctrl.get("control_llm_cost", 128.0)),
        seed=int(cfg.get("seed", 13)),
    )


def _build_retriever(cfg: dict[str, Any]) -> HybridFAISSRetriever | InMemoryRetriever:
    ret_cfg = cfg.get("retrieval", {})
    corpus_jsonl = ret_cfg["corpus_jsonl"]
    faiss_path = ret_cfg.get("faiss_index_path")
    if faiss_path and Path(faiss_path).exists():
        return HybridFAISSRetriever(
            corpus_jsonl=corpus_jsonl,
            faiss_index_path=faiss_path,
            bge_model_name=str(ret_cfg.get("bge_model", "BAAI/bge-large-en-v1.5")),
            rrf_results_jsonl=ret_cfg.get("rrf_results_jsonl"),
            device=str(ret_cfg.get("device", "cuda:0")),
        )
    return InMemoryRetriever(_read_jsonl(corpus_jsonl))


def _build_llm(cfg: dict[str, Any]) -> OpenAICompatibleLLM:
    gen = cfg.get("generation", {})
    return OpenAICompatibleLLM(
        base_url=str(gen.get("base_url", "http://127.0.0.1:8000/v1")),
        model=str(gen.get("model", "qwen2.5-7b-instruct")),
        api_key=gen.get("api_key"),
        timeout=int(gen.get("timeout", 120)),
    )


def _reconstruct_state(example_id: str, question: str, step_record: dict[str, Any]) -> EvidenceState:
    meta = step_record.get("pre_state") or {}
    return EvidenceState(
        question=question,
        example_id=example_id,
        docs=[dict(doc) for doc in step_record.get("pre_state_docs", [])],
        frontier_cursor=int(meta.get("frontier_cursor", 0)),
        last_query=str(meta.get("last_query") or question),
        gap=str(meta.get("gap") or ""),
        sufficient=bool(meta.get("sufficient", False)),
        sufficiency_checked=bool(meta.get("sufficiency_checked", False)),
        actions=list(meta.get("actions") or []),
        retrieval_calls=int(meta.get("retrieval_calls", 0)),
        llm_calls=int(meta.get("llm_calls", 0)),
        prompt_tokens=int(meta.get("prompt_tokens", 0)),
        completion_tokens=int(meta.get("completion_tokens", 0)),
    )


def _load_optional_models(cfg: dict[str, Any]) -> tuple[AdvantageScorer | None, ContinuationGate | None]:
    models = cfg.get("models", {})
    adv = None
    cont = None
    adv_path = models.get("advantage_path")
    if adv_path and Path(adv_path).exists():
        adv = AdvantageScorer.load(adv_path)
    cont_path = models.get("continuation_path")
    if cont_path and Path(cont_path).exists():
        cont = ContinuationGate.load(cont_path)
    return adv, cont


def run_stage(cfg: dict[str, Any], stage: str) -> None:
    out_dir = Path(cfg.get("output_dir", "artifacts/run"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 13))
    train_cfg = cfg.get("training", {})

    if stage == "train_advantage":
        labels_path = Path(train_cfg.get("advantage_labels_jsonl", out_dir / "advantage_labels.jsonl"))
        model = AdvantageScorer.fit(
            _read_jsonl(labels_path),
            n_estimators=int(train_cfg.get("n_estimators", 300)),
            min_samples_leaf=int(train_cfg.get("min_samples_leaf", 8)),
            calibration_fraction=float(train_cfg.get("calibration_fraction", 0.2)),
            seed=seed,
        )
        save_path = Path(cfg.get("models", {}).get("advantage_path", out_dir / "advantage_scorer.pkl"))
        model.save(save_path)
        LOGGER.info("Saved AdvantageScorer to %s (%s)", save_path, model.summary)
        return

    if stage == "train_continuation":
        labels_path = Path(train_cfg.get("continuation_labels_jsonl", out_dir / "continuation_labels.jsonl"))
        gate = ContinuationGate.fit(
            _read_jsonl(labels_path),
            n_estimators=int(train_cfg.get("n_estimators", 300)),
            min_samples_leaf=int(train_cfg.get("min_samples_leaf", 8)),
            calibration_fraction=float(train_cfg.get("calibration_fraction", 0.2)),
            seed=seed,
        )
        save_path = Path(cfg.get("models", {}).get("continuation_path", out_dir / "continuation_gate.pkl"))
        gate.save(save_path)
        LOGGER.info("Saved ContinuationGate to %s (%s)", save_path, gate.summary)
        return

    retriever = _build_retriever(cfg)
    llm = _build_llm(cfg)
    runner_cfg = _build_runner_config(cfg)

    if stage == "build_labels":
        examples = _read_jsonl(cfg["data"]["train_jsonl"])
        explore_cfg = _build_runner_config(cfg)
        explore_cfg.fixed_horizon = bool(train_cfg.get("exploration_fixed_horizon", True))
        runner = DynaKRAGRunner(retriever=retriever, llm=llm, config=explore_cfg)
        adv_rows: list[dict[str, Any]] = []
        cont_rows: list[dict[str, Any]] = []
        for ex in examples:
            ex_id = str(ex["id"])
            question = str(ex["question"])
            traj = runner.run(ex_id, question)
            prefixes = [
                (int(step["step"]), _reconstruct_state(ex_id, question, step))
                for step in traj.steps
            ]
            adv_rows.extend(
                runner.build_counterfactual_advantage_labels(
                    example_id=ex_id,
                    question=question,
                    supporting_titles=ex.get("supporting_titles", []),
                    prefix_states=prefixes,
                    lambda_opportunity=float(train_cfg.get("lambda_opportunity", 0.0)),
                    beta_cost=float(train_cfg.get("beta_cost", 0.0)),
                )
            )
            cont_prefixes = [
                (
                    int(step["step"]),
                    _reconstruct_state(ex_id, question, step),
                    str(step["action"]),
                )
                for step in traj.steps
            ]
            cont_rows.extend(
                runner.build_continuation_labels(
                    example_id=ex_id,
                    question=question,
                    gold_answer=str(ex.get("answer", "")),
                    final_prediction=traj.prediction,
                    prefix_states=cont_prefixes,
                )
            )
        _write_jsonl(train_cfg.get("advantage_labels_jsonl", out_dir / "advantage_labels.jsonl"), adv_rows)
        _write_jsonl(train_cfg.get("continuation_labels_jsonl", out_dir / "continuation_labels.jsonl"), cont_rows)
        LOGGER.info("Wrote %d advantage rows and %d continuation rows", len(adv_rows), len(cont_rows))
        return

    if stage == "infer":
        examples = _read_jsonl(cfg["data"]["eval_jsonl"])
        adv, cont = _load_optional_models(cfg)
        runner = DynaKRAGRunner(
            retriever=retriever,
            llm=llm,
            advantage_scorer=adv,
            continuation_gate=cont,
            config=runner_cfg,
        )
        predictions: list[dict[str, Any]] = []
        for ex in examples:
            ex_id = str(ex["id"])
            question = str(ex["question"])
            traj = runner.run(ex_id, question)
            row: dict[str, Any] = {
                "id": ex_id,
                "question": question,
                "prediction": traj.prediction,
                "actions": traj.actions,
                "retrieval_calls": traj.retrieval_calls,
                "llm_calls": traj.llm_calls,
                "total_tokens": traj.total_tokens,
                "final_prompt_tokens": traj.final_prompt_tokens,
                "selected_titles": [d.get("title") for d in traj.selected_docs],
            }
            if "answer" in ex:
                row.update(
                    evaluate_prediction(
                        traj.prediction,
                        str(ex["answer"]),
                        traj.selected_docs,
                        ex.get("supporting_titles", []),
                    )
                )
            predictions.append(row)
        _write_jsonl(out_dir / "predictions.jsonl", predictions)
        if predictions and "f1" in predictions[0]:
            mean_em = sum(r["em"] for r in predictions) / len(predictions)
            mean_f1 = sum(r["f1"] for r in predictions) / len(predictions)
            mean_tok = sum(r["total_tokens"] for r in predictions) / len(predictions)
            LOGGER.info(
                "Evaluated %d examples | EM=%.4f | F1=%.4f | Mean Tokens=%.1f",
                len(predictions),
                mean_em,
                mean_f1,
                mean_tok,
            )
        return

    raise ValueError(f"Unknown stage: {stage!r}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="DynaKRAG CLI (AAAI 2027)")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=("build_labels", "train_advantage", "train_continuation", "infer"),
        help="Pipeline stage to execute.",
    )
    args = parser.parse_args()
    with Path(args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    run_stage(cfg, args.stage)


if __name__ == "__main__":
    main()
