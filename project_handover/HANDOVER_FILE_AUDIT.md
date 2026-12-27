# Handover file audit

Scope: current `Sigiriya-Hybrid-GraphRAG` implementation, traced through imports and execution calls. Required means required for the documented clean end-to-end package, not required for historical evaluation.

| File | Purpose | Required? | Reason |
|---|---|---:|---|
| `data/raw/SIGIRIYA – TOURISM INFORMATIONSinhalatxt.txt` | Canonical Sinhala source and 22 chunks | Yes | Builder input and source evidence |
| `original_group_work/setup_sigiriya_local.py` | Empty-db graph and vector-index builder | Yes | Current database creation entry point |
| `original_group_work/Sigiriya_GraphRAG_Stage2.py` | Manifest/source validation, Neo4j writes and inspection | Yes | Imported by builder; shared build implementation |
| `original_group_work/Sigiriya_KG_Expansion_Manifest.json` | 49 entities, 54 sourced fact definitions | Yes | Graph content input |
| `src/__init__.py`, `config.py`, `embeddings.py`, `graph.py`, `retrieval.py`, `evidence.py`, `chatbot.py` | Local pipeline | Yes | Imports for retrieval, selection and CLI |
| `src/prompting.py`, `generation.py`, `verification.py`, `legacy_rag_prompt.py` | Prompt, SinLlama runtime and verification | Yes | Current runtime zip imports; fallback/prompt paths |
| `scripts/sinllama_handoff.py` | Evidence exporter and runtime packager | Yes | Exact evidence export and v4 runtime generation |
| `notebooks/sinllama_colab/Sigiriya_SinLlama_Evidence_Handoff_v3.ipynb` | Colab generation and verification | Yes | Current full evidence handoff notebook; packaged copy corrected for v4 |
| `requirements.txt` | Local pinned dependencies | Yes | Installation command |
| `.env.example` | Configuration variable template | Yes | Documents variables; not auto-loaded |
| `sample_questions.txt` | Small UTF-8 question list | Yes | Demonstrates evidence export input |
| `README.md` (inside ZIP) | Short execution order | Yes | New-developer orientation |
| `src/legacy_rag_prompt.py` | Optional legacy prompt renderer | Yes | Included by current runtime exporter |
| `scripts/sinllama_diagnostic_v1.py`, `sinllama_focused_comparison_v3.py`, comparison v1/v2 modules | Prompt/model experiment paths | No | Not called by selected current handoff path |
| 32-question and optimized retrieval notebooks | Evaluation | No | Not needed to build/run the pipeline |
| Executed v1/v2 notebooks and historical results | Prior runs | No | Results are not runtime inputs |
| `original_group_work` older Stage2 variants, CSVs, reports and batch scripts | Historical/experimental | No | Current setup + manifest + src pipeline supersede for this execution path |
| `data/raw` Ella and Kandy documents | Other destination corpora | No | Sigiriya-specific builder and retrieval filter do not use them |
| `.env` or passwords | Credentials | No | Must be supplied privately in local shell |

## Files selected for the ZIP
`README.md`; `requirements.txt`; `.env.example`; canonical Sigiriya source; Stage 2 builder and manifest; all `src/*.py` modules; `scripts/sinllama_handoff.py`; corrected Colab evidence handoff notebook. No outputs, model weights, credentials, caches, or historical evaluation data.

## Excluded and external
Historical variants, evaluation scripts/notebooks/results, other destination documents, tests, and generated output are excluded because they are not in the documented runtime dependency chain. E5 and SinLlama weights are external downloads; Neo4j Desktop/database is separately installed. Colab GPU access and Hugging Face model access are required for fresh generation.

## Verification and limits
Ran `python -B original_group_work/Sigiriya_GraphRAG_Stage2.py --offline-check`: passed, 54/54 sourced links and 49 entity definitions. Static inspection confirmed builder assertions for 22 chunks, 49 entities, 54 facts, 22 linked chunks, both vector indexes, and 768 dimensions. No Neo4j instance was queried and no live graph creation, retrieval, or Colab generation was run. Thus 133 is an expected fresh-database node count, not a live current DB measurement. The existing notebook/exporter v3/v4 mismatch was patched in the packaged notebook only; original repository files were not changed.
Redistribution permission for the original Sinhala source is not established by repository metadata; it is included because the builder requires it. Confirm permission before publishing the ZIP beyond the intended handover audience.
