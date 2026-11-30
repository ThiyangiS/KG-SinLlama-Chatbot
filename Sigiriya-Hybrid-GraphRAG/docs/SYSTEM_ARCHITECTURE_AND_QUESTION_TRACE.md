# Sigiriya Hybrid GraphRAG with SinLlama — System Architecture, Retrieval Workflow, and Answer Generation

Repository audit of `refactor/clean-final-graph-rag`. All paths in this report are relative to `Sigiriya-Hybrid-GraphRAG/`. The audit uses the checked-in implementation, Sinhala corpus, manifest, notebooks and saved results. The worked example pairs a saved local evidence export with its matching T4 experiment.

## 1. System overview

Sigiriya question answering uses three workflows. A one-time local setup builds the vector indexes and curated graph in Neo4j. Local question answering queries that database and selects source sentences. The final Colab workflow loads those sentences from an evidence packet, generates a Sinhala completion, and publishes either the strictly verified completion or the extractive answer prepared locally.

```mermaid
flowchart LR
    D[Original Sinhala tourism document] --> S[Local database setup]
    M[Curated graph manifest] --> S
    S --> N[(Neo4j chunks, vectors and facts)]
    Q[Sinhala question] --> R[Local retrieval and source selection]
    N --> R
    R --> L[Local extractive answer]
    R --> J[Evidence JSON]
    J --> P[Colab prompt construction]
    P --> G[4-bit SinLlama completion]
    G --> V[Strict verification]
    J --> V
    V --> A[Final Sinhala answer and source excerpts]
```

The evidence JSON carries the selected quotations and fallback across environments. The local CLI can also run optional cached SinLlama via `--sinllama`. Its default prompt profile is `source_qa`. The final notebook uses explicitly selected v3 profiles and a pinned checkpoint revision.

## 2. Document processing and vector storage

The canonical input is [data/raw/SIGIRIYA – TOURISM INFORMATIONSinhalatxt.txt](<../data/raw/SIGIRIYA – TOURISM INFORMATIONSinhalatxt.txt>). The raw directory also contains Ella and Kandy text files. The Sigiriya loader follows `SOURCE_PATH` in the Stage 2 builder and reads the single Sigiriya file using UTF-8 with BOM handling.

`original_group_work/setup_sigiriya_local.py → load_source_and_validate()` uses numbered Markdown headings. The regular expression captures each section's number, title and everything through the next numbered heading or end-of-file. The corpus has 22 such sections, so setup expects 22 chunks. There is no sentence, token or character window or overlap at this stage. A chunk can contain several facts and entities. Section 7, for example, includes fountain placement, underground channels and how gravity and pressure may have operated the system.

```python
SOURCE_PATTERN = re.compile(r'(?ms)^##\s+(\d+)\.\s+([^\n]+)\n(.*?)(?=^##\s+\d+\.|\Z)')
source = stage2.SOURCE_PATH.read_text(encoding='utf-8-sig')
chunks = {}
for n, title, body in SOURCE_PATTERN.findall(source):
    cid = f'sigiriya_{int(n):03d}'
    chunks[cid] = dict(id=cid, heading=f'{int(n)}. {title.strip()}',
                       text=body.strip(), destination='Sigiriya')
```

The ID comes from the heading number. Section 4 becomes `sigiriya_004`. Text before the first matching heading is outside the captures. A title edit with the same number keeps the ID but changes the heading and its embedding on a new build. A heading that stops matching the pattern can be swallowed by an earlier section or skipped before the first match. Adding or removing distinct numbered sections can fail the 22-chunk guard. Renumbering can break manifest references or change the chunk each fact is checked against. Repeated numbers overwrite that dictionary entry, so the final count is a guard on distinct IDs. Fact excerpts must still exist in the corresponding bodies. The setup script requires an empty target database and does not refresh an existing deployment in place.

`setup_sigiriya_local.py → main()` loads `intfloat/multilingual-e5-base` with SentenceTransformer on CPU. It encodes two lists in ID order, the full bodies and the numbered headings. Each string has a `passage: ` prefix. Both calls use batch size 2 and `normalize_embeddings=True`. The setup asserts both arrays have shape `(22, 768)`. It persists lists of floats and text properties on each chunk.

| Chunk property | Contents | Vector index |
|---|---|---|
| `id`, `destination`, `heading`, `text` | Stable section ID, Sigiriya scope, numbered heading and body | |
| `embedding` | Normalized 768-dimensional body vector | `sigiriya_chunk_vectors` |
| `embedding_heading` | Normalized 768-dimensional heading vector | `sigiriya_heading_vectors` |

Both indexes use cosine similarity and setup polls for `ONLINE` up to 90 times at two-second intervals. At runtime, `src/embeddings.py → E5Embeddings.encode_query()` lazily loads the same model from the local cache and encodes `"query: " + question` with normalization. It repeats this for each eligible subquestion. The question vector is temporary and searched against both previously stored vector sets. The question text is preserved in Sinhala.

Cosine similarity compares the direction of vectors. Texts with related meanings can point in similar directions even when their exact words differ. For the actual fountain question “දිය උල්පත් ක්‍රියාත්මක වන ආකාරය විස්තර කරන්න.”, the heading for section 7 names the fountains and the body discusses their operation. Those provide different signals to the two indexes. The saved export confirms selection of section 7 for this question. Its individual index scores are unavailable.

```mermaid
flowchart TD
    R[UTF-8 Sinhala text] --> P[Parse numbered headings]
    P --> C[22 chunk records]
    C --> H[Encode headings with E5]
    C --> B[Encode bodies with E5]
    H --> N[(Neo4j chunks and cosine indexes)]
    B --> N
    C --> V[Validate exact excerpts]
    M[Curated entities and facts] --> V
    V --> F[Write source-linked Stage 2 graph]
    F --> N
```

The same section ID ties together the original body, the two vectors and any manifest facts that cite that section. The database connection comes from `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` and `NEO4J_DATABASE`. The runtime defaults to local Bolt at port 7687 and the `neo4j` database and username. The password is supplied through the environment.

## 3. Knowledge graph construction

`original_group_work/Sigiriya_KG_Expansion_Manifest.json` is manually curated. Entities have namespaced IDs, names, kinds and aliases. Some have legacy attraction names. Each fact identifies a subject ID, relationship type, object ID, chunk ID and exact Sinhala text fragment. No model extracts entities or invents links during setup or question answering.

`original_group_work/Sigiriya_GraphRAG_Stage2.py → load_manifest(), extract_excerpt(), validate_facts()` checks unique `sg:` entity IDs, known endpoints, approved relationship types and valid chunk ID format. It finds each fact's literal fragment in the corresponding body and extracts a surrounding source sentence or line. Fact IDs are `sg:fact:` plus the first 20 hex digits of SHA-256 over subject, relationship, object, chunk ID and fragment joined with pipes. Excerpt validation establishes traceability to the corpus. It does not independently establish historical accuracy.

The setup creates uniqueness constraints on the IDs of `Chunk`, `TourismEntity` and `TourismFact`. `apply_graph()` writes the curated graph in one transaction using `merge_entity()`, `merge_fact()` and `link_existing_attraction()`. Entity `MERGE` uses the canonical ID, so aliases do not create additional nodes. Distinct manifest IDs can still represent overlapping concepts. Legacy `Attraction` nodes are merged by name and connected to their chunks through `MENTIONS`. Setup checks for 49 entities, 54 facts, 54 sourced entity edges and links covering all 22 chunks.

The excerpt below shows how `merge_fact()` links one fact. The production function interpolates the checked relationship type from its allowlist. Here the concrete type is the fountain-to-channels `HAS_FEATURE` example.

```cypher
MATCH (s:TourismEntity {id:$subject})
MATCH (o:TourismEntity {id:$object})
MATCH (c:Chunk {id:$chunk_id})
WHERE c.destination='Sigiriya'
MERGE (f:TourismFact {id:$fact_id})
SET f.text=$quote,f.source_chunk=$chunk_id,f.relation=$relation,
    f.scope='Sigiriya'
MERGE (c)-[:SUPPORTS_FACT]->(f)
MERGE (f)-[:FACT_SUBJECT]->(s)
MERGE (f)-[:FACT_OBJECT]->(o)
MERGE (c)-[:LINKS_TO_ENTITY {origin:'curated_fact'}]->(s)
MERGE (c)-[:LINKS_TO_ENTITY {origin:'curated_fact'}]->(o)
MERGE (s)-[r:HAS_FEATURE {fact_id:$fact_id}]->(o)
SET r.scope='Sigiriya',r.chunk_id=$chunk_id,r.evidence=$quote
```

```mermaid
flowchart LR
    A["Attraction · Fountain Garden"] -->|MENTIONS| C["Chunk · sigiriya_007"]
    A -->|KG_EQUIVALENT| S["TourismEntity · sg:fountain"]
    C -->|SUPPORTS_FACT| F["TourismFact · sg:fact:ca7c4a82c50afca44a52"]
    C -->|LINKS_TO_ENTITY| S
    C -->|LINKS_TO_ENTITY| O["TourismEntity · sg:channels"]
    F -->|FACT_SUBJECT| S
    F -->|FACT_OBJECT| O
    S -->|HAS_FEATURE| O
```

The fact node and the direct edge store the provenance needed to relate underground channels to the Fountain Garden. Runtime traverses the direct edge and reads its `chunk_id`, `fact_id` and evidence properties. It can recover source references without matching the longer path through `TourismFact`.

The direct relationship allowlist is `DEVELOPED`, `HAS_STATUS`, `HAS_ATTRACTION`, `HAS_FEATURE`, `HAS_ACTIVITY`, `DEPICTS`, `HAS_ADVICE`, `USES`, `NAMED_FOR`, `NEARBY`, `HAS_SERVICE`, `HAS_EXAMPLE`, `TRAVEL_VIA`, `TRAVEL_TO`, `ACCESSIBLE_VIA` and `HAS_RISK`. The other stored relationship types are the structural links in the diagram.

## 4. How the retriever finds relevant nodes

### Question gate and semantic search

The CLI or handoff exporter constructs `SigiriyaRetriever(session, E5Embeddings())`. The constructor preloads `Chunk` records with optional attraction names and the scoped entity alias list using `src/graph.py → load_sources(), load_entities()`. The session is read-routed. Missing or duplicate source IDs produce errors. Per question, `src/chatbot.py → SigiriyaChatbot.answer()` trims surrounding whitespace, rejects empty input and calls `quality_gate()`. Recognized live requests can return `LIVE_DATA_UNSUPPORTED` before any per-question search.

For a question that passes the gate, `src/retrieval.py → SigiriyaRetriever.retrieve()` starts with vector similarity. `fused_search()` calls `search_index()` for both indexes at `VECTOR_LIMIT=22` each. The procedure yields scored neighbors, then the query retains only Sigiriya `Chunk` rows. The limit is applied by the index procedure before the destination filter, which can reduce the number of matching rows in a shared database.

```cypher
CALL db.index.vector.queryNodes($name,$k,$vector)
YIELD node, score
WHERE node:Chunk AND node.destination = 'Sigiriya'
RETURN node.id AS chunk_id, score ORDER BY score DESC
```

`search_index()` discards the numeric scores when making the ID list. `reciprocal_rank_fusion()` adds `1/(60 + rank)` for each appearance across the two lists, with ranks starting at 1. It yields a unique ID ranking and resolves equal scores by chunk ID. An ID ranked highly by both indexes receives both contributions.

`decompose()` recognizes a limited set of two-topic Sinhala requests, including certain conjunction or paired endings. It preserves comparisons and certain phrases that must be interpreted together, such as gravity and water pressure. It returns the original question for unrecognized patterns. `_multi_query()` independently fuses heading and body results for each recognized subquestion. Within the first eight results per topic, a lexical heading preference rewards a complete heading match or at least two title-word matches. `balanced_merge()` takes candidates round-robin and deduplicates by ID. For a single question, the multi-query ranking reuses the original ranking. The selector receives the per-topic fused rankings as well as the balanced list.

### Anchor selection

`find_anchors()` case-folds and removes specified invisible Unicode characters, then matches full aliases of length at least four with boundary checks and limited Sinhala suffix handling. It sorts by longest alias and breaks ties by entity ID. It keeps up to six specific entities. The destination `sg:dest` is an explicit fallback if its alias matches and no specific alias does.

`resolve_anchors()` starts with those matches and can fill unused slots with entities linked to the first five unique whole-question RRF chunks. It subtracts generic query terms and terms already covered by aliases. `linked_entities()` follows outgoing `LINKS_TO_ENTITY` from those chunks and returns up to 100 rows. A recovered anchor needs lexical corroboration from alias, heading or body. An alias hit needs a heading hit or at least two body hits. An alias appearing in the heading can instead qualify with two heading hits or, for the first two vector positions, a heading hit or two body hits. Scoring weights alias hits by 3, heading hits by 2 and body hits by 1, with a bonus for the alias appearing in the heading. Earlier rank and ID break ties. Good vector rank alone cannot create an anchor. With zero resolved anchors, `graph_paths()` returns immediately and semantic retrieval plus source selection still proceed.

### Which paths actually execute

With anchors present, `graph_paths()` appends the destination as a bridge seed, deduplicates and caps the seeds at seven. It invokes `src/graph.py → traverse()` with the immutable allowlist described above. Both endpoints have the `TourismEntity` label in the pattern. The start node must be scoped to Sigiriya and every edge must have Sigiriya scope and a non-null fact ID.

```python
MATCH p=(s)-[:{REL_PATTERN}*1..2]->(t:TourismEntity)
WHERE ALL(r IN relationships(p) WHERE r.scope='Sigiriya' AND r.fact_id IS NOT NULL)
```

This is an excerpt from the Cypher f-string in `traverse()`. The executed query follows outgoing allowlisted relationships for one or two edges, with a fixed depth range and no dynamic depth choice. The query returns up to 300 rows before Python scoring, with no Cypher ordering before the cap. Incoming relationships, directions that would require reversing an edge, structural links and edges without the required provenance are outside this pattern.

When there are specific anchors, a destination-seeded path must include at least one of them. The code scores survivors as `3 × matched entity names/aliases + 2 × question-term overlap with edge quotes − 0.20 × edge count`. More precisely, each path entity contributes once when any sufficiently long alias is a substring of the normalized question. Rows sort by descending score, then longer path, then ordered entity IDs. The first row for each ordered entity sequence survives and at most 20 paths are retained. Thus parallel facts with identical node sequences are collapsed. Short and long paths can both survive. A connected neighbor can disappear because of edge direction, scope, missing fact metadata, destination filtering, path deduplication, ranking caps or export filtering.

This traversal is called on the current local code path when the anchor list is nonempty. The checked-in fountain and Colombo–Dambulla route exports contain two-edge results, confirming that paths of that length survived in the saved workflow. `results/retrieval/diagnostics/graph_replay.json` is a different artifact. Its rankings originate from saved live retrieval, while its paths are reconstructed from the manifest. Its experimental promotion parameters are separate from the active retriever.

### Ranking and passage selection are separate decisions

`rank_chunks()` creates a second ranking over IDs using whole-question reciprocal ranks weighted by 1.0 and multi-query ranks weighted by 0.7. Each edge on the first 15 paths contributes `0.001 × clamp(path_score / 9, 0, 1)` to its cited chunk. This can introduce a graph-linked ID outside the vector lists or change its rank below the protected window. An edge whose score contributes zero can still introduce its ID into the candidate map. By default the original RRF top three remain fixed, with the multi-query list filling any open slots. The remaining IDs are sorted by descending score and ID. The result exposes full semantic and hybrid rankings, up to eight graph paths and the protected retrieval evidence rows.

The chatbot passes the retriever's full source dictionary and retrieval object to `src/evidence.py → grounded_answer()`. Its main `extract_answer()` routine reads original, multi-query and per-topic rankings. It does not consume the hybrid order, the protected top-three evidence rows or graph paths. Direct topic routing first searches source headings and question cues across the corpus. Otherwise `candidate_scores()` permits every source as a lexical candidate and uses ranking signals as corroboration. The score is `1.4 × lexical + 0.20 × semantic + explicit-title bonus`. Lexical support is the stronger of best-sentence coverage and heading overlap discounted to 0.95. Semantic support uses reciprocal rank contributions, with a weaker weight on the additional ranking. An explicit title adds 0.45. The fallback candidate must have lexical support of at least 0.38 before quotation checks.

```mermaid
flowchart TD
    Q[Sinhala question] --> G[Input and live-data gate]
    G --> E[Whole-question E5 vector]
    E --> T[Body and heading search]
    T --> R[Whole-question RRF]
    G --> M[Optional subquestion search]
    R --> A[Alias and vector-linked anchor selection]
    A --> P[Directed one- or two-edge paths]
    R --> H[Protected hybrid ranking]
    M --> H
    P --> H
    R --> S[Source and sentence selection]
    M --> S
    C[All stored chunk text] --> S
    S --> X[Selected quotes and extractive answer]
    P --> J[Export paths with selected-source provenance]
    X --> J
```

The graph branch supplies relationship traces and can enrich the lower-ranked diagnostic candidates. The quote selector independently chooses passages from corpus text. Consequently, a surviving two-hop path neither proves that the graph added a chunk to the prompt nor that removing the graph would change the chosen quotation.

## 5. Selected evidence and the Colab contract

`extract_answer()` handles up to three facets from retrieval and normally chooses up to one source row per facet. `select_answer_quote()` uses sentence splitting, lexical overlap and intent-specific rules, such as requiring process evidence for mechanism questions. A source quote may include several sentences and can mark omissions with `[…]`. Exact person questions can use role-based extraction and may abstain when no name is directly supported. Numeric and count checks may invalidate a candidate. For partial or insufficient coverage, `refine_result()` attempts a narrow, explicit-intent recovery restricted to the original semantic top five. It checks for all recognized intended facets, deduplicates by chunk and exact quote, and checks count and process support. The main facet selector can retain the same chunk for different facets, so a unique ranked chunk and a selected source row are different units.

The selected quotes, optionally grouped under clean headings, form the local extractive answer. Status indicates full extractive support, a fact extraction, partial evidence, insufficient evidence or unsupported live data. Coverage here concerns the parts of the question supported by selected text. The retrieval evaluation tracks labeled section coverage separately from this evidence-selection decision.

`scripts/sinllama_handoff.py → export_evidence()` calls the local chatbot, checks that every selected quotation piece occurs verbatim in its stored chunk, then retains only paths whose edges all cite selected chunk IDs and whose evidence quotes and fact IDs are present. Each edge quote must be traceable to stored source text. An edge quote may lie outside the selected excerpt within that same chunk. The final packet has this structure.

| Object | Fields |
|---|---|
| Root | `schema_version: 1`, `kind: "sigiriya_evidence"`, `questions: array` |
| Question | `id`, `question`, `status`, `reason`, `subquestions: string[]`, `extractive_fallback`, `sources: array`, `graph_paths: array` |
| Source | `chunk_id`, `heading`, `source_quote`, `attractions: string[]` |
| Path | `seed`, `entity_ids: string[]`, `names: string[]`, `edges: array`, `score: number` |
| Path edge | `relation`, `fact_id`, `chunk_id`, `quote` |

The packet stores ordered sources and subquestions, supports empty arrays, and omits question vectors, vector ranks, raw scores and the resolved anchor list. The v3 A–C experiment maps the ordered sources to their individual topic questions and headings. It rejects a decomposed run with an incomplete topic mapping. The whole-row controls use the question and its selected sources together.

## 6. SinLlama inference and verification

The final entry point is [notebooks/sinllama_colab/Sigiriya_SinLlama_Focused_Comparison_v3.ipynb](../notebooks/sinllama_colab/Sigiriya_SinLlama_Focused_Comparison_v3.ipynb). It extracts the bundle created by `scripts/sinllama_focused_comparison_v3.py → write_bundle()`, using `sigiriya_sinllama_focused_runtime_v3.zip`. The archive contains the inference and verifier modules, supporting comparison/reporting scripts and the frozen evidence JSON. An uploaded `sigiriya_sinllama_evidence.json` can override the bundled one. The notebook installs pinned Transformers 4.57.1, Accelerate 1.10.1 and bitsandbytes 0.48.2, loads the packet, runs `run_selected()`, prints the decisions and downloads an answer JSON with the profiles, checkpoint, evidence hash and result records. The notebook performs no Neo4j or E5 calls because its inputs are already selected and quoted.

`src/generation.py → SinLlamaGenerator._load()` loads `SAWithanage/SinLlama-Llama-3-8B-Merged`. Focused v3 pins revision `6c4f36c2a4dc71cf8258e3586daa3a51447b7088` and permits fetching model files. The local CLI defaults to cached files. The loader uses bitsandbytes NF4 with double quantization, FP16 computation, automatic device mapping, safetensors and eval mode. Four-bit weights reduce memory requirements for the 8B model on the CUDA runtime. The saved experiment identifies a Tesla T4.

Instructions are plain text inside the rendered prompt. `src/prompting.py → build_prompt(), build_evidence_context()` combines instructions, formatted source excerpts, the question and an answer label. The renderer considers the first six source rows and deduplicates by chunk and quote. The helper defaults to 600 characters per quote when called directly, while `build_prompt()` passes `max_chars_each=None` for full quote text. `src/legacy_rag_prompt.py → render_legacy_rag_prompt()` supplies Sinhala grounding instructions, two demonstrations and an `<END_ANSWER>` instruction. The other instruction blocks are `SINHALA_SYSTEM_PROMPT` and `FOCUSED_SINHALA_INSTRUCTIONS` in `src/prompting.py`. Focused C cleans IDs and section numbers from the prompt rendering while retaining the citation rows used by verification. For these arms the tokenizer receives one rendered string with `return_tensors="pt"`.

| Profile | Prompt and scope | Recorded strict T4 decision |
|---|---|---|
| `R-Q01` | `sinhala_system_grounded` on whole factual row | Accepted |
| `R-Q05` | `legacy_rag_prompt` on whole mechanism row | Accepted |
| A | Legacy RAG separately for both Q03 topics | Both fell back |
| B | `focused_sinhala_qa` separately for both topics | Both fell back |
| C | Focused Sinhala QA with cleaner rendered evidence | Both fell back |

The final notebook defaults to the two accepted control configurations. The historical v2 replay rechecks saved completions and does not generate new tokens. The older Aura notebook, `notebooks/Sigiriya_Hybrid_colab.ipynb`, includes database access. The executed handoff notebooks under `notebooks/sinllama_colab/` instead use exported evidence and represent earlier prompt and policy comparisons. The final notebook has no saved execution outputs itself. The paired focused v3 GPU JSON holds the recorded outcomes, and its human-review fields are blank in the accompanying CSV.

`FocusedComparisonGenerator.generate_unit()` uses the v1 `ComparisonGenerator` and active `SinLlamaGenerator.propose()` decoding for these profiles. The input guard rejects prompts above 3,000 tokens. Under `torch.inference_mode()`, `model.generate()` receives the tokenizer tensors on the model input device, `do_sample=False`, repetition penalty 1.0, no-repeat n-gram size 0, and budget `min(320, max(120, evidence_tokens + 32))`. No sampling temperature or top-p override is supplied. EOS comes from model/tokenizer configuration, and padding falls back to tokenizer EOS as needed. Explicit stopping includes prompt markers, echoed questions of sufficient length, profile-specific legacy boundaries including `<END_ANSWER>`, repetition checks and the token budget. The generator decodes only the token suffix after the input, skips special tokens, saves that raw completion and trims recognized continuation markers for the candidate. Focused audits can apply profile-specific cleanup before verification.

`src/generation.py → strict_quote_verification()` checks formatting and repetition, then splits the candidate and ordered source excerpts at sentence boundaries, line breaks or elisions. It strips outer separators, case-folds and removes specified invisible characters. Every candidate piece must exactly match a selected piece after normalization. Production and final Colab decisions require complete, ordered coverage of the deduplicated expected pieces. Omission can produce `missing_selected_evidence`. An altered or extra sentence can produce `not_an_exact_selected_source_sentence`. Reordering or repeated pieces can also fail. A partial answer can be correct for the claims it includes, and a paraphrase can fail without being factually wrong.

The saved report preserves both strict and experimental decisions. `src/verification.py → verify_experimental()` uses narrow Sinhala phrase equivalences and checks invariants such as numbers, negation and uncertainty while matching claims. It can assess a supported prefix for diagnostic purposes. Final selection in focused v3 uses the strict result. A rejected, skipped or failed generation retains the saved extractive fallback, which may itself be an abstention when evidence is unavailable. `scripts/sinllama_reporting.py → print_report(), classify()` presents raw generation, support and completeness status, reason, final answer, citation excerpts and fallback flag. It distinguishes `SINLLAMA_GENERATED`, `SINLLAMA_GENERATED_CLEANED` and `EXTRACTIVE_FALLBACK`. Topic-level results can produce a mixed-origin combined answer.

## 7. Worked trace — fountain mechanism

The question is `mechanism` in the [evidence packet](../results/generation/sigiriya_sinllama_evidence.json) and Q05/R-Q05 in the [focused v3 T4 report](../results/sinllama_focused_comparison_v3/sinllama_focused_comparison_v3_gpu.json). The packet's SHA-256 matches the GPU report's `evidence_sha256` (`868eb51ceedf5c3651601aafe62b269f0af6ecbacff56c43eb62c1333d7354f2`). Q05 in the 32-question diagnostic replay is a different Mirror Wall question. It supplies no rankings for this fountain prompt.

1. **Input.** `src/chatbot.py → SigiriyaChatbot.answer()` handles the exact saved question “දිය උල්පත් ක්‍රියාත්මක වන ආකාරය විස්තර කරන්න.”
2. **Preprocessing.** `src/retrieval.py → decompose()` keeps this as one question, matching the single saved subquestion. `src/embeddings.py → E5Embeddings.encode_query()` prefixes the trimmed question with `query: ` and encodes a normalized vector in the live flow.
3. **Vector stage.** `src/retrieval.py → fused_search()` calls both indexes via `src/graph.py → search_index()`. The checked-in artifacts do not preserve historical per-index lists, similarity scores, the RRF top three or the whole-question rank of `sigiriya_007` for this exact prompt. The actual final selected chunk is `sigiriya_007`, heading `7. දිය උල්පත් උද්‍යානය`.
4. **Anchors.** `src/retrieval.py → resolve_anchors(), graph_paths()` drives seed selection. The saved paths identify `sg:fountain` as a traversal seed, and the fountain phrase in the question corresponds to its alias. The export also shows `sg:dest` as a bridge seed. The explicit and recovered anchor lists are absent from the saved packet, so the full historical anchor set and each anchor's selection route remain unverified.
5. **Graph paths.** The rows below are the recorded export from the `traverse()` and `graph_paths()` stages, after the export provenance filter. They establish which surviving paths were recorded. The entire visited neighborhood and discarded paths are unavailable.

An offline check of the current `find_anchors()` against the checked-in aliases returned only `sg:fountain` for the explicit matching stage. This check used the manifest and did not rerun the vector-linked recovery stage.

| Hops | Recorded path in export order | Path score |
|---|---|---:|
| 2 | `sg:dest` (Sigiriya) → `HAS_ATTRACTION` → `sg:fountain` (Fountain Garden) → `USES` → `sg:pressure` (gravity and water pressure) | 4.1 |
| 1 | `sg:dest` → `HAS_ATTRACTION` → `sg:fountain` | 3.8 |
| 1 | `sg:fountain` → `HAS_FEATURE` → `sg:channels` (underground waterways) | 3.8 |
| 2 | `sg:dest` → `HAS_ATTRACTION` → `sg:fountain` → `HAS_FEATURE` → `sg:channels` | 3.6 |
| 1 | `sg:fountain` → `USES` → `sg:pressure` | 3.3 |

All five paths cite `sigiriya_007` on every edge. `HAS_ATTRACTION` identifies the fountains at Sigiriya. `HAS_FEATURE` supplies the underground feed and `USES` connects the mechanism to gravity and water pressure. The two-step paths give context through Sigiriya, with both mechanism claims already available on the direct fountain edges and in one source chunk.

6. **Ranking and selection.** `rank_chunks()` could add edge support to section 7 in the diagnostic ranking. `src/evidence.py → extract_answer(), find_topic_source(), select_answer_quote()` supplies the prompt evidence. The saved packet confirms one excerpt containing the water supply and operating principle. It omits the candidate ranking, debug routing and per-sentence scores, so their historical values cannot be recovered from the packet. The placement sentence on `HAS_ATTRACTION` remains graph metadata and is absent from the selected excerpt.
7. **Final source passage.** `scripts/sinllama_handoff.py → export_evidence()` records the following `source_quote` and the attraction `Fountain Garden` for `sigiriya_007`. The locally prepared extractive fallback contains the same two sentences.

> මෙම දිය උල්පත් වෙත භූගත ජල මාර්ග ඔස්සේ ජලය ලබාදී ඇත. ගුරුත්වාකර්ෂණය සහ ජල පීඩනය භාවිත කරමින් මෙම පද්ධතිය ක්‍රියාත්මක වූ බව සැලකේ.

8. **Prompt.** `FocusedComparisonGenerator.generate_unit()` selects R-Q05. `src/prompting.py → build_prompt()` uses `render_legacy_rag_prompt()`. The saved model-facing string is reproduced below.

```text
පහත උදාහරණ අනුව ලබා දී ඇති තොරතුරු මත පමණක් පිළිතුරු සපයන්න.
ප්‍රශ්නයේ සියලු කොටස්වලට පිළිතුරු දෙන්න.
අවශ්‍ය නම් වාක්‍ය කිහිපයක් භාවිතා කරන්න.
අදාළ නොවන තොරතුරු එකතු නොකරන්න.
පිළිතුර අවසානයේ <END_ANSWER> යොදන්න.

තොරතුරු: සීගිරිය මාතලේ දිස්ත්‍රික්කයේ පිහිටා ඇත.
ප්‍රශ්නය: සීගිරිය පිහිටා ඇත්තේ කොහේද?
පිළිතුර: සීගිරිය මාතලේ දිස්ත්‍රික්කයේ පිහිටා ඇත. <END_ANSWER>

තොරතුරු: දිය ඇල්ල මීටර් 30ක් උසයි. වැසි කාලයේ ජල ප්‍රවාහය වැඩි වේ. තෙත් ගල් ලිස්සනසුලු වේ.
ප්‍රශ්නය: දිය ඇල්ලේ උස කොපමණද? එහිදී සැලකිලිමත් විය යුත්තේ ඇයි?
පිළිතුර: දිය ඇල්ල මීටර් 30ක් උසයි. වැසි කාලයේ ජල ප්‍රවාහය වැඩි වන අතර තෙත් ගල් ලිස්සනසුලු වන බැවින් සැලකිලිමත් විය යුතුය. <END_ANSWER>

තොරතුරු:
[sigiriya_007] 7. දිය උල්පත් උද්‍යානය
මෙම දිය උල්පත් වෙත භූගත ජල මාර්ග ඔස්සේ ජලය ලබාදී ඇත. ගුරුත්වාකර්ෂණය සහ ජල පීඩනය භාවිත කරමින් මෙම පද්ධතිය ක්‍රියාත්මක වූ බව සැලකේ.

ප්‍රශ්නය: දිය උල්පත් ක්‍රියාත්මක වන ආකාරය විස්තර කරන්න.
පිළිතුර:
```

9. **Generation.** `src/generation.py → SinLlamaGenerator.propose()` uses the checkpoint, NF4 settings and deterministic parameters described above. The record gives 30 evidence tokens, a budget of 120 new tokens, 35 generated tokens, EOS and padding ID 128001, and stop reason `end_answer_marker`. The saved raw completion starts with a space and ends with the marker.

```text
 මෙම දිය උල්පත් වෙත භූගත ජල මාර්ග ඔස්සේ ජලය ලබාදී ඇත. ගුරුත්වාකර්ෂණය සහ ජල පීඩනය භාවිත කරමින් මෙම පද්ධතිය ක්‍රියාත්මක වූ බව සැලකේ. <END_ANSWER>
```

10. **Verification.** `scripts/sinllama_focused_comparison_v3.py → audit()` uses the shared comparison assessment and `strict_quote_verification()`. After trimming the marker, the candidate matched both required source claims in order. The report records `accepted: true`, `reason: exact_source_quotes_only`, two exact matches, no unsupported claims and `fallback_used: false`.
11. **Final Sinhala answer.** `scripts/sinllama_reporting.py → print_report()` identifies this result as `SINLLAMA_GENERATED_CLEANED` because the final answer excludes the raw stop marker. Its supporting evidence is the quotation from `sigiriya_007` above.

> මෙම දිය උල්පත් වෙත භූගත ජල මාර්ග ඔස්සේ ජලය ලබාදී ඇත. ගුරුත්වාකර්ෂණය සහ ජල පීඩනය භාවිත කරමින් මෙම පද්ධතිය ක්‍රියාත්මක වූ බව සැලකේ.

```mermaid
flowchart LR
    Q[Fountain mechanism question] --> V[Whole-question vector search]
    V --> P[Five saved paths through Fountain Garden]
    V --> S[Selected source · sigiriya_007]
    P --> J[Evidence export]
    S --> J
    J --> L[R-Q05 legacy prompt with two source sentences]
    L --> T[T4 SinLlama completion with end marker]
    T --> K[Both source sentences matched in order]
    K --> F[Accepted cleaned SinLlama answer]
```

The packet carries both graph paths and the selected excerpt. Colab uses the excerpt to generate and verify the answer. The source's wording that the operating principle is believed to have been used is preserved.

## 8. Technical file reference

| File | Main entry points | Responsibility | Input | Output | Stage |
|---|---|---|---|---|---|
| `original_group_work/setup_sigiriya_local.py` | `load_source_and_validate`, `main` | Parse, embed, index and provision | Raw text, manifest, Neo4j environment | Chunk records, vectors, indexes and graph | Setup |
| `original_group_work/Sigiriya_GraphRAG_Stage2.py` | `load_manifest`, `validate_facts`, `merge_entity`, `merge_fact`, `apply_graph`, `graph_inspection` | Validate and persist curated facts and links | Manifest and source chunks | Sourced vertices and edges, counts | Setup |
| `original_group_work/Sigiriya_KG_Expansion_Manifest.json` | Entity and fact records | Graph definitions and evidence fragments | Curated corpus annotations | Entities, aliases and fact specifications | Setup |
| `src/config.py`, `.env.example`, `requirements.txt` | `Neo4jConfig.from_env`, model/index constants | Connection, model and dependency configuration | Shell environment and defaults | Settings and dependencies | Setup/runtime |
| `src/chatbot.py` | `SigiriyaChatbot.answer`, `main` | Apply gate and orchestrate answer | Question, retriever, optional generator | Answer, sources and retrieval metadata | Runtime |
| `src/embeddings.py` | `E5Embeddings.encode_query` | Encode Sinhala question | Question and cached checkpoint | Normalized query vector | Retrieval |
| `src/graph.py` | `connect`, `load_sources`, `load_entities`, `search_index`, `linked_entities`, `traverse` | Read vector, source and graph records | Config, vector, seed or chunk IDs | Rankings, aliases, paths and chunk records | Retrieval |
| `src/retrieval.py` | `SigiriyaRetriever.retrieve`, `fused_search`, `decompose`, `resolve_anchors`, `graph_paths`, `rank_chunks` | Fuse, resolve and traverse | Question, vectors, sources and Neo4j data | `RetrievalResult` | Retrieval |
| `src/evidence.py` | `quality_gate`, `grounded_answer`, `extract_answer`, `select_answer_quote`, `refine_result` | Pick quoted evidence and construct fallback | Question, retrieval result and source text | Status, sources, subquestions and extractive answer | Source selection |
| `scripts/evaluate_retrieval.py`, `scripts/diagnose_retrieval.py` | Evaluation and diagnostic entry points | Measure section rankings and replay graph effects | Reviewed questions and rankings or local retrieval | Results and ablation artifacts | Evaluation |
| `scripts/sinllama_handoff.py` | `export_evidence`, `write_handoff`, `generate_batch`, `write_runtime` | Validate and serialize evidence, support earlier batch runs | Local answers or saved packet | JSON and runtime archive | Handoff |
| `src/prompting.py`, `src/legacy_rag_prompt.py` | `build_evidence_context`, `build_prompt`, `render_legacy_rag_prompt` | Render profile-specific complete prompt | Question and selected source rows | Plain prompt string | Prompting |
| `src/generation.py`, `src/verification.py` | `SinLlamaGenerator.propose`, `apply_generation`, `strict_quote_verification`, `verify_experimental` | Generate and assess completion | Prompt inputs, candidate and selected quotes | Raw text, cleaned candidate and decision | Generation and verification |
| `scripts/sinllama_legacy_rag_comparison_v1.py`, `scripts/sinllama_legacy_rag_comparison_v2.py`, `scripts/sinllama_diagnostic_v1.py` | `ComparisonGenerator`, `topic_rows`, `assess` | Provide comparison decoding, topic mapping and assessment reused in v3 | Evidence rows and generation metadata | Candidates, topic units and verification records | Inference support |
| `scripts/sinllama_focused_comparison_v3.py` | `write_bundle`, `run_selected`, `run_comparison`, `audit` | Package, run or replay focused profiles | Packet, chosen profiles, GPU or prior results | Audited generation results and review CSV | Final inference |
| `scripts/sinllama_reporting.py` | `classify`, `print_report` | Explain saved decisions and answer origins | Audited records | Raw and final answers, reasons and citations | Reporting |
| `notebooks/sinllama_colab/Sigiriya_SinLlama_Focused_Comparison_v3.ipynb` | Upload, select, infer and download cells | Run final profile workflow in Colab | Runtime ZIP, optional packet, GPU | Console report and downloadable answers JSON | Final Colab workflow |

## 9. Confirmed limitations and possible next investigations

The corpus covers one destination and offers no live prices, bookings or availability. Section-based chunks combine multiple topics and depend on stable headings and IDs. The curated graph covers all chunk IDs with sourced links, but it only represents the manifest's assertions. Alias and intent patterns can miss alternative Sinhala phrasing.

The two indexes offer complementary retrieval signals. The ranks combine across indexes without comparing raw similarity values. Graph traversal is bounded by direction, depth and caps. The hybrid top three are protected and the final evidence selector has its own source heuristics. Two-hop reach does not imply better final answers. The checked-in 32-question summary scores 29 labeled questions. Original and hybrid recall@3 are both 0.8046, while hybrid recall@5 is 0.8678 versus 0.8506 for original. On seven labeled multi-topic questions, multi-query complete@3 is 0.7143 versus 0.5714 for original and protected hybrid. These metrics evaluate labeled section rankings. Answer correctness, graph-path relevance and selected evidence coverage are marked unevaluated in that report.

SinLlama can echo prompt labels, omit selected sentences or change a source's certainty. The strict verifier intentionally favors exact ordered copying, so it may reject faithful paraphrases. The input guard rejects oversized prompts and the output budget limits how much evidence a completion can reproduce. The six observed Q03 topic completions across three arms all fell back. The frozen packet makes inference independent of Neo4j while restricting Colab to pre-exported questions and their evidence. New questions need a local retrieval/export run before the final notebook can process them.

Potential future investigations include recording score-bearing vector and anchor traces during export, measuring graph contributions to selected evidence with a controlled ablation, and collecting human judgments on answer completeness and source fidelity. Such evaluation would test whether promoting graph candidates or accepting faithful paraphrases improves the end-to-end task.

## Evidence Gaps and Items Requiring Confirmation

- The worked example is traceable from saved paths and evidence through the exact prompt, raw completion and accepted final answer. Its historical per-index scores, fused ranking, explicit/recovered anchors, pre-filter paths and evidence-selector route were not saved.
- Live read-only Neo4j access with the cached E5 model would be needed to confirm current deployed node counts, index state and fresh retrieval results for the example. Any new retrieval measurement would be a reconstruction under the current environment.
- Reproducing the T4 completion or measuring runtime memory and latency would require GPU access and the pinned checkpoint. This audit uses saved output and did not run inference.
- The focused v3 human-review CSV has no completed judgments. The strict outcome establishes faithfulness to the selected corpus text under the implemented policy.
