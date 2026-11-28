# Current revision: connected model entry points and return consumers

Completed on 2026-11-28.

- Extract class-scoped local calls, typed local modules, positional/keyword/nested bindings and conditional return sites from Python AST.
- Build one connected flow for a selected prediction, forward or loss entry point, with a logical input boundary and final output.
- Route helper returns to actual consumers; separate repeated call instances and cached-state prerequisites.
- Prune statements and unused method returns outside the selected output's dependencies.
- Keep conditional module bodies compact and preserve branch alternatives.
- Display return consumers and connectivity audit; keep source method inspection available.
- Upgrade stored AST metadata without re-generating LLM interpretations and accept expanded node selections in Research AI.
- Validate 137 tests, production build, and saved LightGCN/MMGCN/LATTICE/MGCN source connectivity.

## Previous revision: computation replay inside the tensor architecture

Completed on 2026-11-28.

- Default to Tensors, with source-derived procedure frames on the existing architecture volumes.
- Animate input rows/columns, multiply pairs, accumulation and output transfers using the shared timeline.
- Synchronize exact source lines, selected operation and output-cell indices; preserve paused position across tabs.
- Expand LightGCN's source embedding helper and simple loop body without inventing runtime layer counts.
- Keep unknown calls, composed expressions and branches explicit; retain numerical reference demos under Propagation.
- Validate pause/seek/step/index behavior, source fidelity, transpose/bias rules and unknown-operation boundaries.
- Complete build, 125 regression tests and native-browser visual checks.

## Graph Lab implementation plan

## Current revision: animated numerical operations and GNN layer propagation

| Step | Status | Evidence |
| --- | --- | --- |
| 1. Specify computed demo and source boundaries | completed | Continuous playback will animate computed demo operations, independently of imported model execution |
| 2. GNN/GCN/LightGCN propagation engine and trace | completed | 21 math tests; exact normalized messages, synchronous updates, k=0..K averaging and scores |
| 3. Operation animation lab | completed | Matmul, stable softmax, MLP, attention; 17 math/UI tests cover output masking and hidden playback |
| 4. Propagation player, graph and tensor synchronization | completed | Default Propagation tab; continuous packets, weighted sums, layer buffers, editable graph and timeline |
| 5. Integration, tests, documentation and local delivery | in_progress | Build passes; fixing final integration fixtures and recording verification limits |

The `update_plan` tool remains unavailable; this table tracks each completed stage.

## Previous revision: tensor visualization and English-only project

| Step | Status | Evidence |
| --- | --- | --- |
| 1. Inspect reference and define tensor provenance | completed | Reference reviewed; symbolic/source dimensions separated from illustrative values |
| 2. Tensor descriptors and illustrative preview data | completed | Source dimensions, symbolic axes and deterministic illustrative samples; 17 focused tests pass |
| 3. Input-to-output tensor renderer and inspector | completed | Default 3D cell volumes, rotation/pan/zoom, element/slice inspection and source navigation integrated |
| 4. English-only backend, prompts and project documentation | completed | UI, errors, AST warnings, CLI, prompts, tests and docs use English; legacy-view migration added |
| 5. Integrated tests, source imports and local delivery | completed with browser verification limit | 65 tests and production build pass; real projects migrated, live import and HTTP assets verified; browser host unavailable |

The `update_plan` tool is still unavailable. This table is updated after each stage completes.

## Previous prototype status

| Step | Status | Evidence |
| --- | --- | --- |
| 1. Requirements and design | completed | Updated repo + Python input contract and shared types |
| 2. Source retrieval and Python AST | completed | 21 source tests passed |
| 3. Local API, persistence, LLM and CLI | completed | 9 service tests and CLI help passed |
| 4. Interactive web workspace integration | completed | Graph, source inspector, importer and AI panel integrated; production build passes |
| 5. Real repository, browser and integration verification | completed with verification limits | 41 tests pass; real LightGCN/MMGCN/PyG GCN imports, persistence and HTTP pages verified; browser host unavailable |
| 6. Setup, usage and limitation documentation | completed | README, .env example, live CLI delivery and docs/VALIDATION.md finalized |

The current session does not expose an `update_plan` tool. This status table is the persistent fallback and is updated at each stage transition.

## Remaining validation (requires external setup)

- [ ] Live LLM architecture generation and research reasoning evaluation after a provider is configured.
- [ ] Real browser visual/interaction QA and OS browser auto-open once browser host access is available.
- [ ] English technical report, recorded demonstration, public GitHub submission and ZIP if requested.

## Product contract

Input: a public GitHub repository URL and the repository-relative model `.py` path, with an optional branch/tag/commit ref. Output: a generated model architecture workspace at a persistent local URL (`http://127.0.0.1:3001/v/<id>` in standalone mode). The CLI opens this URL automatically; the web form navigates to it after generation.

The initial examples are GNN, GCN, LightGCN, and multimodal recommendation models from MMRec. These are examples of input programs, not a hardcoded set of supported model choices.

## Plan and ownership

1. **Manager: foundation and integration** — React/TypeScript/Vite application, shared contracts, input workflow, interactive architecture graph, source inspector, research copilot, local URL routing, documentation, integration validation.
2. **Source worker** — GitHub source retrieval with pinned revision, non-executing Python AST analysis, dependency-aware structural architecture, source-level tests.
3. **Service worker** — Express API, local project persistence, OpenAI-compatible LLM architecture/explanation integration, CLI and standalone static hosting, backend tests.
4. **Manager: verification** — build/typecheck, meaningful parser/API tests, real MMRec import, browser walkthrough, reproducible setup and limitations.

## Architecture

`repo URL + .py path → pin commit → fetch source → Python AST (no model execution) → source-grounded architecture → persist project → /v/:id`

When configured, the LLM synthesizes a semantic architecture and answers research questions using the exact imported file, AST, and selected operation. Source citations and schema validation constrain its output. Without a configured provider, the tool produces an explicitly labeled static architecture; AI explanations remain unavailable. This fallback alone does not meet assignment R2.

Use React + TypeScript + SVG for an inspectable, accessible model workspace; Node/Express for local-only API, Python standard-library `ast` for source analysis, and filesystem JSON for reusable project URLs. No training environment or PyTorch installation is needed.

## Prototype boundary

- Public GitHub repositories first; private repos and other Git hosts are future work.
- Analyze the specified Python file only; do not claim whole-repository resolution or dynamic runtime tracing.
- Graph edges represent observed AST dependencies. Loops/branches remain structural source blocks.
- Unknown tensor shapes remain unknown; numerical weights, embeddings and training metrics are not fabricated.
- Do not execute downloaded Python, import model packages, or expose API keys to browser code.

## Acceptance checks

- Web form and CLI accept a repo URL and `.py` path and return an actual local workspace URL.
- Invalid URLs/paths, missing files, parse errors, and provider failures have useful visible errors.
- Graph nodes lead to matching source lines; generated projects reload by URL.
- Static mode works without API credentials and is visibly identified.
- LLM mode uses actual source context, validates source references, and has no fabricated fallback answer.
- Repeated use retains local project history and supports JSON/Markdown export for research notes.

## Assignment alignment

- R1: researchers repeatedly reconcile GNN / recommendation architecture diagrams with implementation.
- R2: an LLM synthesizes implementation-grounded architecture semantics and reasons across source operations; a configured provider is necessary to demonstrate this feature.
- R3: executable local web tool with both CLI and web ingestion.
- R4: exact code, pinned revision, navigable source citations, reusable local views and context-aware questions.
- R5: import another model without modifying the visualizer.
- R6: demonstrate LightGCN and a multimodal implementation; compare with a general chatbot using source consistency and navigation usefulness, and record actual outputs and failures.

The English technical report PDF, 3–5 minute recorded demonstration, GitHub publication and final ZIP are later submission work. Do not claim these are delivered by the initial implementation.
