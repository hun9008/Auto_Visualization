# Input-to-output architecture validation

Validated on 2026-11-28.

- `npm test`: 137 tests across 16 files, including per-call instantiation, positional/keyword/nested argument bindings, return consumers, cached-state prerequisites, conditional return alternatives, compact conditional modules, complete methods beyond the old diagram budget, connectivity/cycle audit, default UI entry-point selection, AST metadata migration and Research AI selection compatibility.
- `npm run build`: TypeScript and Vite production build passed.
- Saved-source audits using freshly parsed Python AST metadata (also checked through the running local API):

| Model entry point | Displayed nodes | Terminal nodes | Disconnected nodes | Cycles |
| --- | ---: | ---: | ---: | --- |
| LightGCN.full_sort_predict | 21 | 1 (`scores`) | 0 | none |
| MMGCN.full_sort_predict | 19 | 1 (`score_matrix`) | 0 | none |
| LATTICE.full_sort_predict | 43 | 1 (`scores`) | 0 | none |
| MGCN.full_sort_predict | 60 | 1 (`scores`) | 0 | none |

LightGCN helper returns connect at their real callers (L116 and L158), followed by the final score return at L164. MMGCN's `forward` return is unused by prediction; its write to `self.result` feeds a separately marked cached-state dependency. LATTICE's configuration-dependent forward return alternatives remain explicit and do not get dropped from its prediction graph.

The input boundary groups method arguments, model state and unresolved prerequisites. These are source-level connectivity checks, not proof of runtime branch behavior, checkpoint values or imported-library execution. Individual source-method views intentionally remain separate source graphs. Earlier LLM workspaces blocked by the old language check now open a source view, preserving their stored AI interpretation without a network generation request.

## Previous revision: integrated architecture replay validation

Validated on 2026-11-28.

- `npm run build`: passed (TypeScript and Vite production build).
- `npm test`: 125 tests passed across 15 files. The local HTTP integration tests required running outside the filesystem/network sandbox; the initial sandbox run timed out while starting HTTP fixtures.
- New execution tests verify exact source provenance instead of LLM prose, selected output indices, sparse/matrix multiply rules, transpose indexing, incompatible dimensions, unresolved inner dimensions, source loop-body lines, softmax/reduction axes, Linear bias=False, and unsupported-expression boundaries.
- New UI tests verify packets move inside the full architecture, exact pause positions, highlighted operands, source citations, output-cell seeking, backward stepping, hidden-tab pause and position retention, and no reset when leaving a picked producer.
- Existing application, propagation, numerical operator, source analysis, API and persistence tests pass.
- Saved LightGCN source: 9 visible forward tensors, 34 replay frames, sparse multiplication mapped to L120, local embedding-helper expansion and explicit symbolic loop boundaries at L119.
- Saved MMGCN source: runtime visual/text branches remain source boundaries; no LightGCN/reference operation is inserted into those branches.
- Native Dia browser inspection confirmed the local LightGCN workspace opens in Tensors, retains the complete architecture when selecting the loop, shows source-linked inline computation controls, and keeps Inspector context synchronized. The default camera and overview labels were adjusted after visual inspection.

This replay shows source-level procedures and symbolic indices. It does not execute the imported Python, load model checkpoints, infer runtime branch decisions or publish runtime activation values. Independently sampled illustrative colors remain labeled. The Propagation/Operator lab numerical demos remain separate reference computations.

## Validation log

## Current revision: English interface and tensor visualization

Validated on 2026-11-28 after integrating the tensor-view revision.

- `npm test`: **65 tests pass in 7 files**.
- `npm run build`: TypeScript checks and the production build pass.
- English scan: no Korean text in project-authored UI, backend, prompts, tests, docs, HTML or example configuration. Imported source and supplied assets retain their original contents.
- Tensor descriptors use literal source dimensions and unresolved source expressions. Unsupported LLM shape claims are ignored. Tuple/list outputs are structural collections; `None` and primitive initializers are placeholders/scalars rather than fabricated matrices.
- The default Tensor view renders individual cells, perspective/depth, source dependencies, dimensions and source-linked selection. It supports orbit/pan, zoom, fit, focus, reset, and the existing walkthrough.
- UI tests verify 3D cell selection synchronized with the slice inspector, illustrative-value provenance, camera rotation/focus/zoom/reset, source navigation, empty tensors, and unexpanded higher axes. DOM tests do not establish actual browser layout.
- Tensor tests verify Linear/Embedding dimensions, symbolic configuration axes, literal allocations, stack/mean/cat/mm reasoning, collections, placeholders, determinism, bounded samples, empty tensors and scalars.
- Backend tests verify English static-project migration without changing saved source, and explicit regeneration of prior LLM analyses. No provider request is made automatically when a legacy LLM analysis needs regeneration.

The existing LightGCN and MMGCN local projects were loaded through the updated server on port 3010. Both returned HTTP 200, retained their pinned commit and migrated generated descriptions/warnings to English. A separate live LightGCN source import also succeeded.

One-off geometry validation rendered both real model Tensor views to standalone SVG markup, checked finite coordinates, and rasterized them for an isolated tensor-scene inspection. This identified crowded overview labels; overview labels were simplified and shape/role details remain in the Inspector. This check is **not a browser screenshot or complete application visual QA**.

Local `/v/:id`, production JavaScript and CSS return HTTP 200, and the document language is `en`. The updated production server is running at `http://127.0.0.1:3010`. Existing independently launched servers must be restarted to load backend changes.

### Current verification limits

- The browser control host remained unavailable, so native pointer behavior, complete desktop/mobile layout and browser opening have not been verified in a real browser.
- No live LLM request was made for this revision. Provider behavior and response validation remain tested with mocks; no claim is made about live reasoning quality.
- Tensor extents are source/symbolic diagrams. Optional numeric samples are generated independently for each tensor and **do not simulate propagation or execute the imported model**.
- At most three axes are expanded visually. Empty tensors show no elements; higher axes and tuple/list collections are explicitly described.

## Earlier structural-view baseline

The following results were recorded on 2026-11-28, macOS arm64, Node.js 25.5.0, Python 3.9.6, before the tensor-view revision.

## Automated checks

- `npm test`: 41 passing tests in 5 files.
- `npm run build`: TypeScript checks and Vite production build pass.
- Source tests cover repository/path/ref validation, revision pinning, download bounds, Python syntax errors, non-execution, reassigned variables, mutation through loops, class-scoped components, Python 3.9 control blocks, and complete-method summaries.
- Service tests cover configuration, local project persistence/reload, invalid requests, cross-site writes, missing provider behavior, LLM JSON/source-line/node validation, provider errors, and scoped static node IDs.
- Graph layout tests cover dependencies supplied out of order and cyclic components.
- UI DOM tests cover repo input → local URL → graph selection → matching source line → JSON export; saved URL reload; disabled AI without configuration; and failed import/retry.
- API client test checks that an empty optional ref is omitted from the request.

The LLM tests use mocked provider responses. They prove integration and validation behavior, not the quality of a real model's reasoning.

## Live public source imports

| Repository | File | Result |
| --- | --- | --- |
| enoche/MMRec | `src/models/lightgcn.py` | LightGCN: 18 nodes, 18 dependencies, 3 method scopes |
| enoche/MMRec | `src/models/mmgcn.py` | MMGCN: 32 nodes, 31 dependencies, 5 scopes; smaller helper methods explicitly summarized |
| pyg-team/pytorch_geometric | `examples/gcn.py` | GCN: 10 nodes, 11 dependencies |
| pyg-team/pytorch_geometric | `examples/graph_sage_unsup.py` | 1 fallback source node; imported GraphSAGE implementation is outside the selected file and is not resolved |

Pinned MMRec revision: `c68ee7c9b0de1ca7c5150258322edb4994be29d9`.

Pinned PyG revision: `d1f2f8642387b6e0563d6aee227c39130746c738`.

For the successful structural examples, saved project GET requests preserved the pinned commit and local `/v/:id` pages returned HTTP 200. The GraphSAGE fallback is a recorded limitation, not a successful reconstruction of that imported model.

## CLI and standalone delivery

The full command was run:

```bash
npm run visualize -- --repo https://github.com/enoche/MMRec --model src/models/lightgcn.py --port 3010 --no-open
```

It built the application, fetched the source, parsed it without execution, persisted a static project and started the loopback server. The printed `/v/:id` URL, production JavaScript, production CSS and saved-project endpoint all returned HTTP 200. An unsupported repository URL returned HTTP 400. CLI help and port handling are implemented.

## Verification limits

- The browser access host was unavailable when opening the local page through the provided browser tool. Screenshots, visual layout at device sizes, native pointer interactions and actual browser opening have not been verified. UI tests use an in-memory DOM; they do not replace browser visual QA.
- No LLM credentials or running local model were configured. Live LLM architecture generation, reasoning quality, latency, token cost and model compatibility have not been evaluated. The displayed prototype is STATIC mode.
- The CLI's OS-specific browser launcher is implemented but was skipped with `--no-open` during verification.
- No model was trained or executed. Tensor shapes, runtime embeddings, metrics and output scores were not verified or fabricated.
- The English technical report, demonstration video and final submission archive have not been produced.

## Suggested next validation

1. Configure a JSON-capable LLM provider and regenerate the same pinned LightGCN/MMGCN examples.
2. Record source-citation correctness and missing or invented operations against a manual reading of each file.
3. Compare direct chatbot source explanation with this tool on the same questions: code navigation, source consistency, time to locate evidence, and usefulness for planning experiments.
4. Manually check desktop/mobile layout, graph pan/zoom, method filtering, source navigation and browser auto-open once browser access is available.
