# Graph Lab

**Turn a GitHub repository URL and a model `.py` path into a local, source-grounded model visualization.**

Graph Lab helps researchers connect GNN, GCN, LightGCN, and multimodal recommendation implementations with their architecture. It analyzes the supplied Python file instead of selecting a fixed model diagram. The experience takes inspiration from [Brendan Bycroft’s LLM Visualization](https://bbycroft.net/llm).

## Quick start

Requirements: **Node.js 22.12 or later**, **Python 3.9 or later**, and network access to public GitHub repositories. The parser uses Python’s standard library; PyTorch and a model training environment are not required.

```bash
npm install
npm run visualize -- --repo https://github.com/enoche/MMRec --model src/models/lightgcn.py
```

The command builds the web application, fetches and analyzes the source, prints a URL, and opens your default browser:

```text
http://127.0.0.1:3001/v/<project-id>
```

Keep the terminal process running while using the workspace. Press `Ctrl+C` to stop the server. Restarting the server from the same project directory restores access to saved project URLs.

```bash
# A multimodal model
npm run visualize -- --repo https://github.com/enoche/MMRec --model src/models/mmgcn.py

# Pin a branch, tag, or commit; choose a port; skip opening the browser
npm run visualize -- --repo https://github.com/enoche/MMRec --model src/models/lightgcn.py --ref master --port 3010 --no-open

# Serve a previously built application and reopen saved projects
npm start
```

If port 3001 already has a Graph Lab server, use **New model** in that workspace or pass another CLI `--port`. Run `npm run visualize -- --help` to see all options.

## Import from the web interface

```bash
npm run dev
```

Open `http://127.0.0.1:5173` and enter:

| Input | Example |
| --- | --- |
| GitHub repository | `https://github.com/enoche/MMRec` |
| Model file | `src/models/lightgcn.py` |
| Ref, optional | `master` or a commit SHA |

Choose **Generate visualization** to open `/v/<project-id>`. During development Vite proxies `/api` requests to `127.0.0.1:3001`. If you change the development API port, also update the proxy in `vite.config.ts`.

## Animated computation and exploration

The default **Tensors** view follows one **End-to-end** entry point, preferring `full_sort_predict`, then `predict`, then `forward` when available. Local helper returns feed their actual callers instead of appearing as independent model outputs. Repeated and nested calls have distinct instances and argument bindings. Unused method graphs and statements are excluded from the selected output’s ancestors.

**Return consumers** lists the returned values, receiving method and call-site source line. For LightGCN, `get_ego_embeddings()` returns to `forward()` at L116; the user/item embedding pair returns to `full_sort_predict()` at L158; `return scores` at L164 is the final output. For MMGCN, prediction reads the `self.result` stored by an earlier `forward()` invocation; a dashed cached-state dependency represents this prerequisite rather than inventing a prediction-time `forward()` call. The unused `forward()` return is excluded from that prediction flow.

The connectivity strip reports one logical input group, one logical final output and the number of disconnected nodes. Reachability and cycle checks cover the displayed graph. Tuple returns and conditional return alternatives remain one logical output boundary; this does not assert that every model returns one numerical tensor. Conditional local modules are collapsed in the overview and retain their source and call-site context. Select **Source method details** to inspect individual methods or all independent source graphs. Prediction and training loss have separate entry points.

Saved projects receive the new Python AST call metadata on opening, without another LLM request or replacement of the saved semantic interpretation.

The **Tensors** tab replays source procedures directly inside the complete 3D tensor architecture. Select an operation or an output cell, then use Play, step, speed, reset or scrub to follow its input row/column, matching multiply terms, accumulation and output write. The architecture stays visible while the current operation and source lines advance together.

- **Source-backed procedures:** matrix/sparse multiplication, transposed operands, declared `nn.Linear` weights and bias settings, stable softmax along the explicit axis, reductions, stack/concatenation, ReLU and vector normalization.
- **LightGCN:** follow the local embedding helper, then one symbolic loop-body iteration (`sparse.mm` → append), then `stack`, `mean`, user/item slicing and return. The configured layer count remains unresolved rather than being replaced with a fixed demo count.
- **One shared timeline:** geometry highlights, transfer packets, source citations, selection and formulas use the same clock. Pausing freezes packet positions. Switching tabs pauses the replay and preserves its position. Selecting an output element replays its exact indices.
- **Inspection:** the Inspector shows the active source context above tensor-cell details. The line button opens the exact current source step; returning to Tensors retains the replay.
- **Explicit boundaries:** unknown calls, composed expressions, nested control flow and conditional branches remain source boundaries. A generic GNN demo is never silently substituted for an imported operation. The replay explains symbolic index rules, not observed model activations or Python kernel execution. Only the first three terms of a larger or unresolved reduction are animated individually; the remaining reduction is shown symbolically.

The **Propagation** tab remains available as an explicit small graph computation with real local numerical values. Its Play button drives continuous packets, numerical accumulation and synchronous layer updates.

- **LightGCN:** normalize the bipartite adjacency without self loops, send weighted neighbor embeddings, sum incoming vectors, commit each layer together, average layers `0..K`, then compute user–item dot products. No feature transformation, ReLU, softmax or self-attention is inserted into this algorithm.
- **GCN reference:** add self loops, symmetrically normalize, aggregate, multiply by the displayed fixed `3 × 3` weight matrix, then apply ReLU at every demo layer. Source-specific learned parameters, dropout and final-layer choices are not reproduced.
- **Mean-message GNN reference:** average neighbors, apply the same declared weight matrix, then ReLU. This is an educational reference rule, not the definition of every GNN.
- **Interactive inputs:** choose 1–4 layers, select a node/feature, edit the initial 3-dimensional vectors, or toggle interaction edges. The engine recomputes actual values from those inputs. Receptive-field highlights show how information extends across hops.
- **Playback:** Play/Pause, speed, step, reset and scrub control one shared clock. Packets stop when paused; incomplete results stay masked. Layer output buffers become the next layer's inputs only after a synchronous commit. Switching to another workspace tab pauses execution and preserves the propagation position.
- **Linked arithmetic:** inspect the normalized adjacency row, feature column, neighbor contributions, running sum, weight multiplication, ReLU, layer history and final scores. Related source links navigate to matching operations in the imported file when available.

Inside Propagation, open **Operator lab** for four independent numerical demonstrations:

1. **Matrix multiplication:** animate matching row/column terms, their products and accumulation into output cells.
2. **Stable row softmax:** row maximum, subtraction, exponentiation, row sum and division; even large logits remain numerically stable.
3. **Two-layer MLP:** `XW1 + b1`, signed preactivations, ReLU and `HW2 + b2`.
4. **Scaled dot-product self-attention:** `Q=XWQ`, `K=XWK`, `V=XWV`, scaled `QK^T`, row softmax and `AV`. This example uses one head and no mask, residual, normalization or positional encoding.

Operator-lab inputs and weights are declared educational constants. They are not automatically inserted into LightGCN or claimed to be present in the imported model.

The other tabs remain available:

- **Tensors:** integrated source-procedure replay plus tensor rotation, zoom, fit/focus, element picking and slice inspection. Optional illustrative values are independent samples and do not supply numerical values to the symbolic replay; Propagation and Operator lab provide separate numerical references.
- **Architecture / Source:** observe extracted dependencies and navigate exact code lines at a pinned commit. The separate Source walkthrough visits operations; it is not the numerical animation player.
- **Research AI:** ask questions using the imported source and selected operation as context, with code-line evidence and limitations.
- **Persistence / export:** save workspaces under `.graphlab/projects/`, reopen local URLs and export project JSON or Markdown research notes.

### Two data paths

**Imported source → structure and symbolic source-procedure replay** supports input model files within the static-analysis and primitive-expansion limitations below. **Explicit demo inputs → computed numerical trace** supports the reference algorithms above. Graph Lab does not execute downloaded Python or load checkpoints. Family detection selects a related demo when a source declaration supports that choice; otherwise it states that the selected reference is not a faithful execution of the imported model. In particular, MMGCN and other multimodal pipelines are not reduced to a falsely labeled LightGCN implementation.

## Connect an LLM

Without a configured provider, Graph Lab creates a clearly labeled **STATIC** Python AST view. Research AI remains unavailable; the application does not imitate an AI response.

```bash
cp .env.example .env
```

Set your provider’s actual model ID and key in `.env`, then restart the server:

```dotenv
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=<your-model-id>
LLM_API_KEY=<your-api-key>
```

A local Ollama OpenAI-compatible endpoint is also supported. Install the model and start Ollama before using it:

```dotenv
LLM_BASE_URL=http://127.0.0.1:11434/v1
LLM_MODEL=<your-installed-model>
LLM_API_KEY=
```

The selected model must support `chat/completions` and JSON response mode (`response_format: json_object`). With a provider configured, visualization generation uses the LLM to synthesize a semantic architecture from the exact source and AST. Use **Reanalyze saved source** to add an LLM interpretation to an existing static project. `/api/health` reports configuration readiness; an actual analysis request verifies the connection.

All generated explanations and interface text use English. Existing static projects created by the earlier language version are rebuilt in English from their saved, pinned source when opened. The imported code and source labels remain unchanged. Earlier non-English LLM analyses open in an English source view without an LLM request. The original saved AI interpretation is retained until explicit reanalysis updates it.

Keys are read only by the server. Do not put credentials in browser-exposed `VITE_*` variables. LLM requests send the selected public Python file, repository metadata, and your questions to the configured provider. Provider failures, malformed JSON, invalid node references, and out-of-range source citations produce explicit errors.

## Pipeline and boundaries

```text
repository URL + model .py path
  → resolve the default branch or requested ref to a commit SHA
  → download that pinned file
  → extract structure with Python ast, without executing downloaded code
  → build a static graph or an LLM semantic architecture
  → persist the local project
  → open /v/<project-id>
```

The current input contract is a **public GitHub repository root URL plus a repository-relative `.py` path**. Private repositories, other Git hosts, file uploads, and whole-repository import resolution are not supported yet. Files must be UTF-8 and no larger than 120KB / 5,000 lines. GitHub’s unauthenticated API rate limit may require retrying later.

Static analysis inspects supported methods such as `forward`, `predict`, `message`, `aggregate`, and `encode`, along with component declarations. Inherited implementations, external files, runtime configuration, and dynamically constructed models are not fully resolved. Loops and branches remain architecture source blocks and are not executed. The tensor replay can expand a simple loop body once at symbolic iteration k; it does not infer the runtime iteration count or choose conditional branches. Display limits produce explicit summaries or warnings. Operation classification is a call-name heuristic, so use the Inspector to check the actual implementation.

The tensor scene is a **source/symbolic architecture representation**. Geometric volume sizes and illustrative preview cells are visual aids, not observed tensor allocation or model outputs. Dimensions without static evidence remain symbolic or unknown. The application does not generate trained weights, runtime embeddings, recommendation scores, or performance metrics. It validates LLM source-line bounds and node references, but a researcher must still check whether each cited line supports its explanation.

## Development and verification

```bash
npm test          # Source/parser, API/store, LLM validation, layout and UI tests
npm run typecheck
npm run build     # TypeScript checks and production web build
npm start         # Serve built web application and API on 127.0.0.1:3001
```

| Path | Responsibility |
| --- | --- |
| `src/App.tsx` | Repository input, local URLs, model workspace |
| `src/components/` | Tensor/architecture views, source inspection, Research AI |
| `src/core/` | Shared contracts, API client, layout and tensor interpretation |
| `server/source.ts`, `server/python_ast.py` | Pinned GitHub source retrieval and non-executing AST analysis |
| `server/llm.ts` | Source-grounded architecture/research requests and response validation |
| `server/app.ts`, `server/store.ts` | Local API, web serving, project persistence |
| `server/cli.ts` | CLI import, analysis, local URL and browser launch |
| `docs/PLAN.md` | Implementation plan and scope |
| `docs/VALIDATION.md` | Recorded validation results and unverified behavior |

See [the validation log](docs/VALIDATION.md) for the current revision’s verification status. Mocked provider tests validate integration behavior; they do not establish live model quality.

## Assignment relevance

The recurring research need is to reconcile a model’s paper-level architecture with its `.py` implementation. Beyond pasting code into a general chatbot, Graph Lab adds a pinned input revision, a reusable local URL, source-linked operations and tensors, and questions grounded in the current visual selection.

Assignment R2, meaningful LLM integration, must be demonstrated using a real configured provider for **semantic architecture synthesis and research reasoning**. Static mode alone does not satisfy that condition. Record real questions and responses, citation accuracy, differences from a general chatbot, and failure cases during evaluation. The English technical report PDF, 3–5 minute demonstration video, public repository, and final submission ZIP are separate submission tasks.

## References and attribution

- [LLM Visualization](https://bbycroft.net/llm) and [llm-viz](https://github.com/bbycroft/llm-viz): inspiration for exploring code alongside computational structure. This project does not copy its renderer code.
- [MMRec](https://github.com/enoche/MMRec): multimodal recommendation research implementations used as realistic input examples. Imported source retains its upstream rights and license.
- [OpenAI Chat Completions API](https://developers.openai.com/api/reference/resources/chat): reference for OpenAI-compatible request formats.

The initial project goal was to build a web visualization tool for GNN, GCN, LightGCN, and multimodal recommendation models, taking inspiration from llm-viz and MMRec. The current interface accepts a repository URL and model file so those examples can be explored without hardcoding a separate diagram for each model.

Numerical reference sources: [LightGCN](https://arxiv.org/abs/2002.02126), [GCN](https://arxiv.org/abs/1609.02907), and [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The reference algorithms use explicit demo inputs and are independently implemented.
