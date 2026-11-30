# Auto Visualization

**Turn a GitHub repository URL and a model `.py` path into a local, source-grounded model visualization.**

Auto Visualization helps researchers connect GNN, Transformer, ResNet, and multimodal model implementations with their architecture. It analyzes the supplied Python file instead of selecting a fixed model diagram. The experience takes inspiration from [Brendan Bycroft’s LLM Visualization](https://bbycroft.net/llm).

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

If port 3001 already has an Auto Visualization server, use **New model** in that workspace or pass another CLI `--port`. Run `npm run visualize -- --help` to see all options.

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

## Official Transformer and ResNet sources

The repository URL and `.py` path can be entered directly, or selected from the home-page examples:

| Model | Repository | Model file |
| --- | --- | --- |
| PyTorch Transformer | `https://github.com/pytorch/pytorch` | `torch/nn/modules/transformer.py` |
| Torchvision ResNet | `https://github.com/pytorch/vision` | `torchvision/models/resnet.py` |

These supported source programs generate deterministically without an LLM request, including when a Research AI provider is configured. Source is pinned to a commit and parsed with Python AST; no downloaded Python, model dependency, training setup or checkpoint is executed.

- **ResNet:** the source factory selects ResNet-18/34/50/101/152. The graph follows `forward` through `_forward_impl`, stem convolution/normalization/pooling, source-declared residual blocks, projection shortcuts, adaptive average pooling, flattening and the classifier. `BasicBlock` is not mistakenly selected as the whole model simply because it occurs first in the file. The default output is `[N, 1000]` logits, without an invented softmax.
- **Transformer:** the declared constructor defaults select encoder/decoder depth, model width and head count. Self-attention and decoder cross-attention expand Q/K/V projections, split heads, scaled scores, masks, stable softmax, value mixing, concatenation and output projection. Residual/normalization/feed-forward order follows `norm_first`; the pre-norm entry explicitly overrides that source default. The output remains `[T, N, d_model]`, without adding a vocabulary head.
- **One architecture canvas:** source blocks carry readable tensor previews. Selecting a block unfolds its internal operator tensors and calculation in place. The **operator tensors** entry can also expose the complete source graph at once. Replay and the operation list follow source call order across helper methods, independently of graph layout. External memory and shortcut operands remain connected during block replay. Larger repeated stacks show a representative layer and an explicit repetition count; layer instances do not claim shared learned weights or shared activation values.
- **Inference reference:** dropout is an identity; BatchNorm uses running statistics; LayerNorm uses trailing-feature population variance. Optimized/fused dispatch and runtime validation branches are not simulated. Attention internals are operator-contract expansions at the source call site. Masks absent from the selected inputs remain absent.
- **Computed examples:** small convolution, normalization and attention examples accompany some output-write steps. They are calculated locally with explicit toy data and labeled separately from model activations. The imported tensors retain symbolic values.

Batch/token/image extents remain symbolic unless source configuration establishes them. Spatial convolution and pooling layouts use their declared stride/padding/dilation; source tensor shapes retain every axis while numeric previews show a labeled matrix or image/head slice. Unsupported source changes produce an explicit program error and retain source inspection rather than substituting an unrelated model. The GNN Propagation reference is not shown as a Transformer or ResNet algorithm.

Run the offline regression tests and the live official-source import check with:

```bash
npm test
npm run verify:official
# Against an already running app:
npm run verify:official -- --base-url http://127.0.0.1:3001
```

The live check uses the same HTTP import endpoint as the UI, verifies all 14 model/view configurations, and writes a report to ignored `tmp/official-models/verification.json`. It checks one final output, connectivity, source citations, output layout, supported operator coverage, packet transfers, complete replay plans and valid 3D operand traces for the same connected examples. It does not replace an interactive browser check or measure trained-model inference.

## Unified model exploration

The workspace has one **Architecture & tensors** canvas. Every extracted tensor has a source shape, a readable 2D preview when a corresponding example exists, and links to its producers. A pinned, interactive 3D architecture occupies the top of the same canvas while the selected tensor’s calculation unfolds below. The previous labeled navigator opens from **Reference map** as an overlay. Transformer and ResNet blocks expand into their internal tensors on that same canvas; parent inputs, residual branches and encoder-memory dependencies remain explicit. Clicking a tensor cell chooses its output element and seeks the shared calculation player. Source expressions and exact lines appear inside the expansion.

- **3D architecture:** drag to orbit, Shift-drag to pan, scroll or use +/− to zoom. Fit restores the full model; Focus shows the current calculation; Expand increases scene height. **Hide 3D** folds the entire top section into a small **Show 3D** bar so the lower calculation has more space, preserving selection and playback position. Source dependencies remain connected, and an active neural block unfolds into its internal operator tensors in 3D. Follow playback centers the active output and its actual reduced-example operands, including kernels, attention Q/K, and GNN features and adjacency weights. Clicking a 3D output cell selects the same element in the lower calculation. Selected values are readable below the tensors; individual cell numbers appear when zoomed in. Tensor geometry samples the source axes and does not represent actual allocated memory.

- **GNN:** input and layer graphs, normalized adjacency, neighbor contributions and a running sum share one selection and clock. Select a node in a layer, an adjacency receiver/sender pair, or a feature. Each incoming message is weighted before its arrival is accumulated. Layer updates are synchronous. LightGCN combines layers including the initial embedding and computes user–item dot products; the GCN reference includes self loops, a displayed fixed weight matrix and ReLU.
- **Editable GNN inputs:** choose 1–4 example layers, edit 3-dimensional node vectors, and toggle edges. Every layer and final score is recomputed from the same inputs. There is no separate operator-lab page in this workflow. A source model without a complete executable mapping is explicitly labeled as a mean-message reference rather than presented as a faithful reconstruction of its additional branches.
- **Transformer:** a connected, reduced-width example carries token features through Q/K/V projection, head splitting, scaled scores, softmax, value mixing, residuals, normalization and feed-forward layers. Encoder memory is a separate input to decoder cross-attention. Select a head or output cell to inspect its operands. This example uses 4 features and 2 heads; the actual source configuration remains visible above it.
- **ResNet:** a reduced single-channel image follows source-declared kernels, stride, padding, dilation, pooling and shortcut operations. Selecting an output pixel highlights its input region. Kernel terms, the accumulator and output remain linked. The example classifier produces three illustrative logits; the source model's output layout remains `[N, 1000]`.
- **Connected values:** every numerical consumer reads its producer's result. Repeated neural blocks are evaluated with separate deterministic example parameters. Comparing pre-norm and post-norm preserves the corresponding example weights. Architecture previews show completed example values; the selected calculation keeps its output pending until the write phase. These small inputs and parameters are explicit educational examples, not checkpoints or captured model activations.
- **Playback:** play/pause, previous/next, reset, speed and timeline seeking drive each explorer from one clock. Pausing freezes the packets, including architecture-edge transfers. Opening the source or Research AI drawer pauses the same player and preserves its position. Follow playback can be disabled, and calculations can be collapsed to inspect the entire architecture.

The architecture follows an **End-to-end** entry, preferring `full_sort_predict`, then `predict`, then `forward` when available. Local helper returns feed callers, cached state remains explicit, and unused method graphs are excluded. Source helper results remain connected to their consumers in the architecture. **Source method details** retains the independent method graphs for inspection.

The **Source** and **Research AI** buttons open drawers alongside the existing canvas. Source highlights the current tensor’s code at the pinned commit. Research AI grounds questions in the source and selected operation. Local `.graphlab/projects/` persistence and JSON or Markdown export remain available.

Auto Visualization parses downloaded Python without executing it or loading checkpoints. Supported canonical source programs and individual operator contracts determine the procedure. Arbitrary imported helpers and runtime-dependent branches remain analysis boundaries. Source architecture, reduced numerical examples and trained-model inference are different levels of evidence.

## Connect an LLM

Without a configured provider, Auto Visualization creates a clearly labeled **STATIC** Python AST view. Research AI remains unavailable; the application does not imitate an AI response.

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

Static analysis inspects supported methods such as `forward`, `predict`, `message`, `aggregate`, and `encode`, along with component declarations. Inherited implementations, external files, runtime configuration, and dynamically constructed models are not fully resolved. Loops and branches remain architecture source blocks and are not executed. The tensor replay can expand a simple loop body once at symbolic iteration k; it does not infer the runtime iteration count or choose conditional branches. Display limits produce explicit summaries or warnings. Operation classification is a call-name heuristic, so inspect the inline source context to check the actual implementation.

The architecture is a **source/symbolic representation**. Reduced example matrices are educational calculations, not observed tensor allocations or checkpoint activations. Dimensions without static evidence remain symbolic or unknown. The application does not generate trained weights, runtime embeddings, recommendation scores, or performance metrics. It validates LLM source-line bounds and node references, but a researcher must still check whether each cited line supports its explanation.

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
| `src/components/` | Unified tensor architecture, inline calculations, source inspection, Research AI |
| `src/core/` | Shared contracts, API client, layout and tensor interpretation |
| `server/source.ts`, `server/python_ast.py` | Pinned GitHub source retrieval and non-executing AST analysis |
| `server/llm.ts` | Source-grounded architecture/research requests and response validation |
| `server/app.ts`, `server/store.ts` | Local API, web serving, project persistence |
| `server/cli.ts` | CLI import, analysis, local URL and browser launch |
| `docs/PLAN.md` | Implementation plan and scope |
| `docs/VALIDATION.md` | Recorded validation results and unverified behavior |

See [the validation log](docs/VALIDATION.md) for the current revision’s verification status. Mocked provider tests validate integration behavior; they do not establish live model quality.

## Assignment relevance

The recurring research need is to reconcile a model’s paper-level architecture with its `.py` implementation. Beyond pasting code into a general chatbot, Auto Visualization adds a pinned input revision, a reusable local URL, source-linked operations and tensors, and questions grounded in the current visual selection.

Assignment R2, meaningful LLM integration, must be demonstrated using a real configured provider for **semantic architecture synthesis and research reasoning**. Static mode alone does not satisfy that condition. Record real questions and responses, citation accuracy, differences from a general chatbot, and failure cases during evaluation. The English technical report PDF, 3–5 minute demonstration video, public repository, and final submission ZIP are separate submission tasks.

## References and attribution

- [GNN 101](https://visual-intelligence-umn.github.io/GNN-101/) and its [source repository](https://github.com/Visual-Intelligence-UMN/GNN-101): reference for linked graph, matrix, neighborhood and calculation views. The explorer and example engine here are independently implemented.
- [LLM Visualization](https://bbycroft.net/llm) and [llm-viz](https://github.com/bbycroft/llm-viz): inspiration for exploring code alongside computational structure. This project does not copy its renderer code.
- [MMRec](https://github.com/enoche/MMRec): multimodal recommendation research implementations used as realistic input examples. Imported source retains its upstream rights and license.
- [OpenAI Chat Completions API](https://developers.openai.com/api/reference/resources/chat): reference for OpenAI-compatible request formats.

The initial project goal was to build a web visualization tool for GNN, GCN, LightGCN, and multimodal recommendation models, taking inspiration from llm-viz and MMRec. The current interface accepts a repository URL and model file so those examples can be explored without hardcoding a separate diagram for each model.

Numerical reference sources: [LightGCN](https://arxiv.org/abs/2002.02126), [GCN](https://arxiv.org/abs/1609.02907), and [Attention Is All You Need](https://arxiv.org/abs/1706.03762). The reference algorithms use explicit demo inputs and are independently implemented.
