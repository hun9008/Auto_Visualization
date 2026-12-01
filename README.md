![Auto Visualization: GitHub URL and model.py to a unified workspace for GNN, Transformer, and ResNet, with 3D architecture, tensor calculation replay, and source-grounded Research AI.](.github/media/readme-banner.svg)

# Auto Visualization

> A source-grounded model explorer for researchers: **see the architecture**, **replay tensor calculations**, and **ask AI with code evidence**.

[Quick start](#quick-start) · [Demo](#demo) · [Technical report](assets/AutoVisualization.pdf) · [Supported models](#supported-models) · [Research AI](#research-ai) · [How it works](#how-it-works)

---

## What is this?

Auto Visualization turns a **public GitHub repository URL + model `.py` path** into a local, source-linked workspace. It helps you connect a model's paper-level ideas to its actual implementation before setting up training or inference.

Three ways to inspect the same implementation:

- **Explore the whole model.** Follow inputs, local helper methods, intermediate tensors, and the final output in one architecture view.
- **Replay the math.** Select a tensor cell to inspect its operands, products, accumulator, and output. Edit small GNN examples to see how their results change.
- **Ask, then verify.** Research AI explains the selected operation using the pinned source, with code citations, related operations, and explicit limitations.

The same workflow covers GNN and recommendation models, supported PyTorch Transformers, and Torchvision ResNets. Downloaded model code is parsed, without being executed.

**Technical report:** [Auto Visualization: Source-Grounded Static Analysis and Interactive Tensor Exploration for Model Implementations (PDF)](assets/AutoVisualization.pdf) describes the research motivation, system design, LLM integration, demonstration cases, technical checks, and current limitations.

---

## Demo

See a GitHub import, linked architecture playback, an editable GNN calculation, Transformer attention, ResNet convolution, and a real Research AI answer.

[![Animated preview of actual architecture playback. Watch the full 80-second demo.](.github/media/demo-preview.gif)](.github/media/auto-visualization-demo.mp4)

**[Watch the 80-second demo →](.github/media/auto-visualization-demo.mp4)** · 1080p · English captions · No audio

The numerical values shown are explicit, reduced examples, separate from trained-model weights and activations.

<details>
<summary><strong>Demo chapters</strong></summary>

| Time | Demonstration |
| --- | --- |
| **00:05** | Import a GitHub repository and model `.py` file. |
| **00:12** | Inspect the full input-to-output architecture. |
| **00:19** | Play the linked architecture and calculation. |
| **00:27** | Trace weighted GNN messages, then inspect `torch.sparse.mm` in the source. |
| **00:41** | Change a toy node feature from `0.8` to `1.8`; its example score changes from `0.207` to `0.598`. |
| **00:49** | Inspect Transformer attention operands and a scaled score. |
| **00:57** | Trace a ResNet convolution's input region, kernel, and output pixel. |
| **01:05** | Read an actual Research AI response with source evidence and limitations. |

</details>

<details>
<summary><strong>Workspace controls and full screenshot</strong></summary>

**Architecture & tensors** combines the full model, tensor slices, and calculation steps in one view. Orbit, pan, zoom, fit the model, or focus on the active operands. Select a cell in 3D to inspect the same element below. **Hide 3D** gives the calculation more space; **Reference map** opens the compact dependency map.

Play, pause, seek, or change speed on the shared timeline. Opening **Source** or **Research AI** pauses playback and preserves its position.

[![Unified workspace showing the selected GNN aggregation in the 3D architecture and its linked calculation below.](.github/media/unified-workspace.webp)](.github/media/unified-workspace.webp)

</details>

## Quick start

Requires **Node.js 22.12+**, **Python 3.9+**, and network access to public GitHub repositories. Python's standard library is sufficient for parsing; PyTorch and a training environment are not required.

```bash
git clone https://github.com/hun9008/GNN_Visualization.git
cd GNN_Visualization
npm install
npm run visualize -- --repo https://github.com/enoche/MMRec --model src/models/lightgcn.py
```

The command builds the app, pins and analyzes the source, starts the local server, and opens a workspace:

```text
http://127.0.0.1:3001/v/<project-id>
```

Keep the process running while using the workspace. Press `Ctrl+C` to stop it. Saved projects remain in `.graphlab/projects/`; start the server again from the same directory to reopen their URLs. Export a project as **JSON** or **Research notes (Markdown)** from the workspace.

<details>
<summary><strong>Web import, pinned revisions, and server options</strong></summary>

For the development interface:

```bash
npm run dev
```

Open `http://127.0.0.1:5173`, enter the fields below, and click **Visualize model**. You can also choose a home-page example.

| Input | Example |
| --- | --- |
| GitHub repository | `https://github.com/enoche/MMRec` |
| Model file | `src/models/lightgcn.py` |
| Ref, optional | A branch, tag, or commit SHA |

```bash
# Pin a revision, choose a port, and skip opening the browser
npm run visualize -- --repo https://github.com/enoche/MMRec --model src/models/lightgcn.py --ref master --port 3010 --no-open

# Reopen saved workspaces using an existing build
npm start

# Show all CLI options
npm run visualize -- --help
```

If port 3001 already has an Auto Visualization server, choose **New model** there or pass another `--port`. Vite proxies development API requests to `127.0.0.1:3001`; changing that API port also requires updating `vite.config.ts`.

</details>

## Supported models

Use a repository URL and the repository-relative `.py` path. These are representative inputs, rather than a claim that every implementation in each family is fully supported.

| Model | Repository | Model file | Calculation view |
| --- | --- | --- | --- |
| **LightGCN** | [enoche/MMRec](https://github.com/enoche/MMRec) | `src/models/lightgcn.py` | Neighbor aggregation, layer combination, user–item dot product |
| **MMGCN / LATTICE** | [enoche/MMRec](https://github.com/enoche/MMRec) | `src/models/mmgcn.py` / `src/models/lattice.py` | Source structure and a labeled GNN reference where a complete numerical mapping is unavailable |
| **Transformer** | [pytorch/pytorch](https://github.com/pytorch/pytorch) | `torch/nn/modules/transformer.py` | Q/K/V projections, attention, residuals, normalization, feed-forward layers |
| **ResNet** | [pytorch/vision](https://github.com/pytorch/vision) | `torchvision/models/resnet.py` | Convolution, pooling, residual paths, classifier |

Supported official Transformer and ResNet sources use deterministic source analysis and operator rules for structure and calculation. They do not require an LLM call to generate their architecture; Research AI can still explain them when a provider is connected.

<details>
<summary><strong>Model-specific behavior</strong></summary>

- **GNN:** graph layers, normalized adjacency, neighbor contributions, and running sums share the selection and clock. Edit 3-dimensional node features, toggle edges, and choose 1–4 example layers. LightGCN combines layers including the initial embedding; the GCN reference includes self loops, a fixed displayed weight matrix, and ReLU. Models without a complete numerical mapping are labeled as reference calculations; additional branches remain available in the source structure.
- **Transformer:** source defaults determine width, head count, and depth. Self-attention and decoder cross-attention expand into operator steps. Pre-norm and post-norm follow the selected configuration; decoder memory remains a separate operand. The connected example uses 4 features and 2 heads. Source output remains `[T, N, d_model]`, without an invented vocabulary head.
- **ResNet:** supported factories select ResNet-18/34/50/101/152. The flow follows the stem, residual blocks, projection shortcuts, pooling, flattening, and classifier. The reduced image example uses a single channel and three illustrative logits; source output remains `[N, 1000]`, without an invented softmax.
- **Example values:** a numerical consumer reads its producer's result. Repeated neural blocks use separate deterministic example parameters. Dropout is an inference identity; BatchNorm uses running statistics; LayerNorm uses trailing-feature population variance. Source shapes and reduced example shapes are displayed separately. Unknown dimensions remain symbolic or unknown.

</details>

## Research AI

**The LLM connects code structure to the research question.** It can synthesize a semantic architecture from the pinned source and AST, and explain how the selected operation contributes to the model. Basic structure extraction and numerical calculations are handled by the analysis and calculation modules.

[![Actual Research AI response about LightGCN propagation, including source-line evidence, related operations, and caveats.](.github/media/research-ai.webp)](.github/media/research-ai.webp)

Try selecting a propagation operation and asking:

> How does this propagation contribute to the final recommendation score? Cite the source lines and identify missing runtime information.

Research AI receives the question, recent conversation, selected operation, architecture, AST analysis, and numbered source at the pinned commit. Its response includes **an explanation, source-line evidence, limitations, and links to related operations**. Follow a suggested operation back into the visualization or open **Source** to check the code.

A general chatbot can also explain pasted code. Here, the source revision and visual selection stay attached to the question, and the answer leads back into the same navigable calculation structure.

### Connect your provider

```bash
cp .env.example .env
```

Set the provider's model ID and credentials, then restart the server:

```dotenv
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=<your-model-id>
LLM_API_KEY=<your-api-key>
```

The provider must support OpenAI-compatible `chat/completions` and JSON response mode (`response_format: json_object`). A local Ollama endpoint can use `http://127.0.0.1:11434/v1`, an installed model ID, and an empty API key.

With a provider configured, supported non-Transformer/ResNet imports use the LLM for semantic architecture synthesis. **Reanalyze saved source** applies the current analysis configuration to an existing project's pinned source. Without a provider, the app shows a labeled **STATIC** architecture and Research AI is unavailable.

Credentials stay on the server; use `.env`, rather than browser-exposed `VITE_*` variables. LLM requests send the selected public source, analysis context, and questions to the configured provider. `/api/health` reports configuration readiness; a real request verifies the connection.

## How it works

```mermaid
flowchart LR
    I["GitHub URL & model.py"] --> S["Pin commit<br/>Collect source"]
    S --> A["Python AST<br/>No model execution"]
    A --> C["Source structure<br/>Supported operator rules"]
    A --> L["LLM<br/>Semantic architecture"]
    C --> V["Unified workspace<br/>3D · tensors · calculations"]
    L --> V
    V --> Q["Research AI<br/>Question + selected operation"]
    S --> Q
    A --> Q
    Q --> E["Explanation<br/>Code evidence · limitations"]
    E --> V
```

The LLM architecture branch is used on provider-enabled, non-Transformer/ResNet imports. The source interpreter and example engine supply the supported calculation procedures; Research AI uses the current architecture and selected operation as context.

The end-to-end flow prefers `full_sort_predict`, then `predict`, then `forward` when available. Same-file helper arguments and return values connect to their callers; intermediate `return` statements remain distinct from the final output. **Source method details** retains the individual method graphs.

## Current scope

- **Single-file static analysis.** Inputs must be public GitHub repository root URLs and UTF-8 `.py` files, at most 120 KB / 5,000 lines. Private repositories, uploads, other Git hosts, and whole-repository import resolution are not implemented.
- **Explicit analysis boundaries.** Inherited code, external helpers, runtime settings, dynamic branches, and arbitrary model construction may remain unresolved. General symbolic replay does not determine runtime iteration counts or choose conditional branches. Supported canonical programs have dedicated expansion rules.
- **Educational numerical examples.** Downloaded Python and checkpoints are never executed. The displayed examples demonstrate supported calculations; they do not establish trained-model activations, recommendation quality, or performance. A partial mapping is labeled as a reference calculation.
- **AI evidence still needs review.** The server validates response format, citation bounds, and node references. It cannot guarantee that a cited line supports an explanation. Compare the response with the source.

## Development

```bash
npm run dev        # API + Vite development server
npm test           # Parser, API, LLM validation, calculation and UI tests
npm run typecheck
npm run build      # TypeScript checks + production web build
npm start          # Serve the built app and API on 127.0.0.1:3001
```

`npm run verify:official` imports the live official Transformer and ResNet sources through the HTTP API and checks 14 model/view configurations. It checks source citations, a connected flow with one final output, source/output layouts, replay coverage, and reduced-example operand traces. It writes `tmp/official-models/verification.json`. Run against an existing server with `npm run verify:official -- --base-url http://127.0.0.1:3001`. This check does not measure trained-model inference or replace an interactive visual review.

| Path | Responsibility |
| --- | --- |
| `src/App.tsx`, `src/components/` | Import, unified 3D/tensor workspace, source drawer, Research AI |
| `src/core/` | Source flow, tensor interpretation, layouts, example calculations, shared timeline |
| `server/source.ts`, `server/python_ast.py` | Pinned source retrieval and non-executing AST analysis |
| `server/llm.ts` | Semantic architecture, Research AI requests, response validation |
| `server/app.ts`, `server/store.ts`, `server/cli.ts` | Local API, persistence, web serving, CLI |
| `.github/media/` | Curated README screenshots, animated preview, 80-second demo, English subtitles |

## Inspiration and references

- [LLM Visualization](https://bbycroft.net/llm) / [llm-viz](https://github.com/bbycroft/llm-viz) — inspiration for exploring computational structure in 3D alongside code.
- [GNN 101](https://visual-intelligence-umn.github.io/GNN-101/) / [source](https://github.com/Visual-Intelligence-UMN/GNN-101) — inspiration for linked graph, matrix, neighborhood, and calculation views.
- [MMRec](https://github.com/enoche/MMRec) — realistic GNN and multimodal recommendation source examples.
- [PyTorch](https://github.com/pytorch/pytorch) and [Torchvision](https://github.com/pytorch/vision) — official Transformer and ResNet source inputs.
- [LightGCN](https://arxiv.org/abs/2002.02126), [GCN](https://arxiv.org/abs/1609.02907), and [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — numerical reference algorithms.

The explorer and reduced-example engine are independently implemented.

## License

This project is licensed under the [MIT License](LICENSE). Copyright © 2026 Yonghun Jeong.

Third-party dependencies and imported model source retain their respective licenses.
