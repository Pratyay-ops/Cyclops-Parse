# Cyclops Parse

*Formerly `Nvidia-nemotron-Parse-3.5-finetuning`.*

Tooling to fine-tune [NVIDIA Nemotron 3.5 Parse](https://huggingface.co/nvidia/Nemotron-3.5-Parse) (0.63B) on
your own documents when your ground truth is a **section tree** (headings, body text, HTML tables), not page
layouts. It renders pages exactly as a serving endpoint does, builds page-level training targets by correcting the
base model's own output, trains with NVIDIA's [Nemotron Parse recipe](https://github.com/NVIDIA-NeMo/Nemotron/tree/main/docs/nemotron/parse)
(NeMo AutoModel SFT), and scores models document by document.

No documents, labels or weights are stored here: every script takes local paths.

The parser reads one page at a time, so a paragraph or table that crosses a page break comes back in pieces and
headings carry no level. For PDFs, a second, small **document structure model** reads all of a document's blocks at
once and rebuilds the section tree. DOCX files skip page reading altogether: a **native DOCX reader** takes text and
tables straight from the file and finds headings with a small classifier over their formatting.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "fontSize": "15px", "lineColor": "#5B6B83", "primaryTextColor": "#1F2937"}, "flowchart": {"wrappingWidth": 290, "htmlLabels": true}}}%%
flowchart LR
    A["📄 Document"]:::io
    subgraph DOCXP["DOCX · read from the file · CPU"]
        direction TB
        K["Native reader<br/>paragraphs · tables · formatting<br/>in body order"]:::step
        L["<b>Heading classifier</b><br/>gradient-boosted trees<br/>73 formatting cues"]:::new
        M["Depth rules<br/>numbering · outline level<br/>look-alike headings"]:::step
        K --> L --> M
    end
    subgraph PAGE["PDF · page reading · one page at a time · GPU"]
        direction TB
        B["Render page<br/>fit to 1664×2048"]:::step
        C["<b>Nemotron 3.5 Parse</b><br/>630.8M params · vLLM · BF16"]:::model
        D["DFlash2 drafter<br/>89.3M · 32 draft tokens"]:::aux
        G["Repetition guard<br/>vLLM logits processor"]:::new
        B --> C
        D -. "speculative decoding" .-> C
        G -. "closes looping blocks" .-> C
    end
    subgraph DOC["PDF · document structure · whole document at once"]
        direction TB
        E["Blocks<br/>class · box · text · page"]:::step
        F["<b>Structure model × 3</b><br/>seed ensemble · 0.54M params each<br/>+ frozen encoder 117.7M"]:::new
        H["role · merge · parent<br/>per block"]:::step
        I["Assembly<br/>open-section stack · numbers out of headings<br/>chart data dropped"]:::step
        E --> F --> H --> I
    end
    J["🌳 Section tree JSON<br/>nested headings · joined paragraphs<br/>merged tables · no running headers"]:::io
    A -- "DOCX" --> K
    A -- "PDF" --> B
    C --> E
    M --> J
    I --> J
    classDef io fill:#F3F4F6,stroke:#6B7280,stroke-width:1.5px,color:#111827
    classDef step fill:#FFFFFF,stroke:#9CA3AF,stroke-width:1px,color:#1F2937
    classDef model fill:#DBEAFE,stroke:#1D4ED8,stroke-width:2px,color:#1E3A8A
    classDef aux fill:#E0E7FF,stroke:#6366F1,stroke-width:1px,color:#312E81
    classDef new fill:#DCFCE7,stroke:#15803D,stroke-width:2px,color:#14532D
    style DOCXP fill:#FFFBEB,stroke:#FCD34D
    style PAGE fill:#F8FAFC,stroke:#CBD5E1
    style DOC fill:#F0FDF4,stroke:#86EFAC
```

*Rendered: [docs/diagrams/pipeline.svg](docs/diagrams/pipeline.svg)*

## Using the released pipeline

The release, **Cyclops Parse**, is published separately on the Hugging Face Hub: one `model.safetensors` holding the
fine-tuned page parser (NVIDIA Nemotron 3.5 Parse, fine-tuned), the document structure models, their sentence
encoder and the DOCX heading classifiers, with a model card and results.

`parse_finetune.document` is the launcher: give it PDF and DOCX files and it writes one section tree per file. It
does the document-level work around the model: page rendering, calling the parser, the structure ensemble and
assembly for PDFs, and the native reader for DOCX files.

```bash
uv sync --extra structure --extra docx
hf download <owner>/<release repo> --local-dir ./release
export PARSE_WEIGHTS=./release                       # or the repo id itself

# DOCX only: no GPU, no parser server
uv run parse-document a.docx b.docx --out-dir trees/ --docx-cue off

# PDF (and DOCX with the page cue): serve the release's parser once (repetition guard on, under the watchdog)
export WORK=/path/to/work VLLM_IMAGE=<vllm image with Nemotron Parse support>
uv run --extra structure python -m parse_finetune.package serving ./release --out ./release-parser
REP_GUARD=1 scripts/serve_vllm.sh ./release-parser parse 8201
uv run parse-document report.pdf protocol.docx --out-dir trees/ --url http://127.0.0.1:8201
```

PDF pages are sent to the server 8 at a time (`--concurrency`). DOCX files are read natively; with `--docx-cue auto`
(the default) a DOCX file is also rendered with LibreOffice and read like a PDF when the release holds the cue
classifier and `soffice` is installed, and the headings that route finds become a cue for the DOCX classifier (if
that route fails, the file is read without the cue). A file that fails is reported and the rest go on; the exit
code is 1 if any file failed. In the older release layout the DOCX classifier is a Python pickle, which runs
code when loaded: point `--weights` only at a release you trust. The single-file layout below has no pickle.

### Single-file release

`parse_finetune.package` puts the whole model in one `model.safetensors`: the parser's tensors under their own names,
the structure models (`docstruct.seed<i>.*`), their sentence encoder (`docstruct.encoder.*`) and the DOCX classifier's
gradient-boosted trees as flat arrays (`docx.head.*`, `docx.depth.*`; optionally a second classifier trained with the
page-route heading cue, `docxcue.*`), with the parser's config, tokenizer, code and licence files beside it. `check` reads every part back and compares it with its source; the trees give
scikit-learn's own probabilities.

```bash
uv run --extra structure --extra docx python -m parse_finetune.package pack --parser ./parser \
    --docstruct docstruct.pt docstruct_seed2.pt docstruct_seed3.pt --encoder ./encoder --docx docx_reader.pkl \
    --docx-cue docx_reader_cue.pkl --drafter ./parser/dflash2 --out ./release
uv run --extra structure --extra docx python -m parse_finetune.package check ./release --parser ./parser \
    --docstruct docstruct.pt docstruct_seed2.pt docstruct_seed3.pt --encoder ./encoder --docx docx_reader.pkl \
    --docx-cue docx_reader_cue.pkl

# vLLM's Nemotron Parse loader refuses tensors it does not know, so serve a parser-only copy of the file
uv run --extra structure python -m parse_finetune.package serving ./release --out ./release-parser
REP_GUARD=1 scripts/serve_vllm.sh ./release-parser parse 8201
uv run parse-document report.pdf protocol.docx --out-dir trees/ --weights ./release
```

The launcher reads the DOCX classifier from the file directly and unpacks the structure models once into
`$PARSE_CACHE` (default `~/.cache/parse-document`); the parser's post-processing code comes from the release folder.
On the test documents the single file gives the same section trees as the separate files.

<details>
<summary>The same steps one by one (for batch runs over a work folder)</summary>

```bash
hf download nvidia/Nemotron-3.5-Parse --revision b2df0e5fcedd292f502e92255d5d3db5b8070685 --local-dir ./parse35
hf download <owner>/<release repo> --local-dir ./release
export WORK=/path/to/work VLLM_IMAGE=<vllm image with Nemotron Parse support>

# DOCX: read the file itself (CPU only; the `docx` extra adds python-docx and scikit-learn)
uv run --extra docx python -m parse_finetune.docx_reader read --model ./release/docx/docx_reader.pkl \
    --docx a.docx b.docx --out-dir trees/

# PDF: 1. serve the parser with the repetition guard (vllm_ext/rep_guard.py) under the watchdog
REP_GUARD=1 scripts/serve_vllm.sh ./parse35 parse 8201
# 2. pages -> raw block strings (pages.jsonl rows: {split, doc_id, page, image}, images relative to WORK/data)
uv run python -m parse_finetune.predict --work $WORK --url http://127.0.0.1:8201 --pages pages.jsonl \
    --splits <split> --out preds.jsonl
docker stop parse
# 3. blocks -> one section tree per document, with the three-seed ensemble (the `structure` extra adds torch
#    and transformers)
uv run python -m parse_finetune.docstruct blocks --model-dir ./parse35 --preds preds.jsonl --out blocks.jsonl
uv run --extra structure python -m parse_finetune.docstruct_model embed --blocks blocks.jsonl \
    --encoder ./release/docstruct/encoder --out emb.npz
uv run --extra structure python -m parse_finetune.docstruct_model predict --blocks blocks.jsonl --emb emb.npz \
    --model ./release/docstruct/docstruct.pt ./release/docstruct/docstruct_seed2.pt \
            ./release/docstruct/docstruct_seed3.pt --out pred.jsonl
uv run python -m parse_finetune.docstruct assemble --blocks blocks.jsonl --pred pred.jsonl --out-dir trees/
```

</details>

Each `trees/<doc>.json` is `{"section_objects": [{"heading", "content", "tables": [{"html_content"}], "children"}]}`,
the same shape as the ground truth, so `evaluate.py` and `docstruct.py score` read it directly. The parser answers
OpenAI-compatible chat requests with the default prompt
`</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>`; serve it without `REP_GUARD=1`
for plain vLLM behaviour.

## What it fixes

The base model emits one block per page element: `<x_..><y_..>content<x_..><y_..><class_..>`. On long structured
documents (protocols, procedures, consent forms) its typical errors are labelling decisions on a single page:

| Error | How the training targets correct it |
|---|---|
| Running headers and footers come back as body text | Blocks repeated in the top/bottom zones across pages, absent from the ground-truth body, become `Page-header` / `Page-footer` |
| Headings are missed, or body lines are tagged as headings | Blocks matching a ground-truth heading become `Section-header`; headings the ground truth holds as body text become `Text` |
| Table content differs from the ground truth, or a table is read as text | Table blocks take the ground-truth rows printed on that page, checked against the page's PDF text layer so no row the page does not print is taught, in the model's own markup (`\textless{}`, `<sup>`, `**bold**`, `\mbox{}` for empty cells); runs of text blocks made of one table's cells become a `Table` |
| Text is read as a table (key-value forms, lists laid out in columns) | A `Table` block whose cells the ground truth holds as body text becomes one `Text` block, a line per row (one block per row taught the model to break real tables into runs of short blocks) |

Everything else keeps the base model's own text, boxes and reading order ("change only what is wrong"), which keeps
the targets close to the model's own distribution.

## Pinned versions

| Component | Version |
|---|---|
| Base model | `nvidia/Nemotron-3.5-Parse`; weights identical at revisions `62cb1e4b` (recipe pin), `b2df0e5f`, `c06ae3d0` |
| Recipe | `NVIDIA-NeMo/Nemotron` at `7d366d8be421f07cf68046e2c17364d9b2a82af6` (SFT: NeMo AutoModel 0.7.0) |
| Serving | a vLLM image with native Nemotron Parse and DFlash2 support |
| Python | 3.12, managed with [uv](https://docs.astral.sh/uv/) ≥ 0.12.12 |

## Layout

```
parse_finetune/
  document.py     the launcher: PDF/DOCX files in, one section tree each out (`parse-document`)
  package.py      the single-file release: pack, check, and the parser-only folder vLLM serves
  pages.py        render DOCX/PDF to page images (fit to 1664x2048, like the endpoint) and read the text layer
  predict.py      run a served model over pages and keep its raw output (resumable)
  blocks.py       parse raw output into blocks and write blocks back as a target
  groundtruth.py  read section-tree ground truth
  tablefmt.py     HTML tables <-> grids <-> the model's LaTeX
  labels.py       build page targets (label v0) from base output + ground truth
  splits.py       write the recipe's train/monitor/test manifests
  evaluate.py     score readers against the ground truth, per document, with bootstrap intervals
  export.py       turn an SFT checkpoint into a folder vLLM serves like the base snapshot
  nvidia.py       load NVIDIA's post-processing code and coordinate tokens from the model snapshot
  replay.py       stream pages from NVIDIA's open Parse training data and mix them into a recipe dataset
  forgetting.py   score models on held-out NVIDIA pages against the base model (forgetting gate)
  speed.py        DFlash2 draft acceptance and page throughput of one prediction run
  docstruct.py    document blocks, labels from section-tree ground truth, tree assembly, hierarchy metric
  docstruct_model.py  the document structure model (train / predict, ensembles) and a rule baseline
  docx_reader.py  native DOCX reading: paragraphs, tables, learned heading detection, depth rules
  fontcues.py     font size, bold and italic per block from a PDF's text layer (optional structure-model input)
vllm_ext/
  rep_guard.py    vLLM logits processor that closes a block when its text starts to loop
scripts/
  gpu_watchdog.py       stop or pause guarded jobs before memory runs out or the GPU overheats
  serve_vllm.sh         serve a model folder with vLLM in Docker, under the watchdog (REP_GUARD=1 adds the guard)
  publish_dataset.sh    record a dataset folder's identity with the recipe
  run_sft.sh            run the recipe's SFT stage under the watchdog
  eval_checkpoint.sh    export, serve, predict and score one checkpoint against the base model
  follow_checkpoints.sh copy checkpoints from training nodes and score each one as it lands
tests/
```

## Dataset format

A dataset folder with a `manifest.csv` (columns `split`, `doc_name`, `folder`, `source_ext`, `file_source`,
`file_ground_truth`, optionally `client_group`, `file_rendered_pdf` and a `file_*_output` column with a reference
reader's section tree) and, per document, the source file and a ground-truth JSON:

```json
{"section_objects": [{"section_id": "...", "heading": "...", "content": "plain text",
  "tables": [{"html_content": "<table>...</table>"}], "children": [ ... ]}]}
```

## Setup

```bash
uv sync --extra dev                                 # this repository
git clone https://github.com/NVIDIA-NeMo/Nemotron.git && cd Nemotron
git checkout 7d366d8be421f07cf68046e2c17364d9b2a82af6
uv sync --locked --python 3.12 && source .venv/bin/activate
uv sync --locked --project src/nemotron/recipes/parse/stage1_sft
nemotron parse sft --dry-run
```

Keep the work folder, the recipe checkout and the model snapshot outside this repository.

## Pipeline

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "fontSize": "15px", "lineColor": "#5B6B83"}, "flowchart": {"wrappingWidth": 290, "htmlLabels": true}}}%%
flowchart LR
    DS["209 documents<br/>section-tree ground truth<br/>train 50 · val 79 · test 80"]:::data
    RN["Render pages<br/>+ PDF text layer"]:::step
    NP["Nemotron 3.5 Parse<br/>page predictions"]:::model
    AL["Align blocks ↔ tree<br/>headings · paragraphs<br/>tables · parents"]:::step
    LB["Block labels<br/>role · merge · parent"]:::data
    TR["Train structure model<br/>5-fold CV · 30 epochs<br/>&lt; 1 min per fold"]:::train
    OR["Oracle assembly<br/>= ceiling"]:::step
    EV["Score per document<br/>text · words · headings<br/>tables · hierarchy"]:::eval
    subgraph GATES["Release gates"]
        direction TB
        G1["Forgetting<br/>200 held-out NVIDIA pages"]:::gate
        G2["Speed<br/>back-to-back throughput"]:::gate
        G3["Single test run<br/>80 untouched documents"]:::gate
    end
    DS --> RN --> NP --> AL --> LB --> TR --> EV
    AL --> OR --> EV
    EV --> GATES
    classDef data fill:#F3F4F6,stroke:#6B7280,color:#111827
    classDef step fill:#FFFFFF,stroke:#9CA3AF,color:#1F2937
    classDef model fill:#DBEAFE,stroke:#1D4ED8,stroke-width:2px,color:#1E3A8A
    classDef train fill:#DCFCE7,stroke:#15803D,stroke-width:2px,color:#14532D
    classDef eval fill:#FEF3C7,stroke:#B45309,stroke-width:1.5px,color:#78350F
    classDef gate fill:#FCE7F3,stroke:#BE185D,color:#831843
    style GATES fill:#FDF2F8,stroke:#F9A8D4
```

*Rendered: [docs/diagrams/workflow.svg](docs/diagrams/workflow.svg)*

```bash
export DATASET=/path/to/dataset WORK=/path/to/work NEMOTRON=/path/to/Nemotron
export MODEL=/path/to/hf/hub/models--nvidia--Nemotron-3.5-Parse/snapshots/<rev>
export VLLM_IMAGE=<vllm image with Nemotron Parse support>

# 1. render pages and text layers
uv run python -m parse_finetune.pages --dataset $DATASET --work $WORK
# 2. base predictions (server under the watchdog), then stop the server
scripts/serve_vllm.sh $MODEL parse-ft-base 8201
uv run python -m parse_finetune.predict --work $WORK --url http://127.0.0.1:8201 --out $WORK/preds/base.jsonl
# 3. baseline scores
uv run python -m parse_finetune.evaluate --dataset $DATASET --work $WORK --model-dir $MODEL \
    --preds base=$WORK/preds/base.jsonl --splits validation,test --out $WORK/eval/E0
# 4. training targets and the recipe's dataset folder
uv run python -m parse_finetune.labels --dataset $DATASET --work $WORK --model-dir $MODEL \
    --preds $WORK/preds/base.jsonl --out $WORK/data/labels_v0
uv run python -m parse_finetune.splits --dataset $DATASET --work $WORK \
    --labels $WORK/data/labels_v0/targets.jsonl --out $WORK/data/recipe/v0
scripts/publish_dataset.sh $WORK/data/recipe/v0
# 5. optional: replay pages from NVIDIA's open data (training pool, and a held-out pool from other shards)
uv run python -m parse_finetune.replay fetch --model $MODEL --out $WORK/data/replay_train \
    --take nvidia/Synthetic-Tables-V1:data/tables/tables-tables-00000.tar:50 ...
uv run python -m parse_finetune.replay fetch --model $MODEL --out $WORK/data/replay_heldout \
    --take nvidia/Synthetic-Tables-V1:data/tables/tables-tables-01800.tar:50 ...
uv run python -m parse_finetune.forgetting pages --replay $WORK/data/replay_heldout --work $WORK \
    --out $WORK/data/replay_heldout/pages.jsonl
uv run python -m parse_finetune.replay mix --base $WORK/data/recipe/v0 --replay $WORK/data/replay_train \
    --out $WORK/data/recipe/v0_replay --real-repeat 3 --replay-fraction 0.3 --max-char-run 29
scripts/publish_dataset.sh $WORK/data/recipe/v0_replay
# 6. SFT (see the recipe docs for overrides)
MODEL=$MODEL scripts/run_sft.sh $WORK/data/recipe/v0_replay $WORK/runs/E1 \
    training.step_scheduler.global_batch_size=8 training.step_scheduler.local_batch_size=2 \
    training.dataloader.collate_fn.max_length=6144 training.validation_dataloader.collate_fn.max_length=6144 \
    "training.freeze_config.freeze_modules=[{path: encoder.model_encoder}]"
# 7. score checkpoints as they land (another node or this one), with the forgetting and speed records
HELDOUT=$WORK/data/replay_heldout scripts/eval_checkpoint.sh $WORK/runs/E1/checkpoints/epoch_0_step_99 E1_s99
```

Notes:
- **Prompt.** Targets and predictions use `</s><s><predict_bbox><predict_classes><output_markdown><predict_no_text_in_pic>`,
  the default of an Azure-Document-Intelligence-style endpoint. Train with the prompt your endpoint sends.
- **Sequence length.** A fitted US-letter page costs 3,201 visual tokens, so the recipe's default `max_length` of
  4,096 is too short for dense pages (its collator raises an error rather than skipping them). Use 6,144.
- **Freezing the vision backbone.** AutoModel's `freeze_vision_tower` does not match this model's module names.
  Use `"training.freeze_config.freeze_modules=[{path: encoder.model_encoder}]"` to freeze the RADIO backbone and
  keep the adapter and decoder trainable (197M of 631M parameters train).
- **Long runs.** Start `run_sft.sh` with `setsid nohup ... > run.log 2>&1 &`. The watchdog stops its job when it is
  signalled, so a run started from a terminal or agent session ends when that session closes.
- **Parallel runs.** The recipe CLI passes its config to the worker through a job folder named to the second, so
  two launches in the same second would share one config. `run_sft.sh` holds a lock until its job folder exists,
  so parallel launches are safe through it.
- **Python headers.** Triton compiles a small C extension on the first training step. Without the system's
  `python3-dev`, `run_sft.sh` uses the headers of a uv-managed CPython (`uv python install 3.12`).
- **Pages without corrections.** A page whose label equals the base model's output is the model's own greedy
  output. Training on many of them sharpens the model toward its own modes; `splits.py --changed-only` keeps only
  corrected pages.
- **Repetition loops.** Fine-tuned checkpoints loop on a few pages where the base model is already close to looping
  (token-level repetition until the 9,000-token limit), even with DFlash2 off. `REP_GUARD=1` in `serve_vllm.sh`
  loads `vllm_ext/rep_guard.py`, which applies the rule of NVIDIA's RepetitionStopProcessor through this vLLM's
  V2 logits-processor interface: after more than `REP_GUARD_MAX` (30) copies of a 1-5-token n-gram, the next token
  must be a coordinate, so the block closes. Score the base model with the same setting when comparing.
- **Serving speed.** The DFlash2 drafter reads the target's hidden states and shares its embeddings, so it accepts
  fewer draft tokens from a fine-tuned decoder. `speed.py` records acceptance and throughput for every evaluation;
  compare runs back to back on the same node, since throughput drifts with what else the node is doing.
- **One vLLM server per GPU.** At `GPU_MEMORY_UTILIZATION=0.10` on unified memory, a second server sees negative KV
  cache space and fails to start; evaluate checkpoints one after another.

## Document structure model

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "fontSize": "15px", "lineColor": "#5B6B83"}, "flowchart": {"wrappingWidth": 290, "htmlLabels": true}}}%%
flowchart TB
    subgraph IN["Per-block inputs · every block of the document"]
        direction LR
        x1["Class<br/>embedding · 16-d"]:::inp
        x2["Layout<br/>box · page position · edge zone"]:::inp
        x3["Cues<br/>numbering depth/kind · bold · case<br/>punctuation · length · table width"]:::inp
        x4["Text<br/>MiniLM-L12 · 384-d · frozen"]:::inp
    end
    P["Projection → 128-d"]:::layer
    BE["<b>Block encoder</b><br/>2-layer transformer · 4 heads<br/>windows of 1,024 blocks"]:::enc
    R["<b>Role head</b><br/>drop · heading · body · table"]:::head
    MH["<b>Merge head</b><br/>[h<sub>i</sub> ; h<sub>prev kept</sub>] + 16 pair cues<br/>page break · position · sentence end<br/>indent · column count · repeated header"]:::head
    HE["<b>Heading encoder</b><br/>1-layer transformer<br/>over the document's headings"]:::enc
    PP["<b>Parent pointer</b><br/>bilinear q·k + MLP(12 pair cues) vs root<br/>numbering prefix · depth · font size · indent · bold"]:::head
    AS["Stack-constrained assembly<br/>→ section tree in page order"]:::out
    x1 & x2 & x3 & x4 --> P --> BE
    BE --> R
    BE --> MH
    BE -- "heading blocks" --> HE --> PP
    R & MH & PP --> AS
    classDef inp fill:#FFFFFF,stroke:#9CA3AF,color:#1F2937
    classDef layer fill:#F3F4F6,stroke:#6B7280,color:#111827
    classDef enc fill:#DBEAFE,stroke:#1D4ED8,stroke-width:2px,color:#1E3A8A
    classDef head fill:#FEF3C7,stroke:#B45309,stroke-width:1.5px,color:#78350F
    classDef out fill:#DCFCE7,stroke:#15803D,stroke-width:2px,color:#14532D
    style IN fill:#F8FAFC,stroke:#CBD5E1
```

*Rendered: [docs/diagrams/structure_model.svg](docs/diagrams/structure_model.svg)*

Labels come from aligning each document's blocks to its ground-truth section tree: headings by fuzzy match of their
numbering-free text (in document order, so a table of contents does not capture them), body blocks to the paragraph
that contains them (two consecutive blocks inside one paragraph are a split), tables by shared cells, and the
parent of each heading from the tree. `docstruct.py score` without `--pred` assembles documents from these labels,
which gives the ceiling a perfect model would reach on top of the parser's blocks.

The model (0.5M parameters, trains in under a minute on one GPU) has two levels: a transformer over all blocks
(layout, class, numbering, text cues and a frozen multilingual sentence embedding) predicts each block's role and
whether it continues the previous kept block, using explicit pair cues (page break, bottom/top position, sentence
end, lowercase start, indent, column count, repeated header row); a second transformer over the headings scores
each earlier heading as parent with numbering-prefix, depth, font-size, indent and bold cues. Assembly only lets a
heading attach to a section that is still open, so the tree's reading order equals the page order.

Three details matter as much as the model:
- **Ensemble.** The release averages the role, merge and parent probabilities of three models trained with
  different seeds (`predict --model a.pt b.pt c.pt`). Seed-to-seed spread is about ±1 heading point; the average
  beats every single seed (PDF headings +1.4, hierarchy +1.8 points in cross-validation).
- **Output conventions.** Assembly writes a heading without its number (`8.3.1 Physical Examinations` becomes
  `Physical Examinations`, as section trees keep the number apart), and a chart keeps only its title, notes and
  callout labels, not the data series the parser transcribes. Together with the next point these raised body-text
  similarity by 4 points.
- **Running headers.** Text repeated on at least 30% of pages is dropped only when it sits in the top or bottom 12%
  of the page; a field repeated in the body of a form is content.

`fontcues.py` adds font size, bold and italic shares per block from the PDF text layer, and `train --font` uses
them. They separate headings from body text well (83% of heading blocks are mostly bold against 15% of body
blocks) but did not improve heading decisions, which follow labelling conventions more than visual prominence
(PDF headings 0.79 with font cues against 0.84 without), so the release does not use them.

```bash
uv run python -m parse_finetune.docstruct blocks --dataset $DATASET --work $WORK --model-dir $MODEL \
    --preds $WORK/preds/base.jsonl --out $WORK/docstruct/blocks.jsonl
uv run python -m parse_finetune.docstruct score --dataset $DATASET --blocks $WORK/docstruct/blocks.jsonl   # ceiling
uv run --extra structure python -m parse_finetune.docstruct_model embed --blocks $WORK/docstruct/blocks.jsonl \
    --encoder <sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 folder> --out $WORK/docstruct/emb.npz
uv run --extra structure python -m parse_finetune.docstruct_model train --blocks $WORK/docstruct/blocks.jsonl \
    --emb $WORK/docstruct/emb.npz --train-docs train_docs.txt --epochs 30 --seed 2 --out $WORK/docstruct/docstruct_seed2.pt
```

## DOCX reader

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "Helvetica, Arial, sans-serif", "fontSize": "15px", "lineColor": "#5B6B83"}, "flowchart": {"wrappingWidth": 640, "htmlLabels": true}}}%%
flowchart TB
    A["DOCX body, in order<br/>paragraphs and tables"]:::io
    S["Skip empty and table-of-contents paragraphs<br/>running headers and footers are not in the body"]:::step
    CUES["<b>73 cues per paragraph</b> · its own, the previous and the next paragraph's<br/><b>Style</b> heading style · outline level · list style<br/><b>Font</b> bold · italic · underline · size vs body · size rank · capitals<br/><b>Layout</b> centred · keep-with-next · page break before · space before<br/><b>Numbering</b> typed '1.2.3' depth · Word list level<br/><b>Text</b> length · words · end punctuation · lowercase start · position"]:::inp
    HC["<b>Heading classifier</b><br/>HistGradientBoosting · 300 trees<br/>independently labelled documents weighted ×3"]:::model
    subgraph DEPTH["Depth of each heading · first rule that applies"]
        direction LR
        d1["1 · typed number<br/>'8.3.1' → depth 2"]:::rule
        d2["2 · Word list level"]:::rule
        d3["3 · outline level<br/>(Heading n style)"]:::rule
        d4["4 · font-size rank"]:::rule
        d5["5 · same depth as an earlier<br/>heading that looks the same<br/>else one below the current one"]:::rule
        d1 --> d2 --> d3 --> d4 --> d5
    end
    T["Section tree<br/>heading numbers kept out of the heading text<br/>tables as HTML in their section"]:::io
    A --> S --> CUES --> HC --> DEPTH --> T
    classDef io fill:#F3F4F6,stroke:#6B7280,stroke-width:1.5px,color:#111827
    classDef step fill:#FFFFFF,stroke:#9CA3AF,color:#1F2937
    classDef inp fill:#FFFFFF,stroke:#9CA3AF,color:#1F2937
    classDef model fill:#DCFCE7,stroke:#15803D,stroke-width:2px,color:#14532D
    classDef rule fill:#FEF3C7,stroke:#B45309,stroke-width:1.2px,color:#78350F
    style DEPTH fill:#FFFBEB,stroke:#FCD34D
```

*Rendered: [docs/diagrams/docx_reader.svg](docs/diagrams/docx_reader.svg)*

A DOCX file already holds its text, tables and formatting exactly, so `docx_reader.py` reads the body in order with
python-docx instead of rendering pages: no running headers or footers, no page breaks inside paragraphs or tables,
no recognition errors. Only about half of real headings use Word heading styles, so a gradient-boosted classifier
decides which paragraphs are headings from 73 formatting cues (the paragraph's own and its neighbours'). Depth comes
from rules, in order: typed numbering, Word's list level, the outline level of the style, the font-size rank, and
otherwise the level of the first earlier heading that looks the same. Numbering comes before the style because
excerpted documents often style every heading "Heading 1" while their numbering keeps the levels; the look-alike
rule keeps unnumbered sibling headings at one level instead of nesting each under the previous one. A learned depth
classifier placed headings worse in cross-validation and is not used.

Training labels come from aligning paragraphs to the ground-truth tree (table-of-contents lines are never labels).
`--prefer` weights documents whose labels follow the target convention (here the independently labelled ones) ×3.

**Page-route heading cue.** The same file rendered to PDF and read by the parser and the structure model finds
headings by how they look on the page. A paragraph whose text matches one of those headings (fuzzy ratio ≥ 85,
numbering removed) gets one more cue, and a second classifier is trained with it. Its training cues must come from
structure models that never saw the document (here a three-way split of the training documents), or the classifier
learns to trust the cue more than it deserves. In nested cross-validation on the 19 independently labelled DOCX
documents the cue adds 0.8 heading points (95% interval +0.2 to +1.5) and 2.9 hierarchy points (interval includes
zero). Taking the page route's headings outright instead was worse (hierarchy −2.6 to −4.5).

```bash
uv run --extra docx python -m parse_finetune.docx_reader train --dataset $DATASET --docs train_docs.txt \
    --prefer independent_docs.txt --out docx_reader.pkl
uv run --extra docx python -m parse_finetune.docx_reader train --dataset $DATASET --docs train_docs.txt \
    --prefer independent_docs.txt --visual blocks.jsonl --visual-pred out_of_sample_pred.jsonl --out docx_reader_cue.pkl
uv run --extra docx python -m parse_finetune.docx_reader score --dataset $DATASET --model docx_reader.pkl \
    --docs heldout_docs.txt --rows rows.json
```

## Results

From one run of this tooling on 209 English protocols, procedures, consent forms and process documents (50 with
independently produced section-tree ground truth, 159 with approved ground truth from an incumbent pipeline; split
train 50 / validation 79 / test 80). Scores are means over documents; Hierarchy is the F1 of headings that also sit
under the right parent heading. "Reference" is the incumbent pipeline. No step of this pipeline uses an LLM.

**Independent ground truth, 50 documents, cross-validated** (each document scored by models trained without it;
this is the only set that measures accuracy rather than agreement with the incumbent). A document with nothing to
score for a metric (no body text, no headings, no tables) is left out of that metric's mean.

| | Text | Word F1 | Heading | Table | Hierarchy |
|---|---|---|---|---|---|
| Nemotron 3.5 Parse, flat page output | 0.870 | 0.913 | 0.830 | 0.661 | 0.480 |
| Previous release (unchanged parser + DOCX reader + structure ensemble) | 0.928 | 0.961 | 0.858 | 0.657 | 0.682 |
| **Cyclops Parse** (fine-tuned parser + retrained structure ensemble + DOCX reader with page cue) | **0.930** | **0.961** | **0.862** | **0.664** | **0.689** |
| Reference | 0.932 | 0.956 | 0.929 | 0.685 | 0.760 |
| Cyclops − previous, 95% bootstrap interval | +0.002 [−0.003, +0.007] | +0.000 [−0.002, +0.003] | +0.004 [−0.019, +0.027] | **+0.007 [+0.002, +0.016]** | +0.007 [−0.019, +0.035] |
| Cyclops − reference | −0.003 [−0.031, +0.042] | +0.005 [−0.017, +0.043] | −0.067 [−0.102, −0.037] | −0.021 [−0.048, +0.002] | −0.071 [−0.157, +0.018] |

| By source type (Cyclops) | Text | Word F1 | Heading | Table | Hierarchy |
|---|---|---|---|---|---|
| DOCX (19), DOCX reader with page cue | 0.919 | 0.957 | 0.874 | 0.804 | 0.739 |
| DOCX (19), reference | 0.901 | 0.928 | 0.942 | 0.816 | 0.879 |
| PDF (31), fine-tuned parser + structure ensemble | 0.937 | 0.963 | 0.854 | 0.567 | 0.657 |
| PDF (31), reference | 0.952 | 0.973 | 0.920 | 0.593 | 0.685 |

**Test set, 80 documents** (ground truth is the incumbent's approved output, so these scores measure agreement with
it; this is the test set's third run and nothing was tuned on it)

| | Text | Word F1 | Heading | Table | Hierarchy |
|---|---|---|---|---|---|
| Previous release | 0.957 | 0.975 | 0.886 | 0.957 | 0.766 |
| **Cyclops Parse** | **0.961** | **0.977** | 0.882 | **0.960** | 0.760 |
| Reference | 0.991 | 0.995 | 0.989 | 0.997 | 0.945 |
| Cyclops − previous, 95% interval | **+0.004 [+0.000, +0.008]** | **+0.002 [+0.000, +0.004]** | −0.004 [−0.022, +0.010] | +0.003 [−0.007, +0.016] | −0.006 [−0.025, +0.009] |

**Forgetting**: on 200 held-out pages of NVIDIA's own training data the fine-tuned parser stays within 1 point of the
base model on every score (text −0.3, words −0.2, table cells −0.7, layout −0.9) and no page hits the token limit.

What we learned:
- **Reading DOCX natively beats page parsing** and, on independently labelled documents, beats the reference on
  body text (+1.8 points) and words (+2.9). The page-route heading cue adds 0.8 heading points on DOCX files.
- **Against the reference** on the independent set, Cyclops ties on text and words and trails on headings (−6.7
  points), tables (−2.1) and hierarchy (−7.1, interval includes zero). Most of the heading gap is labelling
  convention: some documents mark a short "Label:" line, a bold run-in phrase or a cover-page label as a heading
  and others do not (only 21–29% of short lines ending in a colon are ground-truth headings), which formatting
  alone cannot predict. With perfect structure decisions on the parser's blocks PDF headings would reach 0.959.
- **The parser's training targets decided whether fine-tuning helped.** Early runs lost table accuracy because a
  table target kept every ground-truth row between the first and last match on a page, so 17% of table targets held
  rows the page did not print and the model learned to invent table text. Checking rows against the PDF text layer
  fixed that. Converting tables the ground truth holds as body text into one text block per row then taught the
  model to break real tables into runs of short blocks; one block per converted table fixed that.
- **Weight-space interpolation keeps the gain without forgetting.** Each full fine-tune failed the 1-point
  forgetting gate on NVIDIA's held-out pages and looped on a few pages; 70% of the way from the base weights passes
  it and keeps most of the table gain.
- **The structure ensemble's seed-to-seed spread (1–2 heading points) is as large as the parser's effect on
  headings**: averaged over three ensembles each, the fine-tuned parser raises PDF headings by 2.7 points (every
  fine-tuned ensemble above every unchanged one, per-document interval −1.0 to +7.9) and PDF table cells by 1.2
  (+0.3 to +2.6). The previous release's ensemble was the best of several tried on these documents, so against it
  the heading gain shrinks to +0.4.
- **Output conventions moved text scores more than any model change**: moving numbers out of headings, dropping
  chart data series and keeping repeated form fields raised text similarity from 0.876 to 0.916.
- **The repetition guard** removes token-level loops for base and fine-tuned models at no throughput cost; loops of
  longer phrases (7 tokens and more) can still slip past its 1–5-token window.

## Release gates

| Gate | Measured by |
|---|---|
| Accuracy | `evaluate.py` on held-out documents, paired per document against the base model and the incumbent |
| Forgetting | `forgetting.py` on held-out NVIDIA pages: no metric more than 1 point below the base model |
| Output health | pages that hit the token limit, no more than the base model |
| Speed | `speed.py`: draft acceptance and pages/s on the same pages as the base model |

## GPU watchdog

On unified-memory machines (GB10 / DGX Spark class) GPU allocations come out of system RAM, and running out can
hang the machine. `scripts/gpu_watchdog.py` (stdlib only) guards a command it launches, existing process groups,
or Docker containers. It never touches other processes.

- Below `--warn-below-gib` (20) of available memory it logs a warning.
- Below `--kill-below-gib` (12) it stops the guarded jobs: SIGTERM, then SIGKILL, or `docker stop` for containers.
- At `--pause-at-c` (85 °C) it pauses them until the GPU cools to `--resume-at-c` (78 °C). MSI's guidance for
  the EdgeXpert (GB10) is 67–78 °C under sustained load and at most 85 °C sustained before thermal throttling.
  The GB10 exposes no power limit, so pausing is the only control. While paused, the watchdog re-sends the pause
  every interval, so another guard on the same job cannot resume it early.
- `--require-gib` refuses to start a job that would not fit.

`serve_vllm.sh` and `run_sft.sh` always run under it.

## Licence

Apache-2.0 (see [LICENSE](LICENSE)). Third-party components and their licences are listed in [NOTICE](NOTICE).