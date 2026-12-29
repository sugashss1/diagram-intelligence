# diagram-intelligence

Recover a circuit graph from engineering circuit diagrams using YOLO component detection,  wire detection, optional vision-language model (VLM) review, and visual question answering (VQA).

## Prerequisites

- [uv](https://docs.astral.sh/uv/) for dependency management and running scripts
- YOLO component-detection weights (default: `best.pt`)
- Gemini API key stored in a `.env` file as `gemini_api` (required for VLM review and `--question` VQA):

```dotenv
gemini_api="your-api-key"
```

## Installation

```bash
git clone [https://github.com/sugashss1/diagram-intelligence.git](https://github.com/sugashss1/diagram-intelligence.git)
cd diagram-intelligence
uv sync
```

## Quick Start

Run with the default sample circuit (`test/full-adder-circuit.png`) and weights (`best.pt`):

```bash
uv run main.py
```

Run on a custom diagram and write artifacts to a custom directory:

```bash
uv run main.py path/to/circuit.png --weights path/to/weights.pt --output-dir output/run_01
```

## CLI Reference

```bash
uv run main.py [input] [options]
```

| Flag / Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `input` | `Path` | `test/full-adder-circuit.png` | Circuit diagram image path. |
| `--weights` | `Path` | `best.pt` | YOLO component-detection weights file. |
| `--output-dir` | `Path` | `output` | Directory for reproducible pipeline artifacts. |
| `--skip-vlm-review` | flag | `false` | Skip VLM calls; resolve ambiguous `+` crossings conservatively as crossovers. |
| `--question` | `str` | `None` | Optional VQA question. Requires `--knowledge-base` and `gemini_api` in `.env`. |
| `--knowledge-base` | `Path` | `knowledge_base` | Local directory with PDFs, JSON/Markdown symbol rules, and manuals for hybrid retrieval. |
| `--rebuild-knowledge-index` | flag | `false` | Rebuild the persisted hybrid retrieval index before running VQA. |

