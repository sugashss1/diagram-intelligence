import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from main import main
from retrieval.vqa import invoke_gemini, _image_part

raw_vlm = False
print("you need pull ElectroVizQA github repo or change the IMAGE_DIR to point to folder of circuits images for this to work")


IMAGE_DIR = Path(
    "ElectroVizQA/experiments/full_data/Dataset Images/"
    "Schemdraw Images/Combinational Circuits (1-4), 6, (21 - 40)"
)
OUT_PATH = "./raw_results.json" if raw_vlm else "./results.json"
PROMPT_TEXT = "Generate a runnable ngspice XSPICE netlist for this circuit."

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def extract_spice_deck(answer) -> str | None:
    """Extract a SPICE deck from fenced or raw model output."""
    if not answer:
        return None
    text = str(answer).strip()

    fenced = re.findall(
        r"```(?:spice|cir|ngspice)?\s*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    deck = fenced[-1].strip() if fenced else text

    lines = deck.splitlines()
    if lines and lines[0].strip().lower() == "spice":
        lines = lines[1:]
    while lines and not lines[0].strip():
        lines.pop(0)

    deck = "\n".join(lines).strip()
    if not deck:
        return None

    if not re.search(r"(?im)^\s*(\.subckt|\.control|\.tran|\.model|[avrxqmn]\w*\s)", deck):
        return None
    if not re.search(r"(?im)^\s*\.end\b", deck):
        deck += "\n.end\n"
    return deck


def verify_with_ngspice(answer, timeout: int = 15) -> dict:
    """Run ngspice -b on the netlist inside `answer` and report validity."""
    deck = extract_spice_deck(answer)
    if deck is None:
        return {
            "has_deck": False,
            "ngspice_valid": False,
            "returncode": None,
            "error_lines": ["No SPICE netlist found in answer"],
            "output_tail": "",
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        cir_path = Path(tmpdir) / "generated.cir"
        cir_path.write_text(deck, encoding="utf-8")

        try:
            proc = subprocess.run(
                ["ngspice", "-b", str(cir_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError:
            return {
                "has_deck": True,
                "ngspice_valid": False,
                "returncode": None,
                "error_lines": ["ngspice binary not found in PATH"],
                "output_tail": "",
            }
        except subprocess.TimeoutExpired:
            return {
                "has_deck": True,
                "ngspice_valid": False,
                "returncode": None,
                "error_lines": [f"ngspice timed out after {timeout}s"],
                "output_tail": "",
            }

        combined = f"{proc.stdout}\n{proc.stderr}"
        error_lines = [
            line.strip()
            for line in combined.splitlines()
            if re.search(
                r"(?i)\b(error|fatal|no such subcircuit|unknown model|syntax error)\b",
                line,
            )
        ]

        is_valid = (proc.returncode == 0) and (len(error_lines) == 0)
        tail = "\n".join(combined.strip().splitlines()[-15:])

        return {
            "has_deck": True,
            "ngspice_valid": is_valid,
            "returncode": proc.returncode,
            "error_lines": error_lines[:10],
            "output_tail": tail,
        }


image_paths = sorted(
    p for p in IMAGE_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in IMAGE_EXTS
)

results = {}
valid_count = total = 0

for image_path in image_paths:
    key = image_path.stem

    try:
        if raw_vlm:
            answer = invoke_gemini([
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": PROMPT_TEXT},
                        _image_part(image_path),
                    ],
                }
            ])
        else:
            answer = main([str(image_path), "--question", PROMPT_TEXT, "--skip-vlm-review"])
    except (Exception, SystemExit) as e:
        print(f"[{key}] failed: {e}")
        continue

    ngspice_check = verify_with_ngspice(answer)
    total += 1
    valid_count += int(ngspice_check["ngspice_valid"])

    results[key] = {
        "image": image_path.name,
        "raw_answer": answer,
        "ngspice": ngspice_check,
    }
    print(
        f"[{key}] ngspice={'OK' if ngspice_check['ngspice_valid'] else 'FAIL'} "
        f"(running valid: {valid_count}/{total})"
    )

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    time.sleep(5)

print(f"\nProcessed: {total}")
print(f"ngspice valid: {valid_count}/{max(total, 1)} = {valid_count / max(total, 1):.2%}")
