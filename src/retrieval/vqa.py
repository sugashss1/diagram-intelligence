"""Multimodal RAG question answering over a recovered circuit."""
from openai import OpenAI
import base64
import json
import os
from pathlib import Path
from urllib import error, request

from image.connectivity_recovery import DEFAULT_INVOKE_URL, DEFAULT_MODEL,post_json
from text.circuit_json import topology_to_mermaid


def _image_part(path):
    path = Path(path)
    mime = "jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{data}"}}



def invoke_gemini(messages, timeout_seconds=100):
    try:
        client = OpenAI(
            api_key=os.getenv("gemini_api"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=timeout_seconds,
            max_retries=1,
        )

        response = client.chat.completions.create(
            model="gemini-3.5-flash-lite",
            messages=messages,
            max_tokens=8192,
        )

        return response.choices[0].message.content
    except Exception as e:
        print(e)
        raise RuntimeError("Gemini API request failed")

def _post_to_vlm(payload,url=DEFAULT_INVOKE_URL,  timeout_seconds=30):
    api_key=os.getenv("NVIDIA_API_KEY")
    try:
        client = OpenAI(
        base_url = "https://integrate.api.nvidia.com/v1",
        api_key = api_key
        )
        
        completion = client.chat.completions.create(
        model="z-ai/glm-5.3-flash",
        messages=payload["messages"],
        temperature=1,
        top_p=0.95,
        max_tokens=262144,
        stream=False,
        timeout=timeout_seconds
        )

        return completion.choices[0].message.content
    except Exception as e:
        print(f"GLM 5.3 request failed: {e}")
        print("Falling back to HTTP request...")

        return _response_text(post_json(url, api_key, payload, timeout_seconds))


def _response_text(payload):
    content = payload["choices"][0]["message"]["content"]
    if isinstance(content, list):
        return "".join(item.get("text", "") for item in content if isinstance(item, dict)).strip()
    return str(content).strip()


def answer_circuit_question(
    question,
    circuit,
    topology,
    image_path,
    retriever,
    api_key=None,
    invoke_url=None,
    model_name=None,
    top_k=5,
    timeout_seconds=30,
):
    """Answer a user question using the original image, JSON graph, and retrieved KB text."""
    if not str(question).strip():
        raise ValueError("A non-empty VQA question is required.")
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Circuit image does not exist: {image_path}")
    api_key = api_key or os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVAPI_KEY")
    if not api_key:
        raise RuntimeError("Set NVIDIA_API_KEY or NVAPI_KEY before invoking VQA.")
    invoke_url = invoke_url or os.environ.get("NVIDIA_INVOKE_URL", DEFAULT_INVOKE_URL)
    model_name = model_name or os.environ.get("NVIDIA_VLM_MODEL", DEFAULT_MODEL)
    mermaid = topology_to_mermaid(circuit, topology)
    retrieval_query = f"{question}\nComponents: {' '.join(component['kind'] for component in circuit.get('components', []))}\n{mermaid}"
    retrieved = retriever.search(retrieval_query, top_k=top_k)
    context = "\n\n".join(f"[Source: {item['source']}]\n{item['text']}" for item in retrieved)
    prompt = f"""You are an engineering-diagram assistant. Answer the user using the circuit image, the recovered graph, and retrieved engineering knowledge.

    User question:
    {question}

    Recovered Mermaid graph:
    ```mermaid
    {mermaid}```

    Canonical topology summary:
    {json.dumps(topology, ensure_ascii=False)}

    Retrieved knowledge:
    {context or '[No matching knowledge-base passages were retrieved.]'}

    Requirements:
    - Distinguish directly observed diagram facts from inferences.
    - State when unresolved crossings or incomplete recovery make an answer uncertain.
    - Do not claim electrical correctness solely from internal graph consistency.
    - Give a concise general-text answer with source filenames when knowledge-base evidence is used."""

    
    xspice="""You are an ngspice XSPICE netlist generator. Emit ONLY valid, self-contained XSPICE decks that run cleanly with `ngspice -b`.

    Hard rules:
    1. Title line: Line 1 MUST be a plain circuit title (no markdown fences inside the deck, no leading blank line, no `spice` tag).
    2. Domain separation: Keep analog nodes (V, I, R, C, L) strictly separated from digital event nodes. Never connect analog voltage sources directly to A-device digital inputs.
    3. Bridges: Use `adc_bridge` for analog-to-digital inputs and `dac_bridge` for digital-to-analog outputs. Do NOT use `d_buffer` as an ADC bridge.
    4. Port syntax: Use bracketed port vectors consistently for XSPICE `A` instances (e.g., `a_adc [a b] [a_d b_d] adc_in` and `a1 [a_d b_d] y_d and_gate`).
    5. Models: Every `A` instance must reference a valid `.model` in the deck (e.g., `adc_bridge`, `dac_bridge`, `d_and`, `d_or`, `d_xor`, `d_nand`, `d_nor`, `d_inverter`). Do NOT assume built-in `.subckt` logic gates exist.
    6. Netlist hygiene before output:
    - Verify every driven net is consumed (or intentionally output) and every consumed net is driven.
    - Keep parameter names conservative for standard ngspice XSPICE (`in_low`, `in_high`, `out_low`, `out_high`, `out_undef`, `rise_delay`, `fall_delay`).
    - End with `.control` ... `.endc` and `.end`.
    7. Output format: Return one ```spice code block, followed by a 3-line net-check summary listing inputs, bridges, and any floating/unconnected nets. 
    
    XSPICE Inverter Skeleton
    * 1. Analog stimulus & optional loads
    v_in in 0 pulse(0 5 0 1n 1n 5n 10n)
    r_out out 0 10k

    * 2. Analog -> digital bridge
    a_adc [in] [in_d] adc_in

    * 3. Digital core (A-devices only)
    a_inv [in_d] out_d inv_gate

    * 4. Digital -> analog bridge
    a_dac [out_d] [out] dac_out

    * 5. Models & control
    .model adc_in adc_bridge(in_low=1.0 in_high=4.0)
    .model dac_out dac_bridge(out_low=0.0 out_high=5.0 out_undef=2.5)
    .model inv_gate d_inverter(rise_delay=1ns fall_delay=1ns)

    .control
    tran 0.1ns 20ns
    run
    print v(in) v(out)
    .endc
    .end"""

    payload = {
        "model": model_name,
        "temperature": 0.2,
        "top_p": 1.0,
        "max_tokens": 1200,
        "stream": False,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt+xspice}, _image_part(image_path)]}],
    }

    try:
        
        answer = invoke_gemini(payload["messages"])
        # answer=_post_to_vlm(payload)
    except (OSError, KeyError, ValueError, error.URLError, error.HTTPError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"VQA invocation failed: {exc}") from exc
    return {"question": question, "answer": answer, "model": model_name, "retrieved_sources": retrieved, "mermaid": mermaid}


def save_vqa_response(response, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(response, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
