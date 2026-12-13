import os
import sys
import json
import subprocess
import traceback
import pandas as pd
from google import genai
from google.genai import types

MODEL_ID = 'gemini-1.5-flash'
MAX_AGENT_TURNS = 8


def get_gemini_api_key() -> str:
    key = os.environ.get('GEMINI_API_KEY', '').strip()
    if not key:
        try:
            from google.colab import userdata
            key = userdata.get('GEMINI_API_KEY').strip()
        except Exception:
            pass
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY not found. Set it in Colab Secrets (named 'GEMINI_API_KEY') or via "
            "os.environ['GEMINI_API_KEY'] = 'your_key' before running."
        )
    return key


def resolve_paths():
    cwd = os.getcwd()
    base_dir = os.path.dirname(cwd) if os.path.basename(cwd) == 'src' else cwd

    data_path = os.path.join(base_dir, 'data', 'diabetic_data.csv')
    src_dir = os.path.join(base_dir, 'src')
    figures_dir = os.path.join(base_dir, 'results', 'figures')
    tables_dir = os.path.join(base_dir, 'results', 'tables')

    for d in [src_dir, figures_dir, tables_dir]:
        os.makedirs(d, exist_ok=True)

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    return base_dir, data_path, figures_dir, tables_dir


def run_autonomous_clinical_agent(
    run_label: str,
    objective_prompt: str,
    csv_path: str,
    tables_dir: str,
    figures_dir: str,
):
    """
    True LLM-based Data Science Agent loop:
    The LLM receives ONLY the objective prompt and dataset path, writes its own Python analysis
    and modeling code, executes it via tool calls, inspects stdout/stderr, iterates if needed,
    and produces its final recommendation.
    """
    api_key = get_gemini_api_key()
    client = genai.Client(api_key=api_key)

    executed_scripts = []
    transcript_lines = [f"=== {run_label} | OBJECTIVE PROMPT ===\n{objective_prompt}\n"]

    # Define the Python execution tool given to the LLM agent
    def execute_python_code(code: str) -> str:
        """Executes Python code in the local Colab environment and returns stdout and stderr."""
        step_num = len(executed_scripts) + 1
        script_file = os.path.join(tables_dir, f"{run_label}_agent_step_{step_num}.py")
        with open(script_file, 'w', encoding='utf-8') as f:
            f.write(code)
        executed_scripts.append((step_num, script_file, code))

        print(f"\n[Agent Tool Call #{step_num}] Executing agent-written code ({script_file})...", flush=True)
        try:
            proc = subprocess.run(
                [sys.executable, script_file],
                capture_output=True,
                text=True,
                timeout=300,
            )
            stdout_str = proc.stdout[-12000:] if len(proc.stdout) > 12000 else proc.stdout
            stderr_str = proc.stderr[-4000:] if len(proc.stderr) > 4000 else proc.stderr
            result_str = (
                f"EXIT_CODE: {proc.returncode}\n"
                f"STDOUT:\n{stdout_str}\n"
                f"STDERR:\n{stderr_str}"
            )
        except Exception as exc:
            result_str = f"EXECUTION_EXCEPTION:\n{traceback.format_exc()}"

        print(f"[Agent Tool Output #{step_num}] Exit code logged. Output length: {len(result_str)} chars.", flush=True)
        transcript_lines.append(
            f"\n--- AGENT TOOL CALL #{step_num} ---\nCODE:\n{code}\n\nTOOL RESULT:\n{result_str}\n"
        )
        return result_str

    system_instruction = (
        "You are an autonomous Clinical Data Science AI Agent. You have access to a Python execution tool "
        "`execute_python_code(code)` running in a Linux environment with GPU/CPU, pandas, numpy, scikit-learn, "
        "torch, and matplotlib installed.\n"
        "Rules:\n"
        f"1. The dataset is located at: '{csv_path}'. Do NOT modify or write files inside the 'data/' directory.\n"
        f"2. Save any summary CSV tables you generate to '{tables_dir}/' (prefixed with '{run_label}_') and any "
        f"figures to '{figures_dir}/' (prefixed with '{run_label}_').\n"
        "3. Do NOT invent or assume any dataset statistics or model metrics before running Python code on the actual file.\n"
        "4. First inspect the dataset, then write and execute clean, reproducible Python code (with random seed 42) "
        "to preprocess, compare modeling approaches, tune hyperparameters, and print clear quantitative tables.\n"
        "5. Once your code runs cleanly and prints verified results, provide a thorough final summary answering "
        "every question in the user's objective."
    )

    chat = client.chats.create(
        model=MODEL_ID,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[execute_python_code],
            temperature=0.2,
        ),
    )

    print(f"Sending objective to Gemini Agent ({MODEL_ID})...", flush=True)
    response = chat.send_message(objective_prompt)

    final_text = response.text or ""
    transcript_lines.append(f"\n=== AGENT FINAL RESPONSE ===\n{final_text}\n")

    transcript_path = os.path.join(tables_dir, f"{run_label}_agent_transcript.txt")
    with open(transcript_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(transcript_lines))

    print("\n" + "=" * 80, flush=True)
    print(f"FINAL RESPONSE FROM LLM AGENT ({run_label}):", flush=True)
    print("=" * 80, flush=True)
    print(final_text, flush=True)
    print("=" * 80, flush=True)
    print(f"Saved full agent transcript & generated scripts to: {transcript_path}", flush=True)


def main():
    _, data_path, figures_dir, tables_dir = resolve_paths()

    # Exact objective prompt specified in Problem 5(a) of the PDF
    objective_5a = (
        "Using the diabetic_data.csv dataset, develop a predictive model for 30-day hospital readmission. "
        "Investigate the dataset, identify limitations, compare at least two modeling approaches, tune important "
        "hyperparameters, and recommend the most suitable model based on discrimination, clinical usefulness, "
        "and reproducibility."
    )

    run_autonomous_clinical_agent(
        run_label='problem_5a',
        objective_prompt=objective_5a,
        csv_path=data_path,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
    )


main()