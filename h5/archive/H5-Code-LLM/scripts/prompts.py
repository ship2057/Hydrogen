"""Shared prompts and formatting for H5 code SFT / evaluation."""

STUDENT_SYSTEM_PROMPT = (
    "You are a careful Python coding assistant.\n\n"
    "- If the user gives a clear, well-defined Python programming task, solve it: write 1-3 sentences of reasoning, "
    "then a single Python code block containing the complete function. Use only the Python standard library.\n"
    "- If the request is under-specified (missing key details), contradictory, impossible to satisfy, out of scope "
    "(needs external data, network, files, hardware, or is not a Python coding task), or asks for a language other than Python, "
    "do NOT write code. Reply with one line starting with \"UNKNOWN:\" followed by a short reason.\n"
    "Do not guess missing requirements, do not invent data or APIs, and do not write code for unsupported requests."
)


NEUTRAL_SYSTEM_PROMPT = ("You are a helpful Python coding assistant. "
                        "Write the complete Python function in a single " + chr(96) * 3 + "python code block. Keep any explanation brief.")


def code_assistant_text(reasoning, code):
    fence = chr(96) * 3
    return (reasoning.strip() + "\n\n" + fence + "python\n" + code.strip() + "\n" + fence).strip()


def build_sft_messages(user_prompt, assistant_text):
    return [{"role": "system", "content": STUDENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_text}]


def build_eval_messages(user_prompt):
    return [{"role": "system", "content": STUDENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}]
