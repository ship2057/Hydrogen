"""Prompt templates and code extraction for HumanEval / MBPP (chat/instruct protocol).

Protocol (fixed across all models so numbers are comparable):
- HumanEval: chat messages; system asks for only a single python code block; user gives the
  official HumanEval prompt (signature + docstring) and asks for the complete function.
- MBPP: chat messages; user gives official MBPP task text, optional test_setup_code, and the
  official test_list assertions (tests are part of the MBPP task definition; EvalPlus-style).
- Greedy decoding (temperature=0), one sample per task, pass@1.
- Extract the python fenced block containing the requested entry point (or first def block).
  Official test code is never shown to HumanEval models; MBPP tests are shown as spec.
"""
import re

PROMPT_VERSION = "he_mbpp_chat_v1"

SYSTEM_HUMANEVAL = (
    "You are a helpful and expert Python programmer. "
    "Complete the given Python function so that it is correct and passes all tests. "
    "Output only a single Python code block."
)

USER_HUMANEVAL_TEMPLATE = (
    "Complete the following Python function so that it is correct and passes all tests.\n\n"
    "```python\n{prompt}\n```\n\n"
    "Return the complete function definition (including its signature) inside a single "
    "```python code block."
)

SYSTEM_MBPP = (
    "You are a helpful and expert Python programmer. "
    "Write a complete Python function that solves the task and passes all provided tests. "
    "Output only a single Python code block."
)

USER_MBPP_TEMPLATE = (
    "Write a Python function to solve the following task:\n\n{text}\n\n"
    "Your code should pass these tests:\n```python\n{test_block}\n```\n\n"
    "Return the complete function definition (and any helper classes/functions it needs) "
    "inside a single ```python code block."
)


def build_humaneval_messages(problem, system_override=None):
    user = USER_HUMANEVAL_TEMPLATE.format(prompt=problem["prompt"].rstrip("\n"))
    return [
        {"role": "system", "content": system_override or SYSTEM_HUMANEVAL},
        {"role": "user", "content": user},
    ]


def _mbpp_test_block(problem):
    parts = []
    setup = (problem.get("test_setup_code") or "").strip()
    if setup:
        parts.append("# test setup (executed before the assertions):")
        parts.append(setup)
    for t in problem.get("test_list") or []:
        parts.append(t.rstrip())
    return "\n".join(parts)


def build_mbpp_messages(problem, system_override=None):
    user = USER_MBPP_TEMPLATE.format(text=problem["text"].strip(), test_block=_mbpp_test_block(problem))
    return [
        {"role": "system", "content": system_override or SYSTEM_MBPP},
        {"role": "user", "content": user},
    ]


def prompt_template_info(bench, system_override=None):
    if bench == "humaneval":
        return {
            "prompt_version": PROMPT_VERSION,
            "system": system_override or SYSTEM_HUMANEVAL,
            "user_template": USER_HUMANEVAL_TEMPLATE,
        }
    if bench == "mbpp":
        return {
            "prompt_version": PROMPT_VERSION,
            "system": system_override or SYSTEM_MBPP,
            "user_template": USER_MBPP_TEMPLATE,
        }
    raise ValueError("unknown bench: " + str(bench))


def extract_code(text, bench, entry_point=None):
    """Extract candidate code from a model response. Returns (code, method)."""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return "", "empty"
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", raw, re.S)
    if not blocks:
        blocks = re.findall(r"```(?:python|py)?[ \t]+(.*?)```", raw, re.S)
    blocks = [b.strip("\n") for b in blocks if b.strip()]

    def pick(bs):
        if entry_point:
            for b in bs:
                if re.search(r"^[ \t]*def[ \t]+" + re.escape(entry_point) + r"[ \t]*\(", b, re.M):
                    return b, "fenced_def"
        for b in bs:
            if re.search(r"^[ \t]*(def|class)[ \t]+[A-Za-z_][A-Za-z0-9_]*", b, re.M):
                return b, "fenced_defblock"
        if bs:
            return bs[0], "fenced_first"
        return None, None

    if blocks:
        c, m = pick(blocks)
        if c is not None:
            return c, m

    if entry_point:
        m = re.search(r"^[ \t]*def[ \t]+" + re.escape(entry_point) + r"[ \t]*\(", raw, re.M)
        if m:
            return raw[m.start():].strip(), "raw_from_def"
    m = re.search(r"^[ \t]*(def|class)[ \t]+[A-Za-z_][A-Za-z0-9_]*", raw, re.M)
    if m:
        return raw[m.start():].strip(), "raw_from_def"
    return raw, "raw"
