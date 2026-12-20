"""Subprocess-isolated execution for official HumanEval (OpenAI) and MBPP (Google) tests.

Each candidate program / test runs in a fresh Python subprocess (-I isolated mode) in a
temporary directory with wall-clock timeout, process-group kill, and RLIMIT_CPU / RLIMIT_AS /
RLIMIT_FSIZE limits. This follows the official HumanEval check_program semantics
(prompt + completion + official test + check(entry_point)) and the official MBPP test_list
assertions (with test_setup_code).

NOTE: this is process isolation, not a hardened security sandbox. It matches the level of
isolation of the official human-eval harness (which itself warns that untrusted code should be
sandboxed). Model-generated code is executed at the user's risk.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

LIMIT_AS_BYTES = 2 * 1024 ** 3
LIMIT_FSIZE_BYTES = 8 * 1024 ** 2


def _limits(timeout):
    import resource

    def _set():
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (int(timeout) + 1, int(timeout) + 2))
        except Exception:
            pass
        try:
            resource.setrlimit(resource.RLIMIT_AS, (LIMIT_AS_BYTES, LIMIT_AS_BYTES))
        except Exception:
            pass
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (LIMIT_FSIZE_BYTES, LIMIT_FSIZE_BYTES))
        except Exception:
            pass

    return _set


def run_python_isolated(source, timeout):
    tmpdir = tempfile.mkdtemp(prefix="h5bench_")
    script = os.path.join(tmpdir, "candidate.py")
    try:
        with open(script, "w", encoding="utf-8") as f:
            f.write(source)
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONIOENCODING": "utf-8",
        }
        t0 = time.time()
        proc = subprocess.Popen(
            [sys.executable, "-I", script],
            cwd=tmpdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=env,
            start_new_session=True,
            preexec_fn=_limits(timeout),
        )
        timed_out = False
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                out, err = proc.communicate(timeout=5)
            except Exception:
                out, err = "", ""
        elapsed = round(time.time() - t0, 4)
        return {
            "exit_code": proc.returncode,
            "timed_out": timed_out,
            "stdout": (out or "")[-2000:],
            "stderr": (err or "")[-4000:],
            "elapsed_s": elapsed,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def classify_failure(res):
    if res.get("timed_out"):
        return "timeout"
    if res.get("exit_code") == 0:
        return "passed"
    err = res.get("stderr") or ""
    m = re.findall(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))(?::|\s*$)", err, re.M)
    if m:
        return m[-1]
    if "SyntaxError" in err:
        return "SyntaxError"
    if "IndentationError" in err:
        return "IndentationError"
    return "exception"


def build_humaneval_program(problem, generated_code):
    """Assemble the official HumanEval check program.

    Official semantics: prompt + completion + official test + check(entry_point).
    If the model output is a full function definition (chat models), use it directly
    instead of prompt + body to avoid duplicating the signature.
    """
    entry = problem["entry_point"]
    code = (generated_code or "").replace("\r\n", "\n").replace("\r", "\n")
    if re.search(r"^[ \t]*def[ \t]+" + re.escape(entry) + r"[ \t]*\(", code, re.M):
        body = code
    else:
        body = problem["prompt"].rstrip("\n") + "\n" + code
    test = problem["test"].replace("\r\n", "\n").replace("\r", "\n")
    return body.rstrip("\n") + "\n\n" + test + "\n\n" + "check(" + entry + ")\n"


def check_humaneval(problem, generated_code, timeout=10.0):
    if not (generated_code or "").strip():
        return {
            "passed": False, "result": "no_code", "failure_type": "no_code",
            "elapsed_s": 0.0, "stderr": "", "stdout": "", "exit_code": None, "timed_out": False,
        }
    program = build_humaneval_program(problem, generated_code)
    res = run_python_isolated(program, timeout)
    passed = (not res["timed_out"]) and res["exit_code"] == 0
    ftype = "passed" if passed else classify_failure(res)
    return {
        "passed": passed,
        "result": "passed" if passed else ("timed out" if res["timed_out"] else "failed: " + ftype),
        "failure_type": ftype,
        "elapsed_s": res["elapsed_s"],
        "stderr": res["stderr"],
        "stdout": res["stdout"],
        "exit_code": res["exit_code"],
        "timed_out": res["timed_out"],
    }


def check_mbpp(problem, generated_code, timeout=10.0):
    code = (generated_code or "").replace("\r\n", "\n").replace("\r", "\n")
    tests = problem.get("test_list") or []
    if not code.strip():
        return {
            "passed": False, "result": "no_code", "failure_type": "no_code",
            "elapsed_s": 0.0, "tests_total": len(tests), "tests_passed": 0,
            "test_details": [], "stderr": "", "timed_out": False,
        }
    if not tests:
        return {
            "passed": False, "result": "no_tests", "failure_type": "no_tests",
            "elapsed_s": 0.0, "tests_total": 0, "tests_passed": 0,
            "test_details": [], "stderr": "", "timed_out": False,
        }
    setup = (problem.get("test_setup_code") or "").replace("\r\n", "\n").replace("\r", "\n")
    details = []
    npass = 0
    elapsed = 0.0
    first_fail = None
    for i, t in enumerate(tests):
        t_norm = t.replace("\r\n", "\n").replace("\r", "\n")
        src = code.rstrip("\n") + "\n\n"
        if setup.strip():
            src += setup.rstrip("\n") + "\n\n"
        src += t_norm + "\n"
        res = run_python_isolated(src, timeout)
        elapsed += res["elapsed_s"]
        ok = (not res["timed_out"]) and res["exit_code"] == 0
        if ok:
            npass += 1
        ftype = "passed" if ok else classify_failure(res)
        if not ok and first_fail is None:
            first_fail = (ftype, res)
        details.append({
            "test_index": i, "test": t, "passed": ok, "failure_type": ftype,
            "elapsed_s": res["elapsed_s"], "stderr": (res["stderr"][-1000:] if not ok else ""),
        })
    passed = npass == len(tests)
    return {
        "passed": passed,
        "result": "passed" if passed else "failed: " + first_fail[0],
        "failure_type": "passed" if passed else first_fail[0],
        "elapsed_s": round(elapsed, 4),
        "tests_total": len(tests),
        "tests_passed": npass,
        "test_details": details,
        "stderr": (first_fail[1]["stderr"] if first_fail else "")[-2000:],
        "timed_out": any(d["failure_type"] == "timeout" for d in details),
    }
