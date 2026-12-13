# Safe arithmetic checker and trustworthy Countdown evaluation harness for ThinkForge (as of 2026-12-13)

How to read the labels on every claim:

- **[DOC]** official documentation fetched and read in this session.
- **[SRC]** source code fetched and read in this session. Where the fetch tool returned a description instead of verbatim code, the label is **[SRC-summary]**; exact wording should be re-checked before quoting it.
- **[LOCAL-CODE]** ThinkForge file read from disk (`countdown_task.py`, `train.py`, `thinkForge.py`, `tokenizer.py`, `config.yaml`, `README.md`).
- **[RUN]** measured in this session on this laptop: Windows 11, CPython 3.14.0, CPU only, no GPU. Scripts lived in a temporary scratch folder outside the repo; the code that matters is reproduced inline below so it can be re-run.
- **[PAPER]** paper page fetched (abstract or HTML full text).
- **[MEMORY]** from my own background knowledge, not re-fetched in this session. Treat as unverified until checked.
- **[INFERENCE]** my reasoning from the above.

Nothing in the repo was modified except this notes file. No training was run. The dataset parquet was downloaded to a temp folder (SHA-256 `a1b37bea...b730d126`, 2,845,904 bytes, matching the LFS oid on the Hub).

Caveat on versions: all [RUN] results are from Python 3.14.0. Parser error types and limits differ between 3.11, 3.12, 3.13 and 3.14, so the probe list in section 1 should be re-run on whatever interpreter the repo pins in `.python-version`.

---

## 1. Safe checker: how to evaluate a restricted arithmetic expression without eval

### Takeaway
Parse with `ast.parse(text, mode="eval")` after a length cap and an ASCII character allowlist, then walk the tree yourself with a node allowlist (`Constant` int, `BinOp` with `Add/Sub/Mult/Div`) and compute with `fractions.Fraction`; everything else is rejected with a reason code. The current eval-based checker is not exploitable for code execution behind its character allowlist, but it has four real defects that I reproduced: a hang on power towers (already patched in ThinkForge by a string test), an uncaught `ValueError` path outside the `try`, acceptance of several strings the task rules do not intend (unary sign, `00`, one trailing newline), and a bare `except` that hides all of this.

### Cited Findings

Python documentation:

- `ast.literal_eval` cannot do this job: it "is not capable of evaluating arbitrarily complex expressions, for example involving operators or indexing." [DOC] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- The docs withdraw the old "safe" label: "This function had been documented as 'safe' in the past without defining what that meant. That was misleading... it is not free from attack: A relatively small input can lead to memory exhaustion or to C stack exhaustion, crashing the process. There is also the possibility for excessive CPU consumption denial of service on some inputs. Calling it on untrusted data is thus not recommended." [DOC] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- `literal_eval` "can raise ValueError, TypeError, SyntaxError, MemoryError and RecursionError depending on the malformed input." [DOC] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- Warning attached to `ast.parse`: "It is possible to crash the Python interpreter with a sufficiently large/complex string due to stack depth limitations in Python's AST compiler." This is why the length cap must come before `ast.parse`, not after. [DOC] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- `ast.parse` raises `ValueError` if the source contains a null character. [DOC] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- Use `ast.Constant` only. `ast.Num`, `ast.Str` and friends were "deprecated in Python 3.8... removed in Python 3.14", and `visit_Num` is no longer called in 3.14+. Many older "safe eval" blog snippets use `ast.Num` and break on 3.14. [DOC] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- `ast.Constant.value` can be `str, bytes, int, float, complex, bool, None, Ellipsis`, so the walker must test `type(v) is int` (not `isinstance`, because `bool` is a subclass of `int`). [DOC for the value types; INFERENCE for the test] — [Python ast docs](https://docs.python.org/3/library/ast.html)

What the current ThinkForge checker does:

- `answer_reward_function` takes the first `<answer>(.*?)</answer>` match with `re.search`, tests `re.match(r"^[0-9+\-*/() ]+$", ...)`, rejects any string containing `**` or `//`, compares `sorted(int(n) for n in re.findall(r"\d+", ...))` with `sorted(numbers)`, then runs `eval(answer_content, {"__builtins__": None}, {})` inside a bare `except:` and accepts if `abs(float(result) - float(target)) < 1e-5`. [LOCAL-CODE] — `C:\Users\anilk\Downloads\ThinkForge\countdown_task.py` lines 115-152; upstream is [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- The file header states the only change from upstream GRPO-Zero is the `**` / `//` rejection. So upstream GRPO-Zero has no power-tower guard. [LOCAL-CODE; I did not re-fetch the upstream file] — [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)

Hazards reproduced on this laptop (Python 3.14.0):

- `eval("9**9**9", {"__builtins__": None}, {})` did not finish within a 10 s timeout in a child process. `9**9**6` finished in 0.056 s and produced a 1,684,629-bit integer, so the growth is what kills it. With a number check before eval, the realistic trigger is a problem whose own numbers form a tower, for example nums `[95, 88, 77]` and answer `95**88**77`, which is the example in the ThinkForge README. [RUN] — [Python ast docs](https://docs.python.org/3/library/ast.html) (context); [LOCAL-CODE README line 22]
- `ast.parse("9**9**9", mode="eval")` returns immediately. Parsing does not evaluate, so the AST route removes the hang as long as the walker refuses `ast.Pow`. [RUN] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- Nested parentheses: 200 levels parse, 201 levels raise `SyntaxError: too many nested parentheses`. This is a tokenizer limit, so deep parentheses cannot blow the stack on 3.14. [RUN] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- 200,000 chained unary minus signs: `MemoryError: Parser stack overflowed - Python source too complex to parse`. A chain `1+1+...+1` with 200,000 terms: `RecursionError: Stack overflow (used 2912 kB) during compilation`. Both were clean exceptions on 3.14.0, not crashes, but the docs warn that a crash is possible, so catch both and cap the length first. [RUN] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- Integer literals: a 4,300-digit literal parses; a 5,000-digit literal raises `SyntaxError: Exceeds the limit (4300 digits) for integer string conversion`. [RUN] — [Python stdtypes docs, integer string conversion length limitation](https://docs.python.org/3/library/stdtypes.html#integer-string-conversion-length-limitation) (section link; the fetch did not reach that section, so the doc wording is unverified, the behaviour is measured)
- A crash path in the old checker: `[int(n) for n in re.findall(r"\d+", answer_content)]` sits outside the `try`. A run of more than 4,300 digits inside `<answer>` raises an uncaught `ValueError` (child process exit code 1). Whether a model can emit that within 1,024 or 2,048 generated tokens depends on how Qwen's tokenizer splits digits, which I did not verify. [RUN for the exception; reachability UNVERIFIED] — `countdown_task.py` line 140
- `ast.parse(" 1+2", mode="eval")` raises `IndentationError: unexpected indent`, although `eval(" 1+2")` works. Strip spaces before parsing or `<answer> (1 + 2) / 3 </answer>` (the format the prompt itself shows) will be rejected. [RUN] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- `07` is a `SyntaxError` in Python 3, but `00` parses as zero. The old checker accepts `00+3+5` for nums `[0, 3, 5]`. [RUN] — [Python ast docs](https://docs.python.org/3/library/ast.html)
- `re.match(r"^[0-9+\-*/() ]+$", "3+5\n")` matches because `$` also matches before one trailing newline. The old checker therefore accepts exactly one trailing newline but not a leading one. Use `re.fullmatch`. [RUN] — `countdown_task.py` line 130
- `(3)(5)` and `3(5)` pass the character allowlist and reach eval, which raises `TypeError` (swallowed) and also prints `SyntaxWarning: 'int' object is not callable; perhaps you missed a comma?` to stderr. In the AST this is an `ast.Call` node; `()` is an `ast.Tuple`. Both are rejected by a node allowlist. [RUN] — `countdown_task.py` line 146
- Unary sign: the old checker accepts `-3+5`, `5 - -3` and `+3+5`. [RUN] — `countdown_task.py`
- `[0-9]` in a regex is ASCII only, so fullwidth `３` and Arabic-Indic `٣` are rejected; `\d` would accept them in a `str` pattern. Keep `[0-9]`. [RUN for the rejections; MEMORY for the `\d` Unicode behaviour] — [Python re docs](https://docs.python.org/3/library/re.html)

Reference implementation (tested, see section 3 for results):

```python
import ast, re
from collections import Counter
from fractions import Fraction

MAX_EXPR_CHARS = 100      # 4 numbers of <=2 digits + 3 ops + parens + spaces is < 40
MAX_NODES = 40
MAX_LITERAL_DIGITS = 4
_ALLOWED = re.compile(r"[0-9+\-*/() ]+")          # always use fullmatch
_LEADING_ZERO = re.compile(r"(?<![0-9])0[0-9]")
_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
           ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}

class Rejected(Exception):
    pass

def parse_expression(text, allow_unary=False):
    """Return (exact Fraction value, list of int literals) or raise Rejected(reason)."""
    if not isinstance(text, str): raise Rejected("not_str")
    text = text.strip(" ")
    if not text: raise Rejected("empty")
    if len(text) > MAX_EXPR_CHARS: raise Rejected("too_long")
    if not _ALLOWED.fullmatch(text): raise Rejected("bad_char")
    if _LEADING_ZERO.search(text): raise Rejected("leading_zero")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise Rejected("syntax") from None
    literals, n_nodes = [], 0

    def ev(node):
        nonlocal n_nodes
        n_nodes += 1
        if n_nodes > MAX_NODES: raise Rejected("too_many_nodes")
        if isinstance(node, ast.Constant):
            v = node.value
            if type(v) is not int: raise Rejected("non_int_literal")
            if v >= 10 ** MAX_LITERAL_DIGITS: raise Rejected("literal_too_big")
            literals.append(v)
            return Fraction(v)
        if isinstance(node, ast.BinOp):
            fn = _BINOPS.get(type(node.op))
            if fn is None: raise Rejected("bad_operator")       # Pow, FloorDiv, Mod...
            left, right = ev(node.left), ev(node.right)
            try:
                return fn(left, right)
            except ZeroDivisionError:
                raise Rejected("div_by_zero") from None
        if allow_unary and isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub): return -ev(node.operand)
            if isinstance(node.op, ast.UAdd): return ev(node.operand)
        raise Rejected("bad_node:" + type(node).__name__)        # Call, Tuple, UnaryOp...

    return ev(tree.body), literals

def check_expression(text, numbers, target, allow_unary=False):
    """(is_correct, reason) where reason is 'ok' or a short failure code."""
    try:
        value, literals = parse_expression(text, allow_unary=allow_unary)
    except Rejected as e:
        return False, str(e)
    if Counter(literals) != Counter(int(n) for n in numbers):
        return False, "wrong_numbers"
    if value != Fraction(int(target)):
        return False, "wrong_value"
    return True, "ok"
```

- `SyntaxError` is the base of `IndentationError`, so the one `except` clause covers the leading-whitespace case too. [MEMORY for the class hierarchy; the stripped-input path is what was tested] — [Python exceptions docs](https://docs.python.org/3/library/exceptions.html)
- `Fraction` arithmetic is exact, and `Fraction / Fraction` raises `ZeroDivisionError` on a zero divisor, which the snippet converts to a reason code. [RUN for the behaviour in the tests; doc page not fetched] — [Python fractions docs](https://docs.python.org/3/library/fractions.html)

### Inferences
- Behind the allowlist `[0-9+\-*/() ]` no name, attribute, string or call-with-arguments can be written, so eval cannot reach builtins or objects. The realistic risk is denial of service and silent mis-scoring, not code execution. The well-known sandbox escapes for `eval(..., {"__builtins__": None})` need attribute access on a literal (letters, dots, underscores), which the allowlist excludes. [INFERENCE; I did not fetch a security write-up in this session, so no escape write-up is cited]
- The 1e-5 float tolerance cannot create a false positive on this dataset's ranges (numbers 1 to 99, at most 4 of them, targets 10 to 100): a non-integer value within 1e-5 of an integer needs a denominator above 100,000, which needs three numbers multiplied in the denominator, leaving one number in the numerator and a value below 1. So exact `Fraction` comparison and the old tolerance agree on legal expressions here; `Fraction` simply makes the argument unnecessary and stays right if number ranges change. [INFERENCE, consistent with zero "new-only" or value disagreements in the 300,000-string agreement run]
- With a 100-character cap the tree depth is at most about 100, far below recursion limits, so the recursive walker is safe; `MAX_NODES` is defence in depth. [INFERENCE]
- Return a reason code, not just 0/1. It costs nothing and gives the eval harness a failure taxonomy (no answer tag, bad character, wrong numbers, wrong value, and so on). Put it in `reward_info` so the existing `Episode` plumbing carries it. [INFERENCE from `thinkForge.py` lines 97-110, where `reward_info` is stored per episode]
- Policy choices the student must make and write down, because each changes accuracy slightly: unary sign (strict default: reject), `00` (reject), whitespace other than spaces (reject; or deliberately `.strip()` all whitespace), maximum length. Keep `allow_unary` as a flag so an "old-compatible" number can still be computed.

### Gaps
- No security write-up on eval sandbox escapes was fetched; the statement that the allowlist blocks code execution is my reasoning, not a cited source.
- The official text of the integer string conversion limit section was not read (the page fetch was truncated before it); behaviour was measured instead.
- Probes were run only on CPython 3.14.0. On 3.11 the error type for very long chains may differ, and older versions could segfault instead of raising. Re-run the probes on the pinned version.
- Whether Qwen2.5's tokenizer can emit more than 4,300 consecutive digits inside 2,048 tokens was not checked.

---

## 2. Should answers use each number exactly once, and how do other projects define correctness

### Takeaway
All three GRPO-style reference implementations (TinyZero, nano-aha-moment, GRPO-Zero) require the multiset of integers in the answer to equal the given numbers exactly, evaluate with restricted `eval`, use a 1e-5 tolerance, and reject an `= target` suffix because `=` is outside their character allowlist. Keep "all numbers exactly once" for comparability and because the dataset is built so that every sampled problem is solvable that way; the differences that do move accuracy numbers are answer extraction, the dot in the allowlist, test set and decoding.

### Cited Findings
- TinyZero `validate_equation` extracts integers with `re.findall(r'\d+', equation_str)` and returns `numbers_in_eq == available_numbers` on sorted lists, so each number exactly once. `evaluate_equation` uses the allowlist `r'^[\d+\-*/().\s]+$'` (note: dot and any whitespace allowed, `\d` not `[0-9]`) and `eval(equation_str, {"__builtins__": None}, {})`. `compute_score` returns 0 if no equation is extracted, `format_score=0.1` if the equation is invalid or wrong, and `score=1.0` if `abs(result - target) < 1e-5`. [SRC-summary with short quotes] — [TinyZero countdown.py](https://raw.githubusercontent.com/Jiayi-Pan/TinyZero/main/verl/utils/reward_score/countdown.py)
- TinyZero `extract_solution` splits on `"Assistant:"` or `"<|im_start|>assistant"`, then keeps only the last line (`solution_str.split('\n')[-1]`) and takes the last `<answer>(.*?)</answer>` match. An answer block that is not on the final line is not found. [SRC-summary] — [TinyZero countdown.py](https://raw.githubusercontent.com/Jiayi-Pan/TinyZero/main/verl/utils/reward_score/countdown.py)
- TinyZero has no `**` guard in that file as described; a power tower over the given numbers reaches eval. [SRC-summary; absence inferred from the description] — [TinyZero countdown.py](https://raw.githubusercontent.com/Jiayi-Pan/TinyZero/main/verl/utils/reward_score/countdown.py)
- nano-aha-moment `equation_reward_func` returns 1.0 only if the answer uses each given number exactly once, contains only allowed characters, and evaluates to the target within 1e-5. `format_reward_func` returns 1.0 for the full `<think>...</think>` then `<answer>...</answer>` structure with an answer made of digits, operators, parentheses, dots and whitespace, 0.5 if the structure is right but the answer has other characters. Total reward is format plus equation. [SRC-summary; the fetch tool declined to return the code verbatim] — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- GRPO-Zero / ThinkForge: first `<answer>` match in the whole response, allowlist without dot and without `\s` (space only), numbers exactly once, tolerance 1e-5, reward = `0.1 * format_reward + answer_reward`. [LOCAL-CODE] — `countdown_task.py`; [GRPO-Zero](https://github.com/policy-gradient/GRPO-Zero)
- Mini-R1 (Philipp Schmid): equation reward requires the numbers to match the available numbers exactly, each used once, only digits, operators, parentheses and whitespace, evaluation with restricted builtins, accept if `abs < 1e-5`. [SRC-summary of the blog] — [Mini-R1 blog](https://www.philschmid.de/mini-deepseek-r1)
- Reasoning Gym Countdown is a different task definition. Defaults: 4 to 6 numbers, values 1 to 100, targets 100 to 999. The prompt says "Provide your solution as a arithmetic expression (no '=' sign)." Scoring parses with sympy `parse_expr`, compares the sorted integer literals with the sorted source numbers, and returns 1.0 if the value is within 1e-6 of the target, 0.05 for a parseable but wrong answer, 0.01 for empty or unparseable. [SRC-summary] — [reasoning-gym countdown.py](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/games/countdown.py)
- The Reasoning Gym prompt text says each number is used "at most once" in the phrasing reported by the fetch, while the scorer compares the full sorted list, which enforces exactly once. I did not read the three prompt templates verbatim. [SRC-summary, partly unverified] — [reasoning-gym countdown.py](https://raw.githubusercontent.com/open-thought/reasoning-gym/main/reasoning_gym/games/countdown.py)
- ThinkForge's own prompt says "each number can only be used once", which literally permits leaving a number unused, while the checker demands all numbers. The README says the reward is given if the answer "uses each provided number exactly once". [LOCAL-CODE] — `countdown_task.py` lines 17-22, `README.md` line 132
- Dataset facts that bear on the rule: 23,003 of 490,364 rows contain a repeated number inside `nums` (so compare multisets, not sets); 17,567 rows have the target itself among the numbers; all 3,128 problems I solved by brute force (3,000 random rows plus the last 128) are solvable using every number exactly once. [RUN] — [Jiayi-Pan/Countdown-Tasks-3to4](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)

Differences that affect comparability:

| Aspect | TinyZero | nano-aha-moment | GRPO-Zero / ThinkForge | Reasoning Gym |
|---|---|---|---|---|
| Numbers | exactly once | exactly once | exactly once | exactly once in scorer |
| Tolerance | 1e-5 | 1e-5 | 1e-5 | 1e-6 |
| `=` suffix | rejected | rejected | rejected | prompt forbids it |
| Dot allowed in answer | yes | yes | no | sympy decides |
| Whitespace allowed | any `\s` | any whitespace | space only (plus one trailing newline by accident) | sympy decides |
| Which `<answer>` | last match, last line only | not verified | first match anywhere | n/a (whole answer) |
| Evaluator | eval | eval | eval (ThinkForge adds `**`, `//` guard) | sympy `parse_expr` |
| Problem sizes | 3 to 4 numbers | 3 to 4 numbers | 3 to 4 numbers | 4 to 6 numbers, targets 100 to 999 |

(Sources and labels as in the bullets above.)

### Inferences
- Keep "every number exactly once". It matches the three GRPO-style projects, and the measured solvability means the rule never makes a problem impossible on this dataset.
- Reject `= target`. Every reference rejects it, so accepting it would inflate numbers relative to others. For diagnosis only, the harness can count how many failures would pass if a trailing `= <target>` were stripped; report that as a separate "lenient" figure, never as the headline.
- The prompt wording ("can only be used once") and the checker ("must all be used") disagree. Changing the prompt changes the task for the model and breaks comparability with GRPO-Zero, so the cheap fix is to leave the prompt and state the rule in the README; if the prompt is changed, treat it as a new experiment.
- A dot in the allowlist (TinyZero, nano-aha-moment) is harmless in practice: any decimal literal changes the integer list found by `\d+` and fails the number check. So the dot difference should not move accuracy. [INFERENCE from the TinyZero description that `2.5` is split into 2 and 5]
- Reasoning Gym numbers are not comparable with Countdown-Tasks-3to4 numbers at all: more numbers, larger targets, different prompt.
- Strict rejection of unary sign is a deliberate departure from all eval-based checkers. Report how often it matters on real model output (section 3, agreement test) before deciding.

### Gaps
- nano-aha-moment's exact extraction regex and which `<answer>` match it uses were not read verbatim.
- Upstream GRPO-Zero `countdown_task.py` was not re-fetched; I rely on the fork header's statement of what changed.
- sympy `parse_expr` uses `eval` internally according to my memory of the sympy docs; not verified here, so I make no claim about Reasoning Gym's safety.

---

## 3. Unit tests for the checker

### Takeaway
Three layers: a fixed table of valid and invalid strings (45 cases below, all passing for the reference checker), a seeded random property test against a brute-force solver, and an agreement run against the old eval checker where every disagreement must fall into a named, expected category. On 300,000 random strings the new checker disagreed with the old one on 750 (0.25%), always old-accept/new-reject, and only for unary sign and trailing newline.

### Cited Findings
Case table that was run (expected result for the strict checker; "old" is the current ThinkForge function). [RUN] — code under test mirrors `countdown_task.py`; parser per [Python ast docs](https://docs.python.org/3/library/ast.html)

| Input | nums, target | Strict checker | Reason code | Old checker |
|---|---|---|---|---|
| `(1 + 2) * 3` | [1,2,3], 9 | accept | ok | accept |
| `3*(2+1)` | [1,2,3], 9 | accept | ok | accept |
| ` 1+2+3 ` (outer spaces) | [1,2,3], 6 | accept | ok | accept |
| `7/2*4` | [7,2,4], 14 | accept | ok | accept |
| `1/3*3` | [1,3,3], 1 | accept | ok | accept |
| `(5-2)/(1/3)` | [5,2,1,3], 9 | accept | ok | accept |
| `10/4*2 + 0` | [10,4,2,0], 5 | accept | ok | accept |
| 30 nested parens around `3+5` | [3,5], 8 | accept | ok | accept |
| `1+2` | [1,2,3], 3 | reject | wrong_numbers | reject |
| `1+2+3+3` | [1,2,3], 9 | reject | wrong_numbers | reject |
| `1+2+3` | [1,2,3], 7 | reject | wrong_value | reject |
| `2**3` | [2,3], 8 | reject | bad_operator | reject |
| `7//2` | [7,2], 3 | reject | bad_operator | reject |
| `7%2` | [7,2], 1 | reject | bad_char | reject |
| `-3+5` | [3,5], 2 | reject | bad_node:UnaryOp | **accept** |
| `5 - -3` | [3,5], 8 | reject | bad_node:UnaryOp | **accept** |
| `+3+5` | [3,5], 8 | reject | bad_node:UnaryOp | **accept** |
| `(3)(5)` | [3,5], 15 | reject | bad_node:Call | reject (plus SyntaxWarning) |
| `3(5)` | [3,5], 15 | reject | bad_node:Call | reject |
| `3 5` | [3,5], 35 | reject | syntax | reject |
| `03+5` | [3,5], 8 | reject | leading_zero | reject |
| `00+3+5` | [0,3,5], 8 | reject | leading_zero | **accept** |
| `3.0+5` | [3,5], 8 | reject | bad_char | reject |
| `3+5=8`, `3+5 = 8` | [3,5], 8 | reject | bad_char | reject |
| `5/0`, `5/(3-3)` | — | reject | div_by_zero | reject |
| `()` | [], 0 | reject | bad_node:Tuple | reject |
| empty, blank | — | reject | empty | reject |
| `3+5\n` | [3,5], 8 | reject | bad_char | **accept** |
| `(3+\n5)`, `3+5\t` | [3,5], 8 | reject | bad_char | reject |
| fullwidth `３+5`, Arabic-Indic `٣+5`, `3×5` | — | reject | bad_char | reject |
| `3+5 # c`, `3_0+5`, `1e1+5`, `0x10+5`, `3+5,`, `__import__('os')` | — | reject | bad_char | reject |
| `99999+1` | [99999,1], 100000 | reject | literal_too_big | accept |
| 60 nested parens (123 chars) | [3,5], 8 | reject | too_long | accept |
| `1+1+...` 61 terms (121 chars) | 61 ones, 61 | reject | too_long | accept |

- Result: 0 mismatches between expected and actual for the strict checker across all rows. [RUN]
- Agreement run: 300,000 strings from a seeded generator (random bracketed expressions over 3 or 4 numbers in 1..99; target equal to the true value about 70% of the time when it is an integer; half the strings then mutated by inserting, deleting or replacing one token from `** // - + space ( ) 0 = . \n % 1 * /`). Agreement 299,250 / 300,000; old positives 73,715, new positives 72,965. Disagreements: 636 "old accepts, new rejects" due to `UnaryOp` (example `+((83 + 64) - 4)`), 114 due to a trailing newline (example `37 - 43-41\n`). Zero cases where the new checker accepts and the old rejects. Run time 15.9 s. [RUN]
- Same run with `allow_unary=True` and a different seed: the only remaining disagreements were 119 trailing-newline cases. So with unary sign allowed and newline stripped the two checkers agreed on every generated string. [RUN]
- Property test against the solver in section 6: for 3,000 random legal expressions over numbers 1..30, the checker's exact value was always in the solver's reachable set (0 violations), the only rejection reason was `div_by_zero`, `check_expression(s, nums, value)` was true and `check_expression(s, nums, value + 1)` was false whenever the value was an integer. 9.9 s. [RUN]

### Inferences
- Suggested test file layout using only the standard library (`unittest`, or plain `assert` under pytest if pytest is already a dev dependency): `test_table` (the table above, parametrised), `test_limits` (length, nodes, literal size), `test_parser_failures` (201 parens, long unary chain, long `+` chain, null byte: each must return a reason and never raise), `test_agreement_with_old` (seeded, asserts the set of disagreement reasons is a subset of `{"bad_node:UnaryOp", "bad_char"}` and that there are no new-only accepts), `test_against_solver` (seeded).
- The old checker must be copied into the test file as a frozen reference function (as done in this session), not imported from `countdown_task.py`, so it survives the refactor. It includes the `**` guard, so it is safe to run on random strings; do not run the upstream version without that guard on random input.
- Property tests with a fixed `random.Random(seed)` avoid adding Hypothesis. If Hypothesis is acceptable as a dev-only dependency it gives shrinking, but it is not needed.
- The synthetic disagreement rate (0.25%) says nothing about real model output. The number that matters is the disagreement rate on saved generations: once any rollouts are logged, run both checkers over them and report the count per reason. A model that writes `-3 + 5` often would make the unary policy matter.
- Add one end-to-end test for `reward_function`: full response string in, dict out, including a response with two `<answer>` blocks and one with `<answer>` inside the think section, to pin down the extraction rule (first match today).

### Gaps
- No real model generations were available on this laptop, so the real-world disagreement rate between old and new checkers is unknown.
- The checker was not fuzzed with arbitrary Unicode beyond the listed cases; the allowlist makes that low risk.

---

## 4. Evaluation set construction: duplicates, leakage-free split, test set size

### Takeaway
The dataset has no exact duplicate rows but 40,794 rows (8.3%) repeat another row's problem under a permutation of the numbers, and the current positional split leaks: 15 of the last 128 rows have the same sorted numbers and target as a training row, and 48 of 128 share their number multiset with a training row. Split by a stable hash of a canonical key (sorted numbers, optionally plus target), keep one row per key in the test set, and use 1,000 to 2,000 test problems: at n = 128 the 95% interval is about ±8.5 points, at 1,000 about ±3.1, at 2,000 about ±2.2.

### Cited Findings
Dataset facts:

- 490,364 rows, one `train` split, columns `target` (int, 10 to 100) and `nums` (list of length 3 or 4: 240,632 rows with 3 numbers, 249,732 with 4). [DOC: Hub statistics endpoint, `partial: false`] — [datasets-server statistics](https://datasets-server.huggingface.co/statistics?dataset=Jiayi-Pan/Countdown-Tasks-3to4&config=default&split=train)
- Confirmed locally from the parquet: 490,364 rows, numbers range 1 to 99, targets 10 to 100, same length counts. [RUN] — [Jiayi-Pan/Countdown-Tasks-3to4](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)
- Exact duplicates (same ordered `nums`, same target): 0. [RUN] — same dataset
- Canonical duplicates (key = sorted `nums` plus target): 449,570 distinct keys, so 40,794 rows repeat an earlier problem. Group sizes: 412,780 keys appear once, 32,997 twice, 3,588 three times, 199 four times, 6 five times. [RUN] — same dataset
- Distinct number multisets ignoring target: 358,636; one multiset appears in up to 14 rows. [RUN] — same dataset
- Leakage of the positional split (test = last `test_size` rows, train = the rest), counting test rows whose canonical key also occurs in train, and test rows whose number multiset occurs in train with any target: [RUN] — same dataset; split rule from `countdown_task.py` lines 36-40

| test_size | same key in train | same multiset in train | distinct keys inside test |
|---|---|---|---|
| 100 | 11 | 34 | 100 |
| 128 (ThinkForge config) | 15 (11.7%) | 48 (37.5%) | 128 |
| 500 | 63 | 177 | 500 |
| 1,000 | 130 | 371 | 1,000 |
| 2,000 | 283 | 786 | 2,000 |

- TinyZero's split is also positional: train = rows 0 to 327,679, test = rows 327,680 to 328,703 (`--train_size` default 327680, `--test_size` default 1024), no shuffling, no de-duplication. [SRC-summary] — [TinyZero data_preprocess/countdown.py](https://raw.githubusercontent.com/Jiayi-Pan/TinyZero/main/examples/data_preprocess/countdown.py)
- On that TinyZero split, 107 of the 1,024 test rows have a canonical key that also occurs in its training range. [RUN] — same dataset
- nano-aha-moment holds out 500 examples with `train_test_split(test_size=500, seed=42)`; no de-duplication was described. [SRC-summary] — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- Mini-R1 shuffles with seed 42, keeps 50,000 samples and makes a 90/10 split; it reports no held-out evaluation. [SRC-summary] — [Mini-R1 blog](https://www.philschmid.de/mini-deepseek-r1)

GRPO-Zero PR #14:

- Title "feat: composable hook experiment framework + warmup_cosine LR scheduler + better dataset split&evaluation suite", author Alidadei, opened 6 July 2026, status open (5 commits, 65 changed files, no description, reviewed by Copilot only as far as the page shows). [SRC: PR page] — [GRPO-Zero PR #14](https://github.com/policy-gradient/GRPO-Zero/pull/14)
- Its `scripts/create_countdown_split_v2.py` groups rows by `(int(target), tuple(sorted(int(n) for n in nums)))`, shuffles the keys with `random.Random(seed)` (default seed 20260701), takes the first 1,000 keys as test, the next 500 as validation and the rest as train; test and validation keep one row per key (`rng.choice`), train keeps all permutations by default (`--train-policy all_permutations`, alternative `one_per_canonical`). It also builds an "order robustness" set: 200 test keys with up to 8 permutations each. Output is a JSON manifest of row indices. It is a seeded shuffle, not a hash, and contains no assertion of disjointness (disjointness holds by construction). [SRC-summary] — [create_countdown_split_v2.py at commit 68e4015](https://raw.githubusercontent.com/Alidadei/GRPO-Zero/68e401591432c703aaff1eef9bd157fbca7c9d4f/scripts/create_countdown_split_v2.py)
- The PR's `tests/verify_data_repeat.py` is about something else: it checks that resuming training without skipping batches replays the same first batches. It does not measure train/test overlap. [SRC-summary] — [verify_data_repeat.py at commit 68e4015](https://raw.githubusercontent.com/Alidadei/GRPO-Zero/68e401591432c703aaff1eef9bd157fbca7c9d4f/tests/verify_data_repeat.py)
- I could not see the PR's diff for `countdown_task.py` or its `tests/eval_*.py` files, so its evaluation decoding settings are unknown. [SRC: files tab loaded only four unrelated diffs] — [GRPO-Zero PR #14 files](https://github.com/policy-gradient/GRPO-Zero/pull/14/files)

Test set size (95% intervals computed with pure-Python Wilson and Clopper-Pearson code, validated against textbook values: Clopper-Pearson for 5/10 gives [0.1871, 0.8129]; for 0/10 the upper limit equals 1 - 0.025^(1/10) = 0.3085): [RUN] — formulas as in [Binomial proportion confidence interval, Wikipedia](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval) (page not fetched; formulas from MEMORY, numerically validated)

| n | accuracy | standard error | Wilson 95% | Clopper-Pearson 95% |
|---|---|---|---|---|
| 128 | 10% | 2.7 pp | 6.0 to 16.6 | 5.5 to 16.7 |
| 128 | 30% | 4.0 pp | 22.5 to 38.1 | 21.9 to 38.4 |
| 128 | 50% | 4.4 pp | 41.5 to 58.5 | 41.0 to 59.0 |
| 128 | 60% | 4.3 pp | 51.5 to 68.2 | 51.1 to 68.7 |
| 500 | 10% | 1.3 pp | 7.7 to 12.9 | 7.5 to 13.0 |
| 500 | 30% | 2.1 pp | 26.1 to 34.2 | 26.0 to 34.2 |
| 500 | 50% | 2.2 pp | 45.6 to 54.4 | 45.5 to 54.5 |
| 500 | 60% | 2.2 pp | 55.6 to 64.2 | 55.6 to 64.3 |
| 1,000 | 10% | 0.9 pp | 8.3 to 12.0 | 8.2 to 12.0 |
| 1,000 | 30% | 1.4 pp | 27.2 to 32.9 | 27.2 to 32.9 |
| 1,000 | 50% | 1.6 pp | 46.9 to 53.1 | 46.9 to 53.1 |
| 1,000 | 60% | 1.5 pp | 56.9 to 63.0 | 56.9 to 63.1 |
| 2,000 | 10% | 0.7 pp | 8.8 to 11.4 | 8.7 to 11.4 |
| 2,000 | 30% | 1.0 pp | 28.0 to 32.0 | 28.0 to 32.1 |
| 2,000 | 50% | 1.1 pp | 47.8 to 52.2 | 47.8 to 52.2 |
| 2,000 | 60% | 1.1 pp | 57.8 to 62.1 | 57.8 to 62.2 |

- Smallest difference between two independent accuracy estimates near 50% detectable with 80% power at alpha 0.05 (normal approximation, (1.96 + 0.84) * sqrt(2 * 0.25 / n)): 17.5 pp at n = 128, 8.9 pp at 500, 6.3 pp at 1,000, 4.4 pp at 2,000. Paired tests on the same problems (section 7) do better. [RUN of the formula; formula from MEMORY]

Reference code (tested):

```python
import hashlib, math

def canonical_key(nums, target=None):
    key = ",".join(str(n) for n in sorted(int(x) for x in nums))
    return key if target is None else f"{key}|{int(target)}"

def stable_hash(key, salt="thinkforge-countdown-v1"):
    return int.from_bytes(hashlib.sha256(f"{salt}|{key}".encode()).digest()[:8], "big")

# test = the N keys with the smallest hash; one row per key; train = rows whose key is not in test
def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
```

- A threshold version of the hash split (hash fraction below 2000 / 449,570) produced 2,019 distinct test keys covering 2,206 rows in 1.0 s on this laptop, which is why "take the N smallest hashes" is the better way to get an exact size. [RUN] — same dataset
- Clopper-Pearson without scipy needs the binomial CDF in log space: a direct `math.comb(n, i) * p**i * (1-p)**(n-i)` raised `OverflowError: int too large to convert to float` at n = 2,000; using `math.lgamma` fixed it. [RUN]

### Inferences
- Recommended split: hash the sorted number multiset alone (not multiset plus target). That makes train and test disjoint in both senses measured above, so the model has never trained on the same numbers with a different target either. It costs nothing with 358,636 multisets available. If comparability with PR #14 matters more, use its key (multiset plus target); say which one was used.
- Take the N smallest-hash keys as test, a further M as a small validation set for in-training monitoring, keep exactly one row per key in test and validation (pick the row with the smallest row index for determinism), and drop every training row whose key is in test or validation. Write a manifest (salt, N, list of keys or row indices, dataset file SHA-256) and commit it.
- Do not use Python's built-in `hash()` for the split. String hashing is randomised per process unless `PYTHONHASHSEED` is set; `hashlib` is stable across machines and versions. [MEMORY for the randomisation; the hashlib route is what was run]
- Add a test that asserts the three key sets are pairwise disjoint and that the test set has no repeated key. PR #14 relies on construction only.
- Size: the README's own target of "at least 1,000 de-duplicated held-out problems" gives ±3.1 pp at worst; 2,000 gives ±2.2 pp and enough rows per stratum (roughly 1,000 per number count). Use Wilson as the default interval; it is close to Clopper-Pearson at these sizes and simpler. Evaluating every 10 steps on 1,000 to 2,000 problems is too costly, so keep a small monitoring subset (for example 128 to 256 problems drawn from the validation keys) for the training loop and run the full test set only on saved checkpoints.
- The current `eval_interval: 10` curve on 128 leaked, sampled problems has a per-point 95% interval of about ±8.5 pp; wiggles smaller than that are noise.
- Whether the leak inflated past numbers is unknown but probably small after 500 steps: 500 steps * 32 questions = 16,000 training problems out of about 490,000, so most leaked test keys were never actually seen in a short run. The leak matters for full-epoch runs and for the credibility of the report. [INFERENCE from `config.yaml` `max_steps: 500`, `num_questions_per_batch: 32`]

### Gaps
- PR #14's evaluation scripts and its changes to `countdown_task.py` were not visible, so I cannot say what test size, decoding or metrics it uses beyond the split script.
- I found no dataset card statement about how the dataset was generated or whether duplicates were intended; the card itself was not fetched, only the statistics endpoint and the parquet file.
- GPU time per evaluated problem is unknown on the student's hardware, so the monitoring-subset size is a judgement call.

---

## 5. Decoding for evaluation

### Takeaway
ThinkForge currently evaluates by sampling at temperature 1 with no top-p, one sample per problem, with an unseeded draw from the same global RNG that training uses. Make the headline number greedy pass@1 (deterministic, cheap, one pass), and report sampled pass@1 at temperature 1 (the training distribution) and pass@k as secondary numbers with seeds; count unfinished generations as wrong and report their rate.

### Cited Findings
- ThinkForge `rollout` picks tokens with `torch.softmax(logits[:, -1])` then `torch.multinomial(probs, num_samples=1)`: temperature 1, no top-p, no top-k, and no `generator` argument, so it draws from the global RNG. [LOCAL-CODE] — `thinkForge.py` lines 61-64
- `evaluate` calls the same `rollout` with `num_answer_per_question=1`, `max_gen_len = config max_gen_len * 2` (2,048 with the current config), batch size `batch_size // 2` (128), on the last `test_size` rows, and returns the mean `answer_reward`. It creates a `torch.Generator` but only passes it to the `DataLoader`, which has `shuffle=False`, so the generator has no effect. [LOCAL-CODE] — `train.py` lines 22-53
- The global seed is set once (`torch.random.manual_seed(1337)`) and evaluation runs inside the training loop every `eval_interval` steps. [LOCAL-CODE] — `train.py` lines 69, 163-166; `config.yaml`
- Unfinished generations are still scored: `reward_function` runs on whatever text exists, and `answer_reward_function` uses the first `<answer>...</answer>` found anywhere, so a truncated or rambling response with one complete answer block counts as correct for evaluation even though it would not earn the full format reward. `Episode.is_finished` is recorded but not used by `evaluate`. [LOCAL-CODE] — `thinkForge.py` lines 82-110, `countdown_task.py` lines 121-126, `train.py` line 52
- nano-aha-moment evaluates on its 500 held-out examples every 25 iterations with temperature 0.3, `n=1`, `max_tokens=MAX_RESPONSE_TOKENS` (default 1,024), stop at EOS, no top-p or top-k for evaluation; training samples at temperature 1.0 with top-p 0.999. Its default model is `Qwen/Qwen2.5-3B` (base, not Instruct). [SRC-summary] — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- nano-aha-moment's README lists "Full evaluation suite" as an unchecked to-do and describes its released model as "~60% Accuracy on CountDown Task". [SRC-summary of README] — [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment)
- Mini-R1 states max prompt length 256 and max completion length 1,024; sampling temperature and top-p are not stated, and its success rates (about 25% at step 100, 40% at step 200, "50% success rate for solving the equation" at step 450) come from training observations rather than a held-out protocol. [SRC-summary] — [Mini-R1 blog](https://www.philschmid.de/mini-deepseek-r1)
- ms-swift's GRPO tutorial with Qwen2.5-3B-Instruct on Countdown reports "The final task success rate is around 50%". [search-result snippet only, page not opened] — [ms-swift GRPO best practices](https://swift.readthedocs.io/en/v4.4/BestPractices/GRPO.html)
- "A Sober Look" measured that temperature (0 to 1) changes accuracy by up to about 15 points and top-p by up to about 8 points on its math benchmarks, and that cutting `max_new_tokens` lowers accuracy; it recommends: "Tune hyperparameters (such as temperature and top_p) separately for each model" and then fix them, and found "Omitting templates leads to performance drops, particularly for instruction-tuned models." [PAPER, HTML v2 summary with quotes] — [arXiv 2504.07086v2](https://arxiv.org/html/2504.07086v2)
- Same paper: RL-trained models showed a small diversity collapse, with pass@1 gains generally accompanied by lower pass@k. That is a reason to report both. [PAPER summary] — [arXiv 2504.07086v2](https://arxiv.org/html/2504.07086v2)

### Inferences
- Because evaluation and training share one global RNG stream, each evaluation call consumes random numbers and shifts every later training sample. Changing `eval_interval` or `test_size` therefore changes the training trajectory, and "the same seed" does not give the same run. Fix: give evaluation its own `torch.Generator(device=...)`, re-seeded to a fixed value at the start of every evaluation, and pass it into `torch.multinomial(..., generator=g)`. Then the same checkpoint always gets the same sampled score and training is unaffected by evaluation. [INFERENCE from the code read; not executed, no GPU]
- Minimal change to `rollout`: add `temperature: float = 1.0` and `generator=None`; if `temperature == 0` use `torch.argmax(logits[:, -1], dim=-1)`, else `softmax(logits / temperature)` and sample with the generator. Keep the default equal to today's behaviour so training is unchanged. [INFERENCE; sketch, untested]
- Headline metric: greedy pass@1. It has no sampling noise, so two checkpoints differ only through the weights, and paired tests are clean. Caveat: greedy decoding of bfloat16 logits can still differ between GPUs or batch sizes when two tokens are nearly tied, so record hardware, dtype and batch size. The Sober Look paper reports hardware-induced differences even with fixed settings. [INFERENCE plus PAPER]
- Secondary metrics: (a) sampled pass@1 at temperature 1, averaged over at least 3 decoding seeds, because that is the distribution GRPO optimises and it is what the old numbers measured; (b) pass@k for k such as 4 or 8 at temperature 1 (problem counted solved if any of k samples is correct). If n samples per problem are drawn, the unbiased estimator of pass@k for a problem with c correct samples is 1 - C(n-c, k) / C(n, k). [MEMORY: estimator from the Codex paper, Chen et al. 2021, arXiv 2107.03374, not re-fetched]
- A low-temperature number (nano-aha-moment's 0.3) is only worth adding if a direct comparison with that project is wanted; say so explicitly because its model (base), split and checker details differ.
- Generation length: use one fixed limit for all evaluation and state it. The current 2,048 for evaluation versus 1,024 in training lets evaluation credit answers the training reward could never have seen; either is defensible, but report the fraction of generations that hit the limit and the fraction not finished with EOS.
- Two accuracy definitions to compute from the same generations: "strict" = finished with EOS and `format_reward == 1.0` and checker passes; "lenient" = checker passes on the first `<answer>` block (today's definition). Headline whichever is chosen, show both. The gap between them is itself informative.
- Save every generation (problem key, prompt, text, token count, finished flag, reason code) to a JSONL file per checkpoint. All later statistics, re-scoring with a changed checker, and paired tests then need no GPU.

### Gaps
- TinyZero's validation decoding settings (they live in its verl config) were not read. Unknown.
- No published Countdown RL paper's evaluation protocol was read in this session, so "what papers use" is unanswered beyond the repos above.
- The proposed `rollout` change was not executed (no GPU, no model weights on this laptop).
- Whether greedy decoding is bit-stable across batch sizes in this codebase's KV-cache implementation was not tested.

---

## 6. Stratified reporting and a brute-force solver

### Takeaway
Report accuracy separately for 3-number and 4-number problems, for problems solvable with addition and subtraction only versus those that need multiplication or division, and by a solver-based difficulty bucket. A 40-line memoised recursive solver over `Fraction` values is enough: about 26 to 36 ms per problem in pure Python on this laptop, so annotating a 2,000-problem test set takes about a minute.

### Cited Findings
- Measured on 3,000 random dataset rows (seed 0): all 3,000 solvable using every number once; 1,474 have 3 numbers and 1,526 have 4; 1,589 (53%) are solvable with `+` and `-` only; 1,411 (47%) need `*` or `/`; 484 (16%) cannot be solved without `*`; 830 (28%) cannot be solved without `/`. [RUN] — [Jiayi-Pan/Countdown-Tasks-3to4](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)
- By number count in that sample: 3 numbers, 1,045 of 1,474 (71%) add/sub only, 229 need division, 347 have exactly one solution path; 4 numbers, 544 of 1,526 (36%) add/sub only, 601 need division, 179 have exactly one solution path. Median solution-path count 5 for 3 numbers and 7 for 4; overall range 1 to 106. [RUN] — same dataset
- The current 128-row test set: 60 three-number and 68 four-number problems; 68 add/sub only, 60 need `*` or `/`, 33 need `/`; all solvable. Per-stratum counts this small give intervals of roughly ±12 pp. [RUN for counts; INFERENCE for the interval width from the Wilson table] — same dataset
- Solver speed: 26.4 ms per problem on the 3,000-row sample (79.3 s total) and 36.0 ms on the 128-row set, including four reachable-set computations and one path count per problem, CPython 3.14.0. [RUN]
- Hub statistics confirm the roughly even split of list lengths over the whole dataset (49.1% length 3, 50.9% length 4). [DOC] — [datasets-server statistics](https://datasets-server.huggingface.co/statistics?dataset=Jiayi-Pan/Countdown-Tasks-3to4&config=default&split=train)

Reference solver (tested; soundness checked against the checker in section 3):

```python
from fractions import Fraction
from functools import lru_cache

@lru_cache(maxsize=None)
def _reach(vals, ops):
    """vals: sorted tuple of Fractions. Set of values using every element exactly once."""
    if len(vals) == 1:
        return frozenset(vals)
    out = set()
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            a, b = vals[i], vals[j]
            rest = vals[:i] + vals[i + 1:j] + vals[j + 1:]
            cands = set()
            if "+" in ops: cands.add(a + b)
            if "*" in ops: cands.add(a * b)
            if "-" in ops: cands.update((a - b, b - a))
            if "/" in ops:
                if b != 0: cands.add(a / b)
                if a != 0: cands.add(b / a)
            for c in cands:
                out |= _reach(tuple(sorted(rest + (c,))), ops)
    return frozenset(out)

def reachable(nums, ops="+-*/"):
    return _reach(tuple(sorted(Fraction(int(n)) for n in nums)), ops)

def profile(nums, target):
    t = Fraction(int(target))
    solvable = t in reachable(nums)
    add_sub = t in reachable(nums, "+-")
    return {"n": len(nums), "solvable": solvable, "add_sub_only": add_sub,
            "needs_mul_or_div": solvable and not add_sub,
            "needs_mul": solvable and t not in reachable(nums, "+-/"),
            "needs_div": solvable and t not in reachable(nums, "+-*")}
```

- The "solution paths" count used above is the number of distinct reduction sequences (repeatedly replace two values by one result until the target remains), with `a+b`/`b+a` and `a*b`/`b*a` counted once. It over-counts expressions such as `(a+b)+(c+d)` once per order of forming the inner sums, so it is a difficulty proxy, not a count of distinct expressions. Same recursion as `_reach` but summing counts instead of unioning sets. [RUN; definition is mine]

### Inferences
- Why combine-two-and-recurse is complete: any expression tree over the numbers can be evaluated bottom-up by repeatedly combining two operands, so the recursion visits every bracketing and ordering; intermediate values must stay exact fractions because the task allows division. [INFERENCE; consistent with 0 violations in the 3,000-expression soundness test]
- Cost is fixed and small: for 4 numbers at most 6 pairs * 6 results, then 3 pairs * 6, then 1 pair * 6 = 3,888 leaves before memoisation. Sorting the tuple before recursing makes `lru_cache` hit often. No need for anything cleverer at this size; for 6 numbers (Reasoning Gym sizes) it would need pruning.
- Annotate only the test and validation sets (cache by canonical key in the manifest), not all 490,364 rows: the whole dataset would take roughly 3.5 hours at 26 ms per row. [INFERENCE from the measured rate]
- Suggested report table: rows = all, 3 numbers, 4 numbers, add/sub only, needs `*` or `/`, needs `/`, one solution path, 2 to 5 paths, more than 5 paths; columns = n, correct, accuracy, Wilson 95% interval. With 2,000 test problems each main stratum has several hundred rows; with 128 they are too small to interpret.
- The solver doubles as a data check: assert every test problem is solvable before any GPU time is spent, and use it in the checker's property test.
- "Needs division" is the stratum most likely to expose a model that only learned add/subtract search; 28% of problems fall in it, so it is large enough to report.

### Gaps
- The solver was run on a 3,000-row sample plus the last 128 rows, not on the full dataset, so "every problem is solvable" is established only for those 3,128 rows.
- I did not find an external reference that defines Countdown difficulty by solution count for this dataset; the bucket boundaries are a suggestion.
- No source was consulted for how other repos stratify; none of the ones read report stratified accuracy.

---

## 7. Statistical reporting across seeds and between models

### Takeaway
Separate three sources of noise and report each: test-set sampling (Wilson interval per accuracy), decoding randomness (several decoding seeds, or greedy), and training-seed variance (at least 3 training seeds, 5 if affordable, with every seed's number shown). Compare two checkpoints on the same problems with an exact McNemar test or a paired bootstrap; these say which checkpoint is better, not which method is better, which needs multiple training seeds.

### Cited Findings
- Sober Look, seeds: on small benchmarks pass@1 standard deviation across seeds was 5 to 15 points; "A change in just one question shifts Pass@1 by 2.5–3.3 percentage points" on a 30-question set. [PAPER] — [arXiv 2504.07086v2](https://arxiv.org/html/2504.07086v2)
- Sober Look, recommendation: "For small benchmarks (e.g., AIME'24), run evaluations with at least 30 random seeds"; its own standardised runs used 10 seeds for the small sets and 3 for larger ones as "a practical compromise between rigor and computational cost". It reports mean and standard deviation and uses paired t-tests and Wilcoxon signed-rank tests. [PAPER summary with quotes] — [arXiv 2504.07086v2](https://arxiv.org/html/2504.07086v2)
- Sober Look, hardware and software: "Hardware and software variations introduce irreducible noise into evaluations"; the same model differed by up to 8 points across clusters on a 30-question benchmark. It recommends releasing code, prompts and model outputs. [PAPER] — [arXiv 2504.07086v2](https://arxiv.org/html/2504.07086v2)
- Sober Look, headline finding: many reported RL gains on small reasoning benchmarks were within noise once evaluation was standardised. [PAPER abstract summary] — [arXiv 2504.07086](https://arxiv.org/abs/2504.07086)
- Agarwal et al. 2021 ("Deep Reinforcement Learning at the Edge of the Statistical Precipice", NeurIPS 2021 Outstanding Paper): with only a few training runs, statistical uncertainty cannot be ignored; advocates "reporting interval estimates of aggregate performance", performance profiles, and "more robust and efficient aggregate metrics, such as interquartile mean scores". [PAPER abstract] — [arXiv 2108.13264](https://arxiv.org/abs/2108.13264)
- The same paper's stratified bootstrap confidence intervals and the `rliable` library are from my memory of the paper body; the abstract page does not mention them. [MEMORY, unverified here] — [arXiv 2108.13264](https://arxiv.org/abs/2108.13264)
- Henderson et al. 2018 ("Deep Reinforcement Learning that Matters", AAAI 2018): "Reproducing results for state-of-the-art deep RL methods is seldom straightforward"; "Without significance metrics and tighter standardization of experimental reporting, it is difficult to determine whether improvements" are meaningful. [PAPER abstract] — [arXiv 1709.06560](https://arxiv.org/abs/1709.06560)
- Henderson et al.'s demonstration that two groups of 5 seeds of the same algorithm can look like different methods is from my memory of the paper body. [MEMORY, unverified here] — [arXiv 1709.06560](https://arxiv.org/abs/1709.06560)
- Exact McNemar test implemented in pure Python and validated: for discordant counts b = 10, c = 2 it returns 0.03857, equal to the two-sided binomial tail 2 * 79 / 4096. [RUN; test definition from MEMORY] — [McNemar's test, Wikipedia](https://en.wikipedia.org/wiki/McNemar%27s_test) (not fetched)
- Demonstration on synthetic paired data (1,000 problems, accuracies 59.7% and 55.1%, discordant pairs 103 and 57): exact McNemar p = 0.0003; paired bootstrap 95% interval for the difference 2.2 to 7.0 points. The unpaired detectable difference at n = 1,000 is about 6.3 points, so pairing found a 4.6-point gap that an unpaired comparison would likely miss. [RUN]

Reference code (tested):

```python
import math, random

def mcnemar_exact(b, c):
    """b: A right and B wrong; c: A wrong and B right. Two-sided exact p-value."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

def paired_bootstrap(a, b, n_boot=10000, seed=0):
    """a, b: 0/1 lists on the same problems. Returns (diff, lo, hi) for mean(a) - mean(b)."""
    r = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    stats = sorted(sum(d[r.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(d) / n, stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]
```

### Inferences
- Reporting template for one configuration: per training seed, greedy accuracy with Wilson interval; then across seeds the mean, the sample standard deviation (divide by S - 1; `numpy.std` defaults to dividing by S, so pass `ddof=1`), the minimum and maximum, and S itself. With 3 seeds a standard deviation is a rough guide only; listing all three numbers is more honest than a ± alone.
- For a method comparison (for example with and without a change to GRPO), each method needs its own set of training seeds evaluated on the same test set. A simple and defensible interval is a bootstrap that resamples seeds within each method and problems jointly (resample problem indices once per replicate and apply them to every seed's 0/1 vector). That is the two-level version of rliable's stratified bootstrap applied to a single task. [INFERENCE]
- IQM and performance profiles from rliable are designed for many tasks with normalised scores. With one task and a 0/1 metric they add little; the transferable advice is "interval estimates, not point estimates, and show the spread over runs".
- McNemar and the paired bootstrap treat the two checkpoints as fixed and quantify only test-problem sampling. A significant result means "this checkpoint beats that checkpoint on this problem distribution". It does not account for training-seed luck, which Henderson et al. and the Sober Look paper identify as the larger trap.
- For sampled decoding, average each problem's correctness over the decoding seeds first, then bootstrap over problems; do not treat seed-by-problem cells as independent samples, or the interval will be too narrow.
- Checkpoint selection: if the best of many checkpoints is picked using the test set, the reported number is biased upward. Pick on the validation keys, report on the test keys. With evaluation every 10 steps on 128 problems, the maximum of 50 noisy points can easily sit 5 to 10 points above the true value. [INFERENCE from the n = 128 interval]
- Minimum disclosure list drawn from the three papers: model and revision, prompt text including the prefill, checker version and policy flags, split manifest hash, decoding settings, max new tokens, dtype, GPU model, library versions, number of training seeds and decoding seeds, and the saved generations.

### Gaps
- The bodies of Agarwal et al. and Henderson et al. were not re-read; only their abstract pages were fetched. Details beyond the abstracts are flagged as memory.
- The final quarter of the Sober Look HTML (about 33,000 characters) was not read.
- I did not fetch a statistics reference for McNemar or Wilson; the implementations were validated numerically instead.
- How many training seeds are affordable depends on GPU cost, which is outside this note.

---

## 8. Base-model baseline for Qwen2.5-3B-Instruct

### Takeaway
Evaluate the untrained model through exactly the same path as a trained checkpoint: same chat template, same system and user text, same prefilled "Let me solve this step by step.\n<think>", same decoding, same token limit, same checker, same test manifest. Report format compliance and truncation next to accuracy, plus one clearly labelled diagnostic variant, because a base model's failures are often format failures. I found no published zero-shot Countdown number for Qwen2.5-3B-Instruct; it has to be measured.

### Cited Findings
- ThinkForge builds the prompt as `chat_template.render(messages, add_generation_prompt=True) + "Let me solve this step by step.\n<think>"`, with the system message "You are a helpful assistant. You first think about the reasoning process in your mind and then provide the user with the answer." and a user message that ends with the example `<answer> (1 + 2) / 3 </answer>`. The model's output therefore starts inside the think block. [LOCAL-CODE] — `countdown_task.py` lines 13-23 and 51-60, `tokenizer.py` lines 26-32
- The format reward is computed on `"<think>" + response`, restoring the prefilled tag, and full format credit needs `^<think>.*?</think>\n<answer>.*?</answer>$` after stripping the end token. [LOCAL-CODE] — `countdown_task.py` lines 85-112 and 165
- The generation loop stops a row when it emits `tokenizer.eos_token` taken from `tokenizer_config.json`. [LOCAL-CODE] — `thinkForge.py` lines 28-29 and 72-75, `tokenizer.py` lines 21-22
- TinyZero uses the same prefill for its Qwen-instruct template (`<|im_start|>assistant\nLet me solve this step by step.\n<think>`) with the plainer system message "You are a helpful assistant." [SRC-summary] — [TinyZero data_preprocess/countdown.py](https://raw.githubusercontent.com/Jiayi-Pan/TinyZero/main/examples/data_preprocess/countdown.py)
- nano-aha-moment also prefills the assistant turn with "Let me solve this step by step.\n<think>", but its default model is the base `Qwen/Qwen2.5-3B`, not the Instruct model. [SRC-summary] — [nano_r1_script.py](https://raw.githubusercontent.com/McGill-NLP/nano-aha-moment/main/nano_r1_script.py)
- Published baselines: none found for untrained Qwen2.5-3B-Instruct on this dataset. Mini-R1 reports no baseline; nano-aha-moment's README gives only the trained "~60%"; the ms-swift tutorial gives only a final "around 50%". [SRC-summary / search snippet] — [Mini-R1 blog](https://www.philschmid.de/mini-deepseek-r1); [nano-aha-moment](https://github.com/McGill-NLP/nano-aha-moment); [ms-swift GRPO best practices](https://swift.readthedocs.io/en/v4.4/BestPractices/GRPO.html)
- A Stanford CS224R project report is described in search results as finding 0% holdout accuracy for an untrained Qwen2-0.5B-Instruct; that is a much smaller, older model and I did not open the PDF. [search-result snippet only, unverified] — [CS224R project report](https://cs224r.stanford.edu/projects/pdfs/cs224r_project_final_report__1_.pdf)
- A 2026 arXiv paper is described in search results as reaching reward about 0.57 with PPO and GRPO after 250 steps from Qwen-2.5-3B on Countdown; no pre-training number in the snippet. [search-result snippet only, unverified] — [arXiv 2601.10825](https://arxiv.org/pdf/2601.10825)
- Sober Look: omitting the chat template lowers accuracy, most for instruction-tuned models, and prompt wording can shift results. This is the reason to keep the template and prompt identical between baseline and trained runs. [PAPER] — [arXiv 2504.07086v2](https://arxiv.org/html/2504.07086v2)

### Inferences
- The fair baseline is step 0 of the same pipeline: load the pretrained weights with `Transformer.from_pretrained`, call the same evaluation function, and write the same JSONL. Add a `--checkpoint none` (or `--step 0`) path to the eval script rather than a separate baseline script, so the two can never drift apart.
- Report for the baseline, and for every checkpoint: strict accuracy, lenient accuracy, fraction with full format, fraction with any `<answer>` block, fraction finished with EOS, fraction hitting the token limit, mean generated tokens, and the checker reason-code histogram. A base model may fail mostly through `bad_char` (for example writing `= 24` or words inside the tags) or missing tags; that is a different story from `wrong_value`.
- One diagnostic variant is worth running and labelling as such: the base model without the prefill (plain chat template, same system and user text), scored with a lenient extractor that also strips a trailing `= <number>`. If the base model scores much higher there, part of what training "learns" is the output format, and the write-up should say so. Do not mix this number with the headline.
- Use the same decoding for baseline and trained models (greedy headline; temperature-1 sampling with the same decoding seeds as secondary). Sober Look's advice to tune temperature per model is aimed at leaderboard comparisons between different model families; for a before/after comparison of one model, identical settings are the cleaner control. [INFERENCE]
- Give the baseline the same token budget as the trained model. An untrained Instruct model may be verbose inside the think block and hit the limit more often; that shows up in the truncation rate and is part of the honest baseline, not something to hide by raising the limit only for the baseline.
- Because the baseline accuracy may be low, use Wilson intervals (they behave well near 0%) and note that at 0 of n correct the upper limit is z^2 / (n + z^2), about 3.84 / n, for 95% (Wilson) rather than zero: 0 of 1,000 still allows about 0.4%. [INFERENCE from the Wilson formula; the 0/10 case was computed as 27.8%]
- Without a GPU, the harness can still be verified end to end on this laptop: unit-test the checker, solver, split and statistics as above; then feed the evaluation code a fake `rollout` that returns scripted responses (a perfect answer, a wrong value, a missing tag, a truncated response) and assert the metrics and JSONL come out as expected. Only the generation step needs the GPU.

### Gaps
- No verified published zero-shot Countdown accuracy for Qwen2.5-3B-Instruct was found. The two leads (CS224R report, arXiv 2601.10825) are search snippets I did not open.
- I did not verify what `eos_token` is in the Qwen2.5-3B-Instruct `tokenizer_config.json` (the model files are not on this laptop), so I cannot confirm that generation stops at the end-of-turn token for the base model.
- How the untrained model actually behaves with the prefill (verbosity, format compliance) could not be measured here; it is the first thing to measure once a GPU is available.
- TinyZero's and GRPO-Zero's READMEs were not searched for baseline numbers; ThinkForge's README contains none.
