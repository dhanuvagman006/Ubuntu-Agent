# Venable

**Venable is an AI Operating Agent** — a desktop agent that *operates* the
computer through a safety-gated tool loop, rather than only chatting. Give it a
goal; it plans actions, runs each one through a safety guard, executes it,
observes the result, and iterates until the goal is met.

```
plan ─▶ safety-gate ─▶ execute ─▶ observe ─▶ (repeat) ─▶ done
```

## Install

```bash
pip install -e .            # core (no external deps)
pip install -e ".[llm]"     # + Anthropic-backed planner
pip install -e ".[gui]"     # + real screen capture (mss) and input (pyautogui)
pip install -e ".[dev]"     # + pytest
```

## Use it

```bash
# A goal is a tiny task script — one action per line.
venable --yes "
write status.txt :: Venable is operational
run echo hello && ls -la
read status.txt
list .
"
```

Task-script verbs: `list [PATH]`, `read PATH`, `write PATH :: CONTENT`,
`run COMMAND`, `screenshot [PATH]`, `delete PATH`, `click X Y [button]`,
`move X Y`, `type TEXT`, `key NAME`, `hotkey a,b,c`, `wait SECONDS`, `done`.
Lines starting with `#` are comments.

Add `--audit path.jsonl` to record every action, its safety verdict, and its
result as JSON Lines.

Use a model instead of the rule parser with `--planner llm` (needs
`ANTHROPIC_API_KEY` and the `llm` extra).

## Architecture

| Module | Responsibility |
| --- | --- |
| `venable.types` | Plain dataclasses: `ToolCall`, `Observation`, `Step`, `AgentResult`, `Risk` |
| `venable.config` | Config + workspace sandbox (env-overridable via `VENABLE_*`) |
| `venable.tools` | `shell`, file ops, `screenshot`, and input: `click`/`move_mouse`/`type_text`/`press_key`/`hotkey`/`wait` |
| `venable.safety` | Risk classification, blocked-pattern denylist, confirmation gating |
| `venable.planner` | `ScriptedPlanner`, `RuleBasedPlanner`, `LLMPlanner` |
| `venable.agent` | The perceive/plan/gate/act loop |
| `venable.audit` | JSONL audit trail of every action, verdict, and observation |
| `venable.cli` | `venable` command-line entry point |

Input tools (mouse/keyboard) and screen capture use a **pluggable backend**:
they auto-detect a real backend (`pyautogui`/`mss`) when a display is present,
degrade to a clear "unavailable" observation when headless, and accept an
injected backend for testing.

## Safety model

Every action is classified (`safe` / `low` / `medium` / `high`) and checked
before execution:

- **Blocked patterns** — e.g. `rm -rf /`, fork bombs, `mkfs`, raw device writes
  — are refused outright and cannot be approved.
- **Workspace confinement** — file and path actions may not escape the
  configured workspace directory.
- **Confirmation gating** — `medium`/`high` actions require approval via a
  callback (interactive prompt in the CLI). Denied by default when no human is
  wired in, so the agent is safe-by-default.
- **Dry-run** — `--dry-run` simulates side effects without performing them.

## Extending

Add a capability by subclassing `Tool`:

```python
from venable.tools.base import Tool
from venable.types import Observation

class OpenURLTool(Tool):
    name = "open_url"
    def run(self, url: str = "", **_) -> Observation:
        ...  # do the thing
        return Observation(tool=self.name, ok=True, output=f"opened {url}")
```

Register it in a `ToolRegistry` and hand that to the `Agent`.

## Tests

```bash
python -m pytest --cov=venable
```

## License

MIT — see [LICENSE](LICENSE).
