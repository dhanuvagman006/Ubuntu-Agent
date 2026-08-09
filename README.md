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
| `venable.tools` | `shell`, file ops, `screenshot`, `find_on_screen`, and input: `click`/`move_mouse`/`type_text`/`press_key`/`hotkey`/`wait` |
| `venable.safety` | `PermissionBroker` (mandatory chokepoint) + `SafetyGuard` (risk/kill-switch/policy) |
| `venable.planner` | `ScriptedPlanner`, `RuleBasedPlanner`, `ReactivePlanner`, `LLMPlanner` |
| `venable.agent` | The perceive/plan/gate/act loop, with retry/recovery and emergency-stop halt |
| `venable.killswitch` | Global thread-safe emergency stop |
| `venable.world_state` | Thread-safe store of latest perception + recent observations |
| `venable.audit` | JSONL audit trail of every action, verdict, and observation |
| `venable.cli` | `venable` command-line entry point |

### Permission broker

All execution flows through one mandatory chokepoint. The agent never runs a
tool itself; it hands every call to the `PermissionBroker`, which consults — in
order — the kill switch, risk classification, and policy (blocked patterns,
workspace confinement, confirmation) via the `SafetyGuard`, and only then runs
the tool. A denied call yields a blocked observation and is never executed.
Every attempt, blocked or run, is audited at the same point it's enforced.

```
call ─▶ broker.execute ─▶ guard.evaluate (kill switch ▸ risk ▸ policy)
                           ├─ denied  ─▶ blocked observation (never runs)
                           └─ allowed ─▶ tool.execute (with retry) ─▶ observation
```

### Kill switch (emergency stop)

A process-global, thread-safe `KillSwitch`. Once tripped it halts the agent loop
immediately and denies every action at the permission chokepoint until reset —
whatever the planner wants, whatever a tool is about to do.

```python
from venable import killswitch
killswitch.trip("operator hit stop")   # or kill -USR1 <pid> with a signal handler
killswitch.is_engaged()                 # True
killswitch.reset()                      # allow actions again
```

Enforcement is defense-in-depth: the `SafetyGuard` checks the switch *first* in
`evaluate` (the authoritative gate, holds even if tripped from another thread
mid-run), and the agent checks it at the top of every step for an immediate
halt. Wire it to an OS signal with `killswitch.install_signal_handler()`. A
single in-flight action completes; nothing new starts.

### World state

A central, thread-safe `WorldState` holds the agent's live picture of the
machine: the active window, the focused element, the latest screen
text/accessibility snapshot, and a bounded ring of recent observations.
Perception writes to it; planners and the agent read from it.

The agent ingests every observation into the store automatically. Perception
tools surface world facts by including any of `active_window`,
`focused_element`, `screen_text`, or `accessibility` in their observation
`data`; the store merges them. Readers get an immutable `WorldSnapshot` (copied
collections, monotonic `revision`) so concurrent perception and planning never
tear a read.

```python
from venable import Agent, WorldState

class MyPlanner:
    def bind_world_state(self, world): self.world = world   # agent calls this
    def next_action(self, goal, history):
        snap = self.world.snapshot()
        if snap.active_window and snap.text_contains("sign in"):
            ...  # decide based on live perception
```

### The see-find-act loop

`ReactivePlanner` closes the perception loop for GUI work: it screenshots,
locates a target with `find_on_screen` (OCR text or an image template), and
clicks *where the target was actually found* — coordinates flow from the
observation into the next action. If the target isn't found it re-perceives and
retries, then gives up cleanly.

```python
from venable import Agent, ReactivePlanner
Agent(ReactivePlanner()).run("Sign In")          # find and click the "Sign In" text
Agent(ReactivePlanner()).run("image:button.png")  # match an image template instead
```

### Retry & recovery

Failed actions can be retried automatically via a `RetryPolicy` on the config:

```python
from venable import Config, RetryPolicy
cfg = Config()
cfg.retry = RetryPolicy(max_retries=3, backoff_s=0.5, tools=("shell",))
```

Every attempt (including retries) is written to the audit log, and the final
observation carries an `attempts` count.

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
- **Kill switch** — a global emergency stop halts the loop and denies all
  actions at the chokepoint until reset.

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
