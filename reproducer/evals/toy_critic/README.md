# toy_critic: a SYNTHETIC paper for the ReAct critic + approval gate

**SYNTHETIC.** Nothing here is a real paper, model or result. `spec.json` and `toyrepo/`
exist only to demo and test the reproducer's crash path (smoke crash -> ReAct critic ->
human approval of the patch) end to end, on CPU in seconds, deterministically.

- `toyrepo/` is the KeyError investigation fixture of `tests/graph/test_critic_react.py`
  (made runnable with argparse flags and a per-epoch metric line): `train.py` reads dict
  keys that the helper in `utils/metrics.py` no longer returns -> `KeyError: 'correct'` in
  `train.py`.
- Nothing the critic sees by default (traceback, command, the window of `train.py`) names
  the helper's current keys or hints at the bug: the critic has to look into the helper
  (grep / read_file) and patch only the failing file, `train.py`. The helper is the only
  place in the fixture that names its keys; `tests/test_toy_critic_prompt.py` checks that
  the initial critic prompt (single and react) does not leak them.
- `runs/toy_critic` and `runs/toy_critic_single` were made with an older, leaky `train.py`
  (its docstring named the bug and the new keys); they are kept for the record only.
- With the default approval policy every critic patch needs a human: the first `reproduce`
  stops with `awaiting_approval`; `queue` shows the request and the `approve` command.
- After approval, the re-smoke passes and the run prints `test_acc: 75.000` (3 of 4 right)
  -> `test_error` 25.00 % (`accuracy_percent_to_error_percent`) vs the paper's
  25.00 ± 0.10 -> verified (fidelity inferred: the patch is a deviation).

Run (live LLMs, Docker for the sandboxed runs):

```bash
.venv/bin/python -m reproducer.cli reproduce --spec evals/toy_critic/spec.json --out runs/toy_critic_react2
.venv/bin/python -m reproducer.cli queue --out runs/toy_critic_react2
# a human reviews the diff, then: approve --out runs/toy_critic_react2 <request_id> --note "..."
```
