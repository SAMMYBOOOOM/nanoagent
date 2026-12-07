"""Add the `dedup` switch to a NanoAgent checkout.

    python3 apply_dedup_patch.py /path/to/nanoagent        # the folder that holds pyproject.toml

Every edit is an exact-text replacement that must match exactly once (or exactly `count` times);
a file that does not match stops the script before it writes anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = "src/nanoagent"

# (file, old text, new text, expected matches, required)
EDITS = [
    (
        f"{SRC}/core/agent.py",
        "from nanoagent.core.dispatch import _is_arg_malformed, _unquote_arg_keys, invoke_tool_call\n",
        "from nanoagent.core.dedup import Dedup, current as current_dedup\n"
        "from nanoagent.core.dispatch import _is_arg_malformed, _unquote_arg_keys, invoke_tool_call\n",
        1,
        True,
    ),
    (
        f"{SRC}/core/agent.py",
        "        events: EventObserver | None = None,\n",
        "        events: EventObserver | None = None,\n        dedup: float | None = None,\n",
        1,
        True,
    ),
    (
        f"{SRC}/core/agent.py",
        "        self._events = events\n",
        "        self._events = events\n        self._dedup = dedup\n",
        1,
        True,
    ),
    (
        f"{SRC}/core/agent.py",
        "        hooks = self._hooks.begin(transcript) if self._hooks is not None else None\n",
        "        hooks = self._hooks.begin(transcript) if self._hooks is not None else None\n"
        "        # Per run, like the hook state: what this run's tool results have shown the model.\n"
        "        current_dedup.set(Dedup(self._dedup) if self._dedup is not None else None)\n",
        1,
        True,
    ),
    (
        f"{SRC}/core/agent.py",
        "        results = await asyncio.gather(*(run_one(i, c) for i, c in enumerate(calls)))\n"
        "        return [row for row, _msg in results], [msg for _row, msg in results]\n",
        "        results = await asyncio.gather(*(run_one(i, c) for i, c in enumerate(calls)))\n"
        "        rows = [row for row, _msg in results]\n"
        "        messages = [msg for _row, msg in results]\n"
        "        seen = current_dedup.get()\n"
        "        if seen is not None:\n"
        "            # In input order, after the calls finished, so which result is \"first\" never depends on timing.\n"
        "            # An error is short and is discarded by the malformed-arguments retry, so it is left alone.\n"
        "            for row, message in zip(rows, messages):\n"
        "                if not row[\"is_error\"] and \"images\" not in message:\n"
        "                    message[\"content\"] = seen.compress(row[\"id\"], message[\"content\"])\n"
        "        return rows, messages\n",
        1,
        True,
    ),
    (
        f"{SRC}/harness/nanoagent.py",
        "    events: str | None = MISSING\n",
        "    events: str | None = MISSING\n    dedup: float | None = None\n",
        1,
        True,
    ),
    (
        f"{SRC}/harness/nanoagent.py",
        "            events=self.events,\n",
        "            events=self.events,\n            dedup=self.dedup,\n",
        1,
        True,
    ),
    (
        f"{SRC}/runtime/config.py",
        "    events: str | None = MISSING\n",
        "    events: str | None = MISSING\n"
        "    # Tool-output deduplication (nanoagent.core.dedup): list items a tool result repeats from an earlier\n"
        "    # result are sent as references; an item whose estimated Jaccard similarity to an earlier one is at\n"
        "    # least this value is sent as a difference. null = off, as before the switch existed.\n"
        "    dedup: float | None = None\n",
        1,
        True,
    ),
    (
        f"{SRC}/runtime/build.py",
        "        events=EventWriter(cfg.agent.events) if cfg.agent.events else None,\n",
        "        events=EventWriter(cfg.agent.events) if cfg.agent.events else None,\n        dedup=cfg.agent.dedup,\n",
        1,
        True,
    ),
    (
        f"{SRC}/web/plugin_agent.py",
        "            hooks=get_hooks(limits.hooks),\n",
        "            hooks=get_hooks(limits.hooks),\n            dedup=limits.dedup,\n",
        2,
        True,
    ),
    (
        f"{SRC}/harness/registry.py",
        "        identity = asdict(definition)\n",
        "        identity = asdict(definition)\n"
        "        if definition.agent.dedup is None:\n"
        "            del identity[\"agent\"][\"dedup\"]\n",
        1,
        False,
    ),
]


def main(root: Path) -> None:
    """Read each file once, apply its edits in order, and write only if every edit matched.

    A file with Windows line endings (CRLF) is patched and written back with them, so a git diff
    shows only the lines this script adds.
    """
    texts: dict[Path, str] = {}
    crlf: dict[Path, bool] = {}
    for name, old, new, count, required in EDITS:
        path = root / name
        if path not in texts:
            raw = path.read_bytes().decode("utf-8")
            crlf[path] = "\r\n" in raw
            texts[path] = raw.replace("\r\n", "\n")
        found = texts[path].count(old)
        if found == 0 and not required:
            print(f"skipped (not in this version): {name}")
            continue
        if found != count:
            sys.exit(f"{name}: expected {count} match(es), found {found} for:\n{old}")
        texts[path] = texts[path].replace(old, new)
    for path, text in texts.items():
        path.write_bytes((text.replace("\n", "\r\n") if crlf[path] else text).encode("utf-8"))
        print(f"patched {path.relative_to(root)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
