# android-agent

Personal automation agent for Android. Work in progress.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Usage

```bash
android-agent --help
android-agent run "open settings"
```

Requires a device or emulator reachable over adb.
