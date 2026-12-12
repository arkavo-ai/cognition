# System One bench (iOS)

Times whole single-pass System One decisions on a device: prompt building, tokenization, Core ML inference and
decoding. It runs every staged pack in three separate launches, writes one JSON report, and is uninstalled afterwards.

```sh
./run.sh <device-udid> <team-id> <cases.json> <out.json> <pack-dir>...
```

- `cases.json` comes from `system-one/single_pass_parity.py cases`. It holds held-out text, so keep it out of git.
- Packs come from `system-one/export_coreml_single_pass.py --fixed-batch 5`.
- `stalls_over_50ms` counts decisions far slower than any normal one. The likely cause is another process using the
  Neural Engine, but that is unconfirmed. If it is not zero, report it and rerun before quoting a p95 for the pack.
- `xcrun xctrace list devices` lists device UDIDs. Keep the device unlocked while it runs.
