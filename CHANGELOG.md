## Unreleased

- add `principled_voice.audio`: audio-side Principled Voice implementation
  - `principle.infer_from_audio()`: heuristic inverse inference (pitch register/range/
    vibrato, loudness/dynamics, spectral tilt, formants, breathiness, learned timbre
    embedding) with diagnostics
  - `automation.summarize_from_file()`: inverse-baked Pitch/DYN/BRE/VIB curves + quantized
    summaries (pct/pcr/dvl/bre/vbc/avb)
  - `control_tokens`: full condition phrase (acting + Principled Voice + automation +
    strict mora timing `mrd`/`mjv`) as plain prompt tokens, reversible parser
  - `timing`: strict per-character duration plans (total = count*mora_ms) + exact
    time-stretch
  - `characters`: character profiles with timbre-embedding vectors, JSON + cosine
    `embeddings.npz` index, search/add-from-audio/apply-to-track
  - `render`: apply the parameter object to a recording (WORLD, pitch-preserving)
  - CLI: `python -m principled_voice.audio.cli inspect|render|tokens|characters`
    (console script `pv-audio`), optional `audio` extra (pyworld)
  - docs/AUDIO_INVERSE.md + tests/test_audio_principled.py

# Changelog

## 0.1.0 · 2026-11-17

新增真实 Kokoro 管线、类型化依赖图、算子/分布调制、曲线/覆盖/锁诊断、代理空间
反演、Parler KV pilot、来源/许可审计和真实模型测试。角色身份仍为 Temporary Voice。
