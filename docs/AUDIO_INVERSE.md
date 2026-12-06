# 音频侧 Principled Voice：反推、曲线、控制 token、严格字时序

`src/principled_voice/audio/` 是 Principled Voice 仓库的**音频实现层**：把一段参考录音
反推成 Principled Voice 参数对象，逆烘焙 Pitch/DYN/BRE/VIB 自动化曲线，量化成控制 token
（含严格字时序），保存角色音色 embedding，并可用 WORLD 按参数重新渲染一条 take。

这层的目标是让"参数化配音"可审计、可复现：

* 参数模型与 token 只依赖 numpy；
* 音频分析与渲染需要可选的 `pyworld` + `librosa`（`uv sync --extra audio`）；
* 不依赖任何神经模型（timbre embedding 用 Wav2Vec2 是可选增强）。

## 1) Principled Voice 参数

`principled.PrincipledVoice` 是 BSDF 式单面板参数（每个字段都对应显式渲染操作）：

| 字段 | 含义 | 范围 |
|---|---|---|
| `pitch_shift_st` | 全局移调 | −24..24 |
| `pitch_range` | F0 围绕中位数的运动幅度缩放 | 0..2.5 |
| `vibrato_rate_hz` / `vibrato_depth_st` | 颤音频率/深度 | 3..9 Hz / 0..2 st |
| `energy_db` | 整体响度 | −24..24 dB |
| `dynamic_range` | 帧响度动态缩放 | 0..2 |
| `brightness_db` | 频谱倾斜 | −12..12 dB |
| `formant_shift_st` | 谱包络频率轴弯曲 | −6..6 st |
| `breathiness` | 非周期/气声 | 0..1 |
| `timbre_mix` | 向 timbre reference 的全局包络迁移 | 0..1 |
| `timbre_embedding` / `timbre_reference` | 学习型音色向量与参考路径 | — |

### 反推（inverse inference）

`principled.infer_from_audio(path)` 对参考录音做 WORLD 分析并测量：

* voiced 帧 F0 中位数 → `pitch_shift_st`（以 200 Hz 为中性基准）
* F0 半音分布 p90−p10 → `pitch_range`（以 12 st 为中性）
* 最长 voiced 段 F0 去趋势后的 3–9 Hz 调制 → `vibrato_depth_st` / `vibrato_rate_hz`
* 帧 RMS 中位数 / p95−p10 → `energy_db` / `dynamic_range`
* 谱质心、300–3500 Hz 能量加权中心 → `brightness_db` / `formant_shift_st`
* voiced 帧 WORLD 非周期均值 → `breathiness`
* Wav2Vec2 768-d 均值（不可用时 librosa MFCC+delta）→ `timbre_embedding`

返回 `(voice, diagnostics)`；诊断里带全部测量原值（F0/音域/颤音/质心/共振峰/非周期/
embedding dim），便于审计。注意这是**启发式估计**，用于预填面板，可再手调。

## 2) 逆烘焙自动化曲线

`automation.summarize_from_file(path)` 先 `automation_curves()` 逆烘焙四条曲线
（与渲染器同单位）：

* `pitch`：相对片段中位数的半音曲线
* `dyn`：帧响度 dB 相对中位数
* `bre`：WORLD aperiodicity 绝对映射（0..1，平滑）
* `vib`：F0 去趋势后局部调制幅度包络（st）

然后抽稀成可编辑 breakpoints（`curves` 字段），并汇总成量化 token：

| token | 含义 | 桶 |
|---|---|---|
| `pct` | 音高走向 | flat / rise / fall / arch |
| `pcr` | 音高曲线跨度 | 0 / 2 / 4 / 6 / 9 st |
| `dvl` | DYN 波动（std） | 1 / 2 / 4 / 6 dB |
| `bre` | BRE 均值 | 0 / 0.15 / 0.30 / 0.50 / 0.70 |
| `vbc` | VIB 覆盖率 | 0.1 / 0.3 / 0.5 / 0.7 |
| `avb` | VIB 平均深度 | 0 / 0.2 / 0.4 / 0.7 st |

## 3) 控制 token（acting + principled + automation + timing）

`control_tokens.ControlTokens` 把一个完整条件短语压缩成普通文本 token 前缀（模型可按文本
条件学习，不需要扩词表）：

```
[ACT emo=angry int=strong spd=1.10 pau=0.30 enr=+3
     pch=-1.5 rng=1.15 vib=0.70 vrt=6.50 brt=+1 frm=-1 brs=0.40 dyn=1.20
     pct=arch pcr=6.00 dvl=4.00 bre=0.50 vbc=0.50 avb=0.40
     mrd=150 mjv=0.05] 誰かいるのか?
```

* acting：emotion(8) × intensity(3) × speed(5) × pause(4) × energy(5)
* principled：pch/rng/vib/vrt/brt/frm/brs/dyn（与 Principled Voice 字段一一对应）
* automation：pct/pcr/dvl/bre/vbc/avb（上面逆烘焙曲线的摘要）
* **严格字时序**：`mrd`（80/100/120/150/180/220/280 ms/字）+ `mjv`（0/0.05/0.10/0.20）
  只接受严格桶值，`parse_tokens()` 可逆解析回结构体。

`ControlTokens.from_principled(voice.to_dict()).with_automation(summary).with_timing(...)`
一步生成；`to_principled()` / `to_automation()` / `to_timing()` 把 token 还原给渲染器，
训练（作为 prompt 前缀）与推理（渲染参数）使用同一套 token。

## 4) 严格字时序（timing）

`timing.TimingPlan.for_text(text, mora_ms=150, jitter=0.05, strict=True)`：

* 按字符（mora）生成逐字时长，**严格总时长 = 字数 × mora_ms**（jitter 只改变分布）；
* `apply_to_moras()` 把每个 mora 的 `target_len` 设为计划值（渲染器直接使用）；
* `stretch_to_seconds()` 用 librosa 时间伸缩把音频严格拉到目标长度（逐样本对齐）。

## 5) 角色模型 + embedding 向量存储

`characters.Character` / `CharacterLibrary`：

* 角色档案 = timbre embedding 向量 + 参考音频/台词 + Principled Voice + 默认控制 token；
* 存储：`characters/<id>.json`（权威）+ `embeddings.npz`（ids/backends/L2 归一化矩阵）；
* `search(vector, top_k)` 余弦检索，`search_by_character(id)`，`add_from_audio()` 一条录音
  自动生成角色，`add_from_track()` 从现有参数快照；
* `apply_character_to_track()` 应用到渲染轨道（写入 embedding/参考音频/参数）。

## 6) 命令行

```bash
# 反推 + 曲线 + 字时序（输出 JSON）
python -m principled_voice.audio.cli inspect ref.wav --text "こんにちは" --json out.json

# 按参数渲染
python -m principled_voice.audio.cli render ref.wav out.wav --pitch 2 --breath 0.4 --energy 2

# 生成控制 token 文本
python -m principled_voice.audio.cli tokens ref.wav --text "こんにちは"

# 角色库
python -m principled_voice.audio.cli characters --root characters add Aki ref.wav
python -m principled_voice.audio.cli characters --root characters list
```

安装音频可选依赖：`uv sync --locked --extra audio`（pyworld；librosa/soundfile 已在主依赖）。

## 7) 与外部工具链的关系

* 本仓库的耦合图/`pv render` 负责"参数 → 神经声码器"路径；
  `audio/` 负责"录音 → 参数（反推）→ 渲染/控制 token"，两者共享 `pitch_shift_st` 等字段语义。
* 控制 token 可直接作为文本条件前缀用于任何 AR TTS/配音模型的 prompt（我们用它做过 35B
  全参数小样本微调验证；参见内部训练仓库文档）。
* 严格字时序 token（mrd/mjv）与逐字时长计划可用于 Vocaloid/DAW 式编辑器与插件。

## 8) 限制

* 反推是启发式估计（不是学习出来的逆模型）；对噪声/混响/极端音色会偏差，可人工微调。
* WORLD 渲染是后处理式，不改变内容（不做 TTS）；对强噪声音频的呼吸/共振峰估计会漂移。
* `timbre_mix` 目前是谱包络均值迁移（非神经音色转换）；训练式音色保持需另接模型。
* 字时序的"严格"= 严格桶值 + 精确总时长/逐 mora 时长；逐字边界仍依赖对齐结果。
