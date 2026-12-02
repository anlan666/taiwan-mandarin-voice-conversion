# 台湾腔普通话音色转换 · FT1

输入一段已经说好的话和一段目标音色参考，输出一份 22.05 kHz 的变声 WAV。这个项目用于尝试台湾腔普通话的说话音色。输入者的咬字、语速和停顿仍会影响结果。

项目维护者在 Seed-VC Tiny 的基础权重上做了 500 步本地微调，比较过原始权重和两轮微调的表现，选取日常使用的第一轮 FT1 发布。本仓库提供微调权重、与它配套的配置，以及带文件校验和 WAV 输出的命令行入口。基础模型架构与推理引擎来自 [Seed-VC](https://github.com/Plachtaa/seed-vc)。

## 获取模型

从 [v1.0.0 发布页](https://github.com/anlan666/taiwan-mandarin-voice-conversion/releases/tag/v1.0.0) 下载 `ft_model.pth`，放入本仓库的 `weights/` 目录。下载大小为 113,705,952 字节。运行转换时，程序会先验证权重的 SHA-256。

```text
37186f8309dc33e08d4684119fff5bb053f480178ab11e5dbbd151a1dda7cbdd
```

## 转换一段语音

准备 Python 3.11 环境，按上游指导安装对应平台的依赖。以下命令将两个仓库放在同一层目录。推理使用这次微调所对应的上游版本。[Seed-VC 安装说明](https://github.com/Plachtaa/seed-vc/blob/51383efd921027683c89e5348211d93ff12ac2a8/README.md)

```bash
git clone https://github.com/anlan666/taiwan-mandarin-voice-conversion.git
git clone https://github.com/Plachtaa/seed-vc.git
git -C seed-vc checkout 51383efd921027683c89e5348211d93ff12ac2a8
cd taiwan-mandarin-voice-conversion
mkdir -p weights
curl --fail --location --output weights/ft_model.pth \
  https://github.com/anlan666/taiwan-mandarin-voice-conversion/releases/download/v1.0.0/ft_model.pth
```

在装好 Seed-VC 依赖的环境里运行下面的命令。把两条音频路径换成自己的文件。源音频提供要说的内容，目标音频提供音色参考。首次运行时，上游程序会下载所需的语音编码器和声码器等依赖。

```bash
python convert.py --seed-vc ../seed-vc \
  --source ./source.wav --target ./reference.wav --output ./converted
```

## 模型记录

| 项目 | 设置 |
| --- | --- |
| 上游基础权重 | `DiT_uvit_tat_xlsr_ema.pth` |
| 微调版本 | FT1，500 步 |
| 推理设置 | 10 个扩散步，CFG 0.7，关闭 F0 条件 |
| 音频输出 | 22,050 Hz，单声道 PCM WAV |
| 测试环境 | Apple Silicon，PyTorch MPS |

发布前已使用仓库中的脚本和 FT1 权重在 Apple Silicon 上运行一次含数字的完整转换，得到 22,050 Hz、单声道、71,936 个采样点的 WAV。

本地比较使用了数字、停顿和中等长度句子。说话人相似度随句子变化，选择 FT1 是沿用本地使用版本。发布包仅包含模型权重，目标参考音频请自行提供有权使用的录音。

代码和微调权重按 GPL-3.0 发布。配置随这次训练一同保存，基础项目和权重的主要来源分别见 [上游代码](https://github.com/Plachtaa/seed-vc) 和 [上游模型卡](https://huggingface.co/Plachta/Seed-VC)。
