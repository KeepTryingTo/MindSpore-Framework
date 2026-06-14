# MindSpore
<p align = "center">
	<a href = "https://www.mindspore.cn/"><img src = "https://img.shields.io/badge/MindSpore-mindspore_framework-00FFFF"/></a>

	<a href = "https://www.mindspore.cn/mindformers/docs/zh-CN/stable/index.html"><img src = "https://img.shields.io/badge/mindformers-mindspore_framework-00FF00"/></a>

    <a href = "https://mindspore-lab.github.io/mindcv"><img src = "https://img.shields.io/badge/mindcv-mindspore_framework-33CCFF"/></a>

	<a href = "https://mindnlp.readthedocs.io/"><img src = "https://img.shields.io/badge/mindnlp-mindspore_framework-6600FF"/></a>

	<a href = "https://mindspore-lab.github.io/mindyolo"><img src = "https://img.shields.io/badge/mindyolo-mindspore_framework-66FFFF"/></a>

	<a href = "https://mindspore-lab.github.io/mindocr"><img src = "https://img.shields.io/badge/mindocr-mindspore_framework-9900FF"/></a>
</p>

<p>昇思MindSpore是华为自主研发的面向“端-边-云”全场景设计的新一代AI计算框架，旨在弥合AI算法研究与生产部署之间的鸿沟。该框架以“易开发、高效执行、全场景覆盖”为核心设计理念，支持CPU、GPU及昇腾NPU等多样性异构算力。在编程体验上，MindSpore首创动静统一的编程范式，开发者仅需修改一行代码即可在易于调试的动态图与高性能的静态图之间无缝切换，兼顾了开发效率与执行性能；同时，它采用基于源码转换的函数式自动微分机制，使开发者能够聚焦于模型算法的数学原生表达，并原生支持AI与科学计算融合编程。在架构层面，MindSpore通过端云统一的中间表达（MindIR）实现了模型与底层硬件的解耦，达成“一次训练，多次部署”；其内置的自动并行技术能够自动分析模型并选择最优切分策略，极大降低了千亿级大模型分布式训练的门槛。此外，MindSpore提供了从低阶张量操作到高阶模型管理的丰富API，并配备了MindSpore Insight可视化调优工具以及MindSpore Armour安全增强库，在保障企业级数据隐私与模型安全的同时，为计算机视觉、自然语言处理及大模型等前沿领域提供了极简、高效、安全可信的底层支撑。</p>

[华为开源框架MindSpore基本使用](https://blog.csdn.net/Keep_Trying_Go/article/details/161749965 "华为开源框架MindSpore基本使用")

### 1. Classification ##
- [华为开源框架MindSpore基本使用](https://blog.csdn.net/Keep_Trying_Go/article/details/161749965)
### 2. Detection ##
### 3. Segmentation ##
### 4. NLP&Vision-Language ##

## 不同框架的对比##

|对比维度|PyTorch|TensorFlow|MindSpore|PaddlePaddle|
|---|---|---|---|---|
| **开发背景** | Meta AI (Facebook) 研发 | Google Brain 团队开发 | 华为自主研发并开源 | 百度自主研发并开源 |
| **核心定位** | 学术研究首选，灵活易用 | 工业部署成熟，端到端工程体系完善 | 华为生态，昇腾适配，端边云协同 | 源于产业实践，产业级深度学习平台 |
| **执行模式** | 动态图优先（Define-by-Run） | 默认 Eager Execution（动态图） | 动静态图统一（同一套代码无缝切换） | 默认命令式（动态图），支持一行代码转静态图 |
| **硬件支持** | GPU 为主（CUDA 生态完善） | GPU / TPU 深度集成 | 昇腾 NPU 最优，兼容 GPU/CPU | 支持 CPU、GPU、树莓派等通用硬件 |
| **分布式训练** | 半自动配置（DDP/FSDP 数据并行） | 多策略分布式（tf.distribute 抽象） | 全自动并行策略（自动切分模型） | 提供 FleetAPI，十行代码转分布式 |
| **部署能力** | 需转换（TorchScript / ONNX） | 原生支持（TF Serving / TFLite） | 端边云原生支持（MindIR 统一格式） | 丰富套件（FastDeploy / Paddle Lite / Paddle.js） |
| **生态与工具** | 社区最活跃，论文代码首选，生态最丰富 | 工业级部署工具链完善（TFX 等） | 配套 MindInsight 调优、MindArmour 安全 | 提供 PaddleX 低代码工具、VisualDL 可视化 |
| **适用场景** | 学术实验、快速原型设计、前沿算法研究 | 传统工业界大规模生产环境、移动端部署 | 华为昇腾硬件生态、端边云一体化部署 | 企业 POC 快速验证、产业级算法开发与落地 |


## MindNLP 特性对比 ##


|特性|MindNLP|PyTorch + HF|TensorFlow + HF|
|---|---|---|---|
| HuggingFace 模型 |√ 200K+ | √ 200K+ |  有限 |
| 昇腾 NPU 支持 | √ 原生 | × | × |
| 零代码迁移 | √ | - | × |
| 中文模型支持 | √ 优秀 | √ 良好 | 有限 |

## MindSpore 和 PyTorch 加载设备区别 ##

|维度|PyTorch|MindSpore|
|----|-------|---------|
|设备管理 | 显式：`torch.device(...)` + `.to(device)` | 隐式/全局：`context.set_context(device_target=...)` |
| 多卡/异构 | `DataParallel` / `DistributedDataParallel` | `set_auto_parallel_context` / `Model`封装 |
| NPU 支持 | ×（需第三方扩展） | √ 原生支持华为 Ascend NPU |

|中文|英文|
|----|---|
|利好|English|