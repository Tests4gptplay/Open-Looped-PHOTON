# Open Looped-PHOTON

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

基于 PHOTON 论文的独立研究原型，将循环计算融入层级语言模型，并分离内部迭代与递归生成的上下文状态。

**当前的显式键检索基线为 C。** [运行固定的 3,300 步读头，或切换到 B 对照](docs/MARKED_RETRIEVAL_BASELINE.md)。普通文本生成默认不变。

## 架构

模型自底向上把 token 编码为两级上下文，再自顶向下解码。在已观测前缀不变时，用重构反馈迭代内部状态。**只有一个新的元上下文被完整接受后，RecGen 才向顶层 KV 缓存提交一项。** 内部试算不会写入已提交缓存。

这是基于 [PHOTON 论文](https://aclanthology.org/2026.acl-long.1778/) 的独立实现。[OpenPHOTON](https://github.com/nj-1015/OpenPHOTON) 是另一项研究和对照参考，并非本库的代码基底。

## 已验证的结果

- 12,373 参数的字符模型可训练、保存、重载，并调用与训练相同的流式模型生成文本。
- 固定输入、严格因果反馈顺序下，带遗忘的内部更新有唯一固定点。证明和数值检验针对内部更新，不外推到整条自由生成轨迹。
- 在两本公版书的三组配对训练中，只在每个细粒度块首位传入上一枚已观测字符（B），留出集的交叉熵均低于原版（A）。下表单位是 nats/字符，越低越好。

| Corpus / コーパス / 语料 | A (v0.7) | B (v0.8) | Bigram |
| --- | ---: | ---: | ---: |
| Alice | 2.8053 | 2.5761 | 2.4276 |
| Oz | 2.6594 | 2.4547 | 2.3144 |

交叉熵仍落后二元字符基线，自由续写也不连贯。当前 CPU 试验证明架构可以运行和检验，不代表具备实用语言能力、优于 OpenPHOTON，或兼容 Qwen 权重。

## 运行权重

Linux、Python 3.12、CPU PyTorch 2.10：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
python experiments/generate.py checkpoints/v08-oz-B-7407.pt "once more the" --characters 48
```

B 检查点可使用 `--recgen-write accepted-blend`，在提交时重新编码已接受的整块字符，包括最后一个字符。默认行为不变；[消融实验和运行验证](docs/ACCEPT_WRITE_FACTORIZATION.md) 尚未证明自然文本生成质量有提升。

B 还可以用 `--recgen-write accepted-blend --recgen-reader PATH` 启用可选 Top-2 读出器。[配套权重与测试限制](docs/CERTIFIED_TOP2.md)：已验证受控检索，尚未证明自然文本收益。

加 `--greedy` 可使用贪心解码。[模型权重](checkpoints/)包含两本书 A/B 双臂的同一个预定种子。语料校验值、复跑与结果边界见[研究记录](docs/RESEARCH.md)。

## 实验性 RecGen KV 修复

把刚接受的块尾字符补进当前 V 槽，并加入可选读头。独立干扰的合成任务中，在距离档 32 **只换目标槽**，两套底座按供体值答对的比例为 **99.3% / 99.6%**（Alice / Oz）；去掉 KV 都回到 **50%**。这验证的是固定地址取值，不代表自然语言能力提升。默认 v0.8-B 生成路径未变。

[报告与复现说明](docs/KV_REPAIR.md) · [更新记录](CHANGELOG.md)

[旧任务与文本配对复训](docs/KV_REGRESSION.md)显示单键读取改善，但双键仍会串键，Alice / Oz 未改善。下一步验证多个查询键和独立取值，再决定是否更新默认模型。

### 多键读取（实验）

四键合成任务中，共享 token 嵌入的匹配方式能读取未参与训练的键；只换目标槽，答案随值更新，换无关槽则保持不变。[多键报告、对照和权重](docs/KV_MULTIKEY.md)。默认语言模型未变。

### 组合键与可变字段位置（实验）

在**有分隔符**的合成记录中，未见过的双 token 键组合和字段位置都能检索。固定位置、忽略顺序的对照不通过；拿掉分隔符则接近随机。[事前协议、结果及复现](docs/KV_COMPOSITE_KEYS.md)。

### 从上下文识别字段（实验）

记录内部没有分隔符；经过合成字段标签训练后，解析器能用前文提供的格式例子认出键和值。遮掉或换错前文线索后，检索准确率明显下降。[对照结果与复现](docs/CONTEXT_ROLES.md)。

### 粗读、稀疏索引与块内细读（实验）

先训练全粗槽读头再训练索引的对照显示：索引命中率偏低，未见过的字段排列即使给正确块也读不稳。[事前协议、负结果和复跑](docs/COARSE_FINE_INDEX.md)。

### 字段重排（实验）

不依赖位置的汇总配合槽位监督，在合成任务中通过重排和换槽测试；只给答案训练时，仍找不准槽。[完整对照与复现](docs/FIELD_REARRANGEMENT.md)。未引入稀疏索引，也未替换默认模型。

### 不标槽位的成对训练（实验）

在相同改写样本上，成对损失优于只学答案；但相比等量独立样本训练，并未稳定占优。[所有种子与负对照](docs/KV_ANSWER_PAIRS.md)。未引入稀疏索引，也未改默认模型。

### 独立槽位索引（实验）

冻结经监督训练的读出器后，独立的 Top-2 索引在合成数据的留出字段重排测试上，无论是否加 KL 蒸馏，准确率均为 100%。[训练方法、结果和局限](docs/DISTILLED_SLOT_INDEX.md)。默认模型没有改动。

在同一个冻结的 43,001 参数底座上，对比 15,872 和 80,480 参数的全字符表 Top-2 读头。[实测结果与实验模型](docs/TOP2_WIDTH.md)。默认模型不变。

[可选的自然词前缀预测](docs/NATURAL_PREFIX_ADDRESS.md) 已通过留出对照：用当前已看到的词前缀定位两个历史槽。它不改变默认生成，也不等于通用语义检索。

[v0.8-C 写入基线](docs/V08_C_BASELINE.md)可显式运行：和 B 共用权重，只在收齐字符后重编码写入，不附加读头，也不改变默认。

## 许可证

本库发布的自研代码和从头训练的模型权重采用 [Apache-2.0](LICENSE)。Open Looped-PHOTON 是独立研究项目，不是 Qwen 的发行版本，当前权重不包含 Qwen 权重。第三方依赖、引用论文和训练文本不由本库授权，适用各自的许可或使用条款。

## 支持项目

[GitHub Sponsors](https://github.com/sponsors/Tests4gptplay) · [Ko-fi](https://ko-fi.com/kou392350) · [支付宝 / Alipay](SPONSOR.md)
