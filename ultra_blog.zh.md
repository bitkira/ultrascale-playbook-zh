# 超大规模训练实战手册：  
在 GPU 集群上训练 LLM

<p class="source-note">原文此处为交互式可视化 banner；可在 <a href="https://huggingface.co/spaces/nanotron/ultrascale-playbook">Hugging Face 原页面</a> 查看。</p>

我们完成了 4000 多次扩展实验，实验规模最高达到 512 块 GPU，并测量了吞吐量（标记大小）和 GPU 利用率（标记颜色）。注意，在这个可视化中，这两项指标都按模型规模做了归一化。

成千上万块 GPU 完美协同地运转。训练当今最强大的 AI 模型，所需要的正是这样的场面：一场由计算能力组成的交响，而直到不久前，这还几乎只属于顶尖研究实验室。开源改变了这一局面，但并没有完全改变。是的，你可以下载最新的 [Llama](https://huggingface.co/meta-llama) 或 [DeepSeek](https://huggingface.co/deepseek-ai) 模型。是的，你也可以阅读它们的[技术](https://ai.meta.com/research/publications/the-llama-3-herd-of-models/)报告和[实验](https://github.com/deepseek-ai/DeepSeek-R1/blob/main/DeepSeek_R1.pdf)报告。但最具挑战性的部分，也就是训练代码、协调 GPU 来训练这些庞大系统所需的知识和技术，仍然笼罩在复杂性之中，并分散在一系列彼此割裂的论文以及往往并不公开的代码库里。

阅读时间：2-4 天。  
为了获得最佳阅读体验，我们建议不要使用手机阅读。

这本开源书正是为了改变这种局面而来。我们会从基础开始，带你掌握将大语言模型训练从一块 GPU 扩展到几十块、几百块乃至上千块 GPU 所需的知识，并用实际代码示例和可复现的 benchmark 来说明理论。

随着用于训练这些模型的集群规模不断增长，人们发明了数据并行、张量并行、流水线并行、上下文并行，以及 ZeRO、kernel fusion 等各种技术，目的是确保 GPU 始终保持尽可能高的利用率。这会显著缩短训练时间，并充分利用这些昂贵的硬件。进一步说，扩大 AI 训练规模所面对的挑战并不止于构建初始模型。许多团队发现，在专门数据上微调大模型往往能得到最佳结果，而这通常也会涉及同样的分布式训练技术。在本书中，我们会沿着一条主线，逐步讲解所有这些技术，从最简单的技术讲到最精细复杂的技术，同时理解每种方法从何而来。

如果你有问题或意见，请在 [Community tab](https://huggingface.co/spaces/nanotron/ultrascale-playbook/discussions?status=open&type=discussion) 开启讨论！

我们假设你对当前的 LLM 架构有一些简单的基础知识，并大致熟悉深度学习模型是如何训练的，但你可以总体上是分布式训练的新手。如果需要，关于模型训练的基础知识，可以参考 [DeepLearning.ai](https://www.deeplearning.ai) 上的优秀课程，或 [PyTorch tutorial sections](https://pytorch.org/tutorials/beginner/basics/intro.html)。这本书可以看作一个三部曲的第二部分，接在我们第一篇关于预训练数据处理的博客之后，也就是所谓的「[FineWeb blog post](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)」。读完这两篇博客后，你应该已经拥有几乎全部核心知识，足以完整理解当今高性能 LLM 是如何构建出来的；剩下的只是关于数据混合和架构选择的一些最后调味，来补全这份配方（第三部分敬请期待……）。

我们非常感谢整个 [distill.pub](https://distill.pub/) 团队，是他们创建了我们这篇博客所基于的模板。

本书建立在以下**三个总体基础**之上：

**理论和概念的快速介绍：**在深入代码和实验之前，我们希望先从高层次理解每种方法如何工作，以及它的优势和限制。你会学到语言模型的哪些部分会消耗显存，以及这种消耗发生在训练的哪个阶段。你会学到我们如何通过并行化模型来解决显存约束，并通过扩展 GPU 数量来提高吞吐量。因此，你将能够理解下面这个用于计算 Transformer 模型显存分解的 widget 是如何工作的：

注意，这个 widget 里仍然缺少流水线并行。把它作为留给读者的练习。

显存占用分解

注意力头数 (a)：

混合精度：

微批大小 (b)：

序列并行：

隐藏维度 (h)：

重计算：无 选择性 完全

前馈维度 (h_ff)：

Zero：0 1 2 3

层数 (L)：

FF 激活：ReLU GELU SwiGLU

序列长度 (s)：

词表大小 (v)：

张量并行 (t)：

优化器参数 (k)：

数据并行 (d)：

预设：Llama 3 Tiny Llama 3 8B Llama 3 70B Llama 3 405B

（如果你完全不知道这个 widget 里发生了什么，不用担心。这正是我们要讲的内容。）

虽然这个 widget 给出的是理论分解，我们还制作了[下面这个工具](https://huggingface.co/spaces/nanotron/predict_memory)，可以用来预测一次训练运行中的显存占用：

[ ![预测显存工具](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/predict_memory_tool.png) ](https://huggingface.co/spaces/nanotron/predict_memory)

**清晰的代码实现：**理论是一回事，但当我们真正实现某个东西时，才会发现各种边界情况和重要细节。正因如此，只要可能，我们都会链接到实现参考。根据具体情况，我们会使用两类代码参考：

  * [picotron](https://github.com/huggingface/picotron) 仓库是为教学而构建的，因此它通常会在简短、独立的单文件中实现概念。

  * 另一方面，如果要查看可用于生产的代码，我们会参考 [nanotron](https://github.com/huggingface/nanotron) 的实现。这是 Hugging Face 使用的一个生产训练代码库。

如果你更想看分布式训练视频，而不是阅读这篇博客或 picotron 代码，可以看看 [Ferdinand's YouTube channel](https://www.youtube.com/watch?v=u2VSwDDpaBM&list=PL-_armZiJvAnhcRr6yTJ0__f3Oi-LLi9S)。

**真实训练效率 benchmark：**最后，如何_真正_扩展你的 LLM 训练，取决于你的基础设施，例如芯片类型、互连等，因此我们无法给出一个统一适用的配方。不过，我们会给出一种对多种设置进行 benchmark 的方法，而这也正是我们在自己的集群上所做的事情！我们运行了 4100 多次分布式实验（如果算上测试运行，则超过 1.6 万次），实验规模最高达到 512 块 GPU，用来扫描大量可能的分布式训练布局和模型规模。

如你所见，要覆盖的内容很多。在深入分布式训练的具体细节之前，让我们先从高层次快速看看本书将要讨论的挑战。

## 高层概览

本书将要讨论的所有技术，都会处理下面三个关键挑战中的一个或多个；在整本书中，我们也会不断遇到它们：

  1. **显存占用**：这是一个硬性限制。如果一次训练 step 放不进显存，训练就无法继续。
  2. **计算效率**：我们希望硬件把大部分时间都花在计算上，因此需要减少花在数据传输上，或等待其他 GPU 完成工作上的时间。
  3. **通信开销**：我们希望尽量减少通信开销，因为通信会让 GPU 闲置。为了做到这一点，我们会尽量充分利用节点内（快）和节点间（较慢）的带宽，并尽可能将通信与计算重叠。

在许多地方我们都会看到，可以用这三者中的一个（计算、通信、显存）去交换另一个（例如激活重计算或张量并行）。找到合适的平衡，是扩展训练规模的关键。

由于这本书内容非常广，我们制作了一份[速查表](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/ultra-cheatsheet.svg)，帮助你浏览本书并把握总体要点。当你在这些风浪里航行时，不妨把它放在手边！

[![速查表](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/ultra-cheatsheet.svg)](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/ultra-cheatsheet.svg)

## 第一步：在单块 GPU 上训练

你的浏览器不支持 audio 元素。

如果你想给阅读体验加一点播客的感觉，可以在阅读时听听 NotebookLM 主持人对本书前几节的讨论。

在开始扩展到多块 GPU 之前，我们先快速回顾一下模型训练最基础的内容。当一个模型在单块 GPU 上训练时，训练通常包含三个步骤：

  1. 一次前向传播，将输入传过模型并得到输出；
  2. 一次反向传播，用来计算梯度；
  3. 一次优化步骤，使用梯度更新参数。

正如我们后面会看到的，这些步骤可能会被重复执行，也可能相互交织；但现在我们先从简单情形开始。

它大致看起来是这样的：

将鼠标悬停在网络元素上，可以查看它们的细节

在这张图中，顶部一行的方框可以看作模型内部连续的层（最后一行也是如此）。红色方框是这些层对应的梯度，在反向传播过程中计算得到。

**batch size（bs）**是模型训练中的重要超参数之一，会同时影响模型收敛和吞吐量。

在训练早期，较小的 batch size 可能很有用，因为它能让模型快速沿着训练损失景观移动，抵达一个较优的学习点。不过，在模型训练进一步推进之后，小 batch size 会让梯度持续带有噪声，模型可能无法收敛到最终性能最优的状态。另一个极端是，较大的 batch size 虽然能给出非常准确的梯度估计，但往往会降低每个训练 token 的利用效率，使收敛变慢，并可能浪费计算。关于这个主题，你可以在 OpenAI 关于大 batch 训练的论文中，或在 MiniMax-01 [technical report](https://filecdn.minimax.chat/_Arxiv_MiniMax_01_Report.pdf) 的第 4.2 节中找到一段不错的早期讨论。

例如，在 DeepSeek-V3/R1 训练期间，“在前 469B token 的训练中，batch size 会从 3072 条输入序列逐步增加到 15360 条；在剩余训练中，则保持为 15360 条输入样本”。

batch size 也会影响在给定文本数据集上完成训练所需的时间：较小的 batch size 需要更多 optimizer step，才能在相同数量的样本上完成训练。optimizer step 的代价很高（以计算时间衡量），因此与使用较大的 batch size 相比，总训练时间会增加。话虽如此，请注意，batch size 往往可以在最优 batch size 附近相当大的范围内调整，而不会对模型性能产生重大影响；也就是说，在最优 batch size 附近，最终模型性能对精确 batch size 数值的敏感性通常比较低。

在 LLM 预训练社区中，batch size 通常以 token 数而不是样本数来报告（bst = Batch Size Tokens）。这会让训练数字总体上不依赖于训练期间使用的具体输入序列长度。

在最简单的情形，也就是单机训练中，bs（以样本为单位）和 bst 可以根据模型输入序列长度（seq）按如下方式计算：

bst=bs *seq

从这里开始，我们会用样本数来表示 batch size 的公式；但你始终可以通过乘以序列长度，得到它对应的 token 单位版本。

近期 LLM 训练中较理想的范围，通常是每个 batch 约 400 万到 6000 万 token。batch size 和训练语料规模这些年来都在持续增长：Llama 1 使用约 400 万 token 的 batch size，在 1.4 万亿 token 上训练；而 DeepSeek 使用约 6000 万 token 的 batch size，在 14 万亿 token 上训练。

**当我们把模型训练扩展到这些巨大的 batch size 时，第一个挑战已经出现了：显存不足问题。当我们的 GPU 没有足够显存来容纳目标 batch size 的完整 batch 时，我们应该怎么办？**

我们先快速理解一下，最初到底是什么导致了显存不足问题。这会帮助我们对模型训练的显存需求形成一些有用的直觉。

### Transformers 中的显存占用

训练神经网络模型时，我们会在显存中存放几类内容：

  * 模型权重
  * 模型梯度
  * 优化器状态
  * 计算梯度所需的激活

📝 注

你可能会以为，对一个模型来说可以精确计算它的显存需求，但还有一些额外的显存占用会让精确计算变得困难：

  * CUDA Kernels 通常需要 1-2 GB 的 GPU 显存。你可以通过运行 `import torch; torch.ones((1, 1)).to("cuda")`，然后用 `nvidia-smi` 查看 GPU 显存来快速验证。
  * 还有一些剩余显存占用来自缓冲区、中间结果，以及由于碎片化而无法使用的部分显存

我们会忽略最后这两类贡献，因为它们通常较小，并且属于常数因子。

这些内容都以张量形式存储，而张量有不同的 _形状_ 和 _精度_。_形状_ 由 batch size、序列长度、模型隐藏维度、注意力头数、词表大小，以及稍后会看到的潜在模型分片等超参数决定。_精度_ 指 FP32、BF16 或 FP8 这类格式，它们分别需要 4、2 或 1 个字节来存储张量中的单个值。我们会在“混合精度训练”一节中完整讨论不同精度及其取舍；现在只需要记住，这些不同格式的显存需求会不同，并会影响我们需要存储的这些内容的显存占用。

那么，怎样才能从这些变量快速确定显存占用呢？一个简单办法是凭经验实际测量。

#### 分析显存占用

使用 PyTorch profiler，我们可以理解训练过程中显存是如何分配的。我们可以看到，显存利用率并不是静态的，而是在训练期间、以及一个训练步骤内部都会有很大变化：

请参阅 A1：Distributed Training Profiling，其中演示了如何 profile 你的模型。

很明显，第一个 step 和后续 step 看起来很不一样。不过我们先看看一个 step 的一般结构：首先，在前向传播时激活会快速增加；然后在反向传播期间梯度逐渐累积，并且随着反向传播推进，用于计算梯度的已保存激活会逐步被清除。最后，我们执行优化步骤，此时需要所有梯度，然后更新优化器状态，再开始下一次前向传播。

为什么第一个 step 看起来不同：激活会快速增加，然后保持一段时间的平台期。在第一个 step 中，torch 缓存分配器会做大量准备工作，预先准备显存分配，以加速后续 step，使它们之后不再需要搜索空闲显存块（见 [Zach 的博客](https://zdevito.github.io/2022/08/04/cuda-caching-allocator.html)）。第一个 step 之后，我们还会看到优化器状态出现，这通常会抬高后续训练 step 的显存占用。

有没有注意过，有时训练在第一个 step 能成功，但在后续训练 step 中 OOM？这可以用第一个 step 后优化器状态的累积来解释。

现在我们已经对显存有了第一印象，接下来看看扩展训练为何常常是在最大化计算效率，同时让这些不同内容（激活、参数、梯度、优化器状态）的显存需求保持在 GPU 显存限制以内。

#### 权重/梯度/优化器状态显存

先从列表中的前三项开始：模型权重、梯度和优化器状态。我们其实可以相当容易地估算它们所需的显存。

对于一个简单的 Transformer LLM，参数数量由[下面的公式](https://michaelwornow.net/2024/01/18/counting-params-in-transformer)给出：

N = h * v + L * (12 * h^2 + 13 * h) + 2*h  我们排除了位置嵌入的数量，因为这里没有使用固定位置嵌入。

在这个方程中，h 是隐藏维度，v 是词表大小，L 是模型层数。注意，从方程可以看出，在隐藏维度较大时占主导的是 h^2 项，因为随着参数规模扩大，只有这一项是二次增长的。

参数和梯度的显存需求就是参数数量乘以每个参数的字节数。在传统的全精度（FP32）训练中，参数和梯度都需要 4 个字节；而优化器如果使用 Adam，则需要存储动量和方差，这会为每个参数再增加两个 4 字节。总结如下：

\begin{aligned} & m_{params} = 4 * N \\\ & m_{grad} = 4 * N \\\ & m_{opt} =
(4+4) * N \end{aligned}

现在看看如果使用更低精度会发生什么变化。出于稳定性原因（见下面的混合精度训练一节），我们通常不会使用完全的低精度训练，而会使用一种高精度和低精度混合的方式，称为“混合精度”。如今混合精度训练的默认做法通常是大部分计算使用 BF16，也就是参数和梯度各需要 2 个字节，同时额外保留一份 FP32 的模型权重和梯度副本，因此每个参数总共需要 12 个字节。除参数和梯度外，我们还需要存储优化器状态：对于 Adam 优化器，这需要动量和方差，通常为了数值稳定性以 FP32 存储，每项使用 4 个字节。

后面介绍 ZeRO 方法时会看到更多细节。

总结如下：

\begin{aligned} & m_{params} = 2 * N \\\ & m_{grad} = 2 * N \\\ &
m_{params\\_fp32} = 4 * N \\\ & m_{opt} = (4+4) * N \end{aligned}

📝 注

有些库会以 fp32 存储梯度，这会额外需要 m_{params\\_fp32} = 4 * N 的显存。例如 nanotron 就是这样做的，因为 `bf16` 对较小数值是有损的，而我们总是优先考虑稳定性。更多信息见[这个 DeepSpeed issue](https://github.com/microsoft/DeepSpeed/issues/1773)。

📝 注

参数的 FP32 副本（m_{params\\_fp32}）在文献和代码库中有时被称为“master weights”。

有意思的是，混合精度本身并不会节省总体显存，因为它只是把显存在三个组成部分之间重新分配；如果我们以 FP32 累积梯度，实际上相比全精度训练还会多出 4 个字节。它仍然有优势，因为用半精度计算前向/反向传播可以让我们：(1) 使用 GPU 上优化过的低精度运算，这些运算更快；(2) 降低前向传播期间的激活显存需求，而这正是显存占用中的很大一部分，就像我们在上面和下面的图中看到的那样。

我们来感受一下一个模型一般需要多少显存（全精度和混合精度给出的总体数值相同）：

**模型参数** | **FP32 或 BF16（无 FP32 梯度累积）** | **BF16（有 FP32 梯度累积）**  
---|---|---  
1B | 16 GB | 20 GB  
7B | 112 GB | 140 GB  
70B | 1120 GB | 1400 GB  
405B | 6480 GB | 8100 GB  
  
使用 FP8 训练而不是 BF16 会进一步降低显存占用，但它稳定性较差，并且仍是一个非常活跃的研究主题（见[这条推文](https://x.com/xariusrke/status/1826669126955278401)），我们稍后会更详细地介绍。

可以看到，只要达到 **7B**（！），权重和优化器的需求就已经开始显著累积，并超过典型 GPU 的显存容量，例如 H100 GPU 的 80GB。

不过现在，我们先从仍然能放进单张 GPU 的模型开始，看看显存预算中最后一个重要贡献项：激活显存。

#### 激活显存

激活显存的计算比权重、梯度和优化器状态更复杂一些，部分原因是它依赖模型输入。如果你不确定为什么反向传播需要存储激活，[这个参考资料](https://www.determined.ai/blog/act-mem-2) 是一个很好的快速复习材料。仔细检查反向传播如何计算之后，我们可以估算混合精度下激活所需的总显存，并得到下面的方程：

m_{act} = L \cdot seq \cdot bs \cdot h \cdot (34 + \frac{5 \cdot n_{heads} \cdot
seq}{h})

这里 L 是层数，seq 是序列长度，bs 是以样本数计的 batch size，h 是模型隐藏维度，n_{heads} 是注意力头数。

关于这些数字的精确推导，可以参考 NVIDIA 关于重计算的原始论文；它本质上要求你统计 Transformer 层中每个操作之间所有中间激活的大小。

这里一个有趣的观察是：对给定模型而言，显存占用并不是静态的；相反，它随 batch size 线性扩展，并随序列长度二次扩展。这意味着，当我们增大 batch size 或用更长序列训练时，激活显存就是会爆炸的那部分。我们可以用这个方程查看不同序列长度下显存占用如何变化，例如对 Llama 模型（`bs=1`）：

这张图讲述了一个很鲜明的事实：对于短序列（或者类似地，对于小 batch size），激活几乎可以忽略不计；但从大约 2-4k tokens 开始，它们会占用相当可观的显存，而参数、梯度和优化器状态的占用（我们稍后会讨论）大致不依赖于序列长度和 batch size。

**对于大量输入 tokens（也就是大的 batch size/序列），激活会成为远远最大的显存负担。**

有没有办法驯服这种“激活爆炸”？好问题，读者！

是时候解释我们的第一项技术了，它叫做 **_激活重计算_ _–_ **，可以帮助我们限制激活显存占用。它是当今大模型训练工具箱中的关键工具。

### 激活重计算

**_激活重计算_** 的总体思路，也叫 _gradient checkpointing_ 或 _rematerialization_，是在前向传播期间丢弃一些激活以节省显存，并在反向传播期间花费一些额外计算即时重新计算它们。如果没有重计算，我们会存储两个可学习操作（例如 feed-forward、layernorm 等）之间的每个隐藏状态，以便在反向传播期间用它们计算梯度。使用重计算时，我们通常只会在模型架构沿途的少数关键点存储激活，丢弃其余激活，并在反向传播期间从最近保存的激活即时重新计算它们，基本上就是重新执行前向传播的一个子部分，用计算换显存。它通常像这样：

将鼠标悬停在网络元素上可以查看其详细信息

有几种选择要存储哪些关键激活的策略：

  * **Full**：我们在 Transformer 模型每一层之间的过渡点 checkpoint 激活。这通常称为 `full` 策略，因为它需要穿过每一层做一次前向传播，本质上是在反向传播期间额外增加了一次完整前向传播。这个策略节省的显存最多，但在计算上代价最高。它通常会让计算成本和时间增加最多 30-40%，非常明显。
  * **Selective**：一般来说，我们可以比 full 做得更好。重计算论文的作者做了详细分析，研究哪些激活增长得最大，并且在 FLOPs 意义下重计算成本最低。结果发现注意力计算属于这一类，因此我们通常可以丢弃它们，并专注于 checkpoint 代价更高的前馈计算。对于 GPT-3（175B）模型，这意味着 **激活显存减少 70%，计算成本仅增加 2.7%**。

在 DeepSeek V3 等近期模型中，会执行选择性 checkpointing，并通过存储更小尺寸的注意力激活，也就是使用所谓的“Multi-Head Latent Attention”（MLA），来优化激活显存占用。

让我们看看在实践中，重计算策略能多么显著地降低显存占用，以及选择性重计算如何在节省显存和重计算成本之间取得很好的平衡：

这里还有一个清晰可见的趋势：对于较小模型，长序列的激活扮演更重要的角色，因此重计算的效果会更加明显。

📝 注

当你衡量训练设置在使用 GPU/TPU/加速器方面有多高效时，通常会希望把重计算纳入考虑，用来计算总 FLOPS（Floating point operations per second），并将它与 GPU/TPU/加速器的理论最大 FLOPS 比较。在计算一个训练 step 的 FLOPS 时纳入重计算，会得到一个叫做“hardware FLOPS”的值，它是在加速器上实际执行的操作数。把这个数除以训练 step 的持续时间和加速器的最大 FLOPS，就得到 **_Hardware FLOPS Utilization (HFU)._**

不过，归根结底真正重要的是在给定数据集上训练一个模型所需的端到端时间。因此，当比较不同 GPU/TPU/加速器时，如果其中一种加速器例如拥有足够显存，可以跳过重计算，从而每秒执行的操作数更少（HFU 更低），但训练更快，那么它应该被奖励，而不是被惩罚。因此，另一种做法是计算所谓的 **_Model FLOPS Utilization (MFU)_**；与 HFU 相比，它只考虑模型前向+反向传播所需的操作，不把重计算计入测量的 FLOPs。因此，这个值比训练实现本身更特定于模型。

如今大多数训练框架都使用 FlashAttention（我们会在后面介绍），它在优化策略中原生集成了激活重计算：在反向传播中重新计算注意力分数和矩阵，而不是存储它们。因此，大多数使用 Flash Attention 的人其实已经在使用选择性重计算。

**如你现在所理解的，激活重计算会因为重计算而略微增加 FLOPs 数量，同时显著降低显存访问开销。**

这种取舍在具有小容量高速内存的硬件上尤其有利，例如 GPU，因为访问内存通常比执行计算更慢。尽管会引入额外操作，总体效果通常仍是计算也更快，同时显存占用大幅降低。

现在我们已经学习了重计算，就可以像上面图中看到的那样驯服激活显存占用！

然而，激活仍然对 batch size 呈线性依赖，而我们上面条形图中的所有 profile 都使用 `bs=1`，所以当我们转向更大的 batch size 时，它可能又会成为问题。不要灰心，因为我们工具箱里还有第二个工具：**_梯度累积_** 前来救援！

### 梯度累积

梯度累积是一种非常直接的避免显存爆炸的方法，它将我们的 batch 拆分成微批。我们会在每个微批上依次执行前向和反向传播、计算梯度，并且顾名思义，在执行 optimizer step 之前把所有微批的梯度加总。在实践中，优化步骤不是基于梯度之和，而是基于梯度平均值执行，这样结果就与梯度累积步数无关。

我们把每次前向传播的 batch size 称为 `micro batch size`（微批大小，mbs）。我们把每次 optimizer step 之间的总 batch size 称为 `global batch size`（全局批大小，gbs）。如果每 8 次前向/反向传播执行一次 optimizer step，那么 `global batch size` 就是 `micro batch size` 的 8 倍。

因此，我们现在称为 `global batch size` 的东西，对应于前面为了简单起见一直称为 `batch size` 的东西（现在我们把术语说得更精确，以避免歧义）。

使用梯度累积时，全局批大小可以简单计算如下：

bs = gbs = mbs \times grad\\_acc

梯度累积让我们可以有效地把 batch size 增加到无穷大（甚至更远！），同时显存占用保持不变。梯度累积也兼容激活重计算，可以进一步降低显存。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/gradaccumulation_diag.png)

使用梯度累积意味着我们需要保留用于累积梯度的缓冲区，这些缓冲区会在整个训练 step 中持续存在。而没有梯度累积时，在反向传播中计算梯度的同时会释放激活显存，因此峰值显存更低。

梯度累积通过只计算部分微批，让我们能够降低随 batch size 线性增长的激活显存。

**不过，一个缺点是，梯度累积要求每个优化步骤执行多次连续的前向/反向传播，因此会增加计算开销并减慢训练。没有免费的午餐！**

但如果你仔细跟到这里，可能已经注意到，每个微批的前向/反向传播其实可以并行运行。前向/反向传播彼此独立，唯一差别是输入样本不同。看来是时候把训练扩展到不止一张 GPU 了！

在此之前，我们先快速看看如何可视化计算和通信，简单了解分布式训练工具箱中最有用的工具之一：**profiler**。这个工具对于理解和验证 GPU 之间的通信与计算如何发生、瓶颈在哪里会非常有用。

#### 分析 GPU 计算和通信

PyTorch 的 [profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) 允许我们追踪并可视化训练期间 CPU 和 GPU 上到底发生了什么。它原生集成在 PyTorch 中。我们来看看如何使用它：

with torch.profiler.profile( activities=[ torch.profiler.ProfilerActivity.CPU,
torch.profiler.ProfilerActivity.CUDA, ],
schedule=torch.profiler.schedule(wait=1, warmup=1, active=3),
on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/profile'),
with_stack=True ) as prof: for step in range(steps): train_step() prof.step()

这会生成一条 trace，我们可以在 TensorBoard 或 Chrome 的 trace viewer 中将其可视化。trace 会显示：

  * CPU 线程异步向 GPU 启动 kernels
  * 多个 CUDA streams 并行处理计算和通信
  * kernel 执行时间和显存分配

![profile_trace_annotated.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/profile_trace_annotated.png)

示例 trace 展示了 CPU 线程异步向 GPU 启动 kernels，计算 kernels 和通信在不同 CUDA streams 上并行发生

trace 有助于识别如下瓶颈：

  * 本可重叠却顺序执行的计算和通信
  * 等待数据传输导致的 GPU 空闲时间
  * CPU 和 GPU 之间的内存移动
  * 来自 CPU 的 kernel 启动开销

理解这些模式对于优化分布式训练性能至关重要。例如，trace 会清楚显示梯度同步是否像我们稍后要讨论的那样，与反向计算正确重叠。

现在，让我们准备一台更大的工作站 🖥️，带上几张 GPU，开始研究第一种扩展技术：_**数据并行**。正如我们会看到的，它只是梯度累积的并行版本_。

## 数据并行

你的浏览器不支持音频元素。

为了给你的阅读体验增加一点播客氛围，你可以一边阅读，一边收听 NotebookLM 主持人讨论本书后续小节。

数据并行（DP）的思想是把模型复制到多张 GPU 上（我们把这些副本称为“model instances”），并在每张 GPU 上对不同的数据微批并行执行前向和反向传播，因此得名 Data Parallelism。你可能已经在简单训练示例中见过数据并行，但你很快会看到，我们会在本节深入得多地讨论它，所以即使你已经了解总体方法，也请继续看下去。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_diagram.png)

如果你不熟悉 broadcast、gather 或 all-reduce 这类分布式通信模式，我们在 A0：Parallel Programming Crash Course 中准备了一个简短速成课。

每张 GPU 使用不同微批，意味着每张 GPU 上会有不同的梯度。因此，为了让不同 GPU 上的模型实例保持同步，来自这些模型实例的梯度会使用一种称为 “all-reduce” 的操作求平均；这个操作发生在反向传播期间、optimizer step 之前。

这涉及我们的第一个“分布式通信”原语：_**all-reduce_**，它处理 GPU 实例和节点之间的同步与通信。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_overlap1.svg)

一个朴素的 DP 实现会直接等待反向传播完成，以便拿到所有梯度，然后在所有 DP ranks 上触发一次 all-reduce 来同步这些梯度。但这种先计算、后通信的顺序步骤是 **A BIG NO!** 因为我们不希望 GPU 像上图那样在通信发生时闲置。

相反，我们应该尽可能尝试将通信与计算重叠，使它们尽量同时发生。

我们来看看三个优化，它们能让我们比第一个朴素实现好得多！

#### **第一项优化：** 将梯度同步与反向传播重叠

刚才描述的朴素 DDP 方法的主要缺点是，反向传播（_计算_）之后，我们必须等待梯度同步（_通信_），然后才能更新参数。我们能不能把这部分通信与计算重叠？答案是可以！

如上图所示，某一层的梯度（红色框）甚至可以在更早层的梯度（左侧红色框）计算出来之前就被收集并求和。例如，一旦最后一层的反向传播完成（最右侧的最后一个框），这些梯度就可以在更早层的反向计算继续向左推进时就已经被收集并求和。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_overlap2.svg)

在 PyTorch 中，可以通过给每个参数附加一个 _all-reduce hook function_ 来实现这一点。一旦某个参数的梯度准备好，就触发一次 all-reduce 操作，而其他参数的梯度仍在计算中。这种方法将大多数 all-reduce 操作与梯度计算重叠，从而提升效率。下面是一个用于附加 hook 的简单函数：

def register_backward_hook(self, hook): """ Registers a backward hook for all
parameters of the model that require gradients. """ for p in
self.module.parameters(): if p.requires_grad is True:
p.register_post_accumulate_grad_hook(hook)

重叠计算和通信会减少整个模型等待梯度同步所花的时间。梯度同步可以（至少部分地）与反向传播并行发生，从而显著加速数据并行。下面是一个带同步重叠的朴素 DP 完整实现：

👉 Picotron 中带重叠的朴素 DP 实现（点击展开）

这是我们第一个“ _重叠计算和通信_ ”的例子，我们会在这篇 blog post 中多次讨论它；它是最大化扩展效率的一项关键技术。不过我们还可以进一步提高效率！

#### **第二项优化：** 对梯度分桶

GPU 操作通常在大张量上执行时更高效，而不是在许多小张量上运行许多操作。通信操作也是如此。因此，我们可以有利地把梯度分组到 bucket 中，并对同一个 bucket 内的所有梯度发起一次 all-reduce，而不是对每个梯度分别执行独立的 all-reduce。它通常看起来如下：

![dp_overlap3.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_overlap3.svg)

可以把它想象成发货前把物品装进箱子。发送少数几个大箱子比发送许多小箱子更高效。通过对每个 bucket 执行一次 all-reduce 操作，我们可以显著降低通信开销，并加速通信操作。

下面是一个带 bucketing 的代码实现：

👉 Picotron 中的 Bucket DP 实现（点击展开）

#### **第三项优化：** 与梯度累积的相互作用

最后，正如我们之前看到的，梯度累积通过在使用 `optimizer.step()` 更新参数前执行多次前向和反向传播来工作。当把梯度累积与数据并行结合时，我们需要谨慎选择何时同步梯度。

在朴素版本中，累积期间每次反向传播后都会自动触发一次 all-reduce 操作，这是次优的，因为只在最后一步之后做一次 reduce 会有相同效果，同时减少开销。

在 PyTorch 中，通常通过在不需要归约的反向传播上添加 [`model.no_sync()`](https://github.com/pytorch/pytorch/blob/5ea67778619c31b13644914deef709199052ee55/torch/nn/parallel/distributed.py#L1408-L1435) 装饰器来解决，它会禁用梯度同步。

📝 注

执行通信操作时，张量在内存中必须是连续的，以避免冗余内存拷贝。为了以最优方式执行这一点，我们通常会专门为通信预分配与激活或模型参数大小相当的连续缓冲区。虽然这会加速通信，但它也会在一定程度上增加训练期间的峰值显存占用。

现在我们看看这对全局批大小意味着什么。

### 重新审视全局批大小

我们可以把新加入的数据并行和梯度累积参数纳入 batch size 方程：

bs = gbs = mbs \times grad\\_acc \times dp

这里 grad\\_acc 是梯度累积步数，dp 是用于数据并行的并行实例数量。

给定一个目标全局批大小，我们就可以用梯度累积步数换取数据并行进程，从而加速训练。

在实践中，人们倾向于尽可能最大化数据并行节点（DP）的数量，而不是梯度累积，因为数据并行天然是并行的，不像梯度累积具有顺序性质。然后，当只扩展数据并行还不足以达到目标全局批大小、但又没有更多 GPU 时，再在数据并行之上加入梯度累积来达到目标。

进一步阅读 Data Parallelism 的一个好资源是
<https://siboehm.com/articles/22/data-parallel-training>。

能够把训练分布到不同样本上，为我们提供了第一个并行化维度，因此这是 1D 并行（我们会逐步介绍另外 4 个维度）。

### 到目前为止的旅程

我们快速总结一下如何搭建第一个 1D 并行训练，并给出一个最优数据并行设置的草案配方：

  1. 我们首先应该确定最佳的以 tokens 计的（全局）batch size（`GBST`），可以通过查阅文献或运行实验测量模型收敛情况来确定。
  2. 然后选择训练的序列长度，同样可以通过查阅文献或运行实验来确定。一般来说，对我们今天拥有的评测而言，2-8k tokens 表现得可靠而良好（这里我们不会深入训练配方，但团队通常会在训练末期增加序列长度，在混合数据中加入一些更长上下文的数据样本，以达到如今更长的上下文大小）。
  3. 现在我们知道了 batch size（gbs）。可以通过不断增加本地 batch size，直到显存不足，来找到单张 GPU 上的最大本地 batch size（mbs）。
  4. 最后，我们确定目标 DP 可用的 GPU 数量。GBS 与 DP 的比值给出了达到所需 GBS 还需要的梯度累积步数。

例如，DeepSeek 和 Llama 模型在主预训练阶段使用 4k tokens 序列长度进行训练。  
  
2-8k 适合预训练的原因是，网页上更长的文档非常罕见。详细分析见 [Harm 的博文](https://www.harmdevries.com/post/context-length/)。

如果梯度累积比例低于 1，也就是我们有太多 GPU，俗称 GPU-rich 🤑（！），那么我们可以选择不使用全部 GPU，探索更大的全局批大小，或者测试更低的 MBS 是否会加速训练。在后一种情况下，我们最终会优先考虑吞吐量而不是单个 GPU 的计算效率，也就是使用比可行最大值更小的 MBS 来加速训练。

是时候看一个具体例子了：假设我们想训练一个近期模型，GBS 为 4M tokens，序列长度为 4k。那么我们的 batch size 将是 1024 个样本（我们选择最接近的 2 的幂）。假设我们观察到单张 GPU 的显存只能容纳 MBS=2，并且我们有 128 张 GPU 可用于训练。这意味着通过 4 个梯度累积步，我们将达到每个训练 step 1024 个样本或 4M tokens 的目标。那么如果我们突然有 512 张 GPU 可用呢？我们可以保持 MBS=2，并将梯度累积步数设为 1，从而实现相同的 GBS 和相同的训练，同时训练更快！

📝 注

请记住，在 512+ GPU 规模下，取决于所用网络，通信操作会开始受 _ring latency_（信号沿环传播一周所需的时间）限制，这意味着我们不再能完全重叠 DP 通信。这会降低我们的计算效率并影响吞吐量。在这种情况下，我们应该开始探索其他可并行化的维度。

虽然数据并行可以很好地将 all-reduce 梯度同步与反向计算重叠，从而节省时间，但在大规模下这种收益会开始失效。为什么？因为随着我们加入越来越多 GPU（数百甚至数千张），它们之间的协调开销会显著增长，网络需求也会变得过大，以至于抵消收益。结果是，每向系统添加一张 GPU，我们的设置就会变得越来越低效。

让我们通过一些 benchmark 看看实际情况：

我们看到，在超过某个限制后，吞吐量会开始显著下降，而每张 GPU 的显存占用保持不变，不受增加更多 DP ranks 的影响。

**数据并行是我们第一个（简单的）将训练扩展到更多 GPU 的策略。这项技术像梯度累积一样工作，但会并行化微批上的前向和反向传播，从而增加吞吐量！**

敏锐的读者可能已经注意到，这里假设我们至少能把一个输入样本的前向传播（mbs _=1)_ 放进 GPU 显存。这并不总是成立！可以看到，即使启用了激活重计算，更大的模型也无法放进单张 GPU：

提示：你可以通过乘以 2 来快速粗略估计模型参数所需的最小显存，例如 70B → 140GB（=133GiB）

我们还看到，在一定扩展级别以上，数据并行开始受到通信开销限制。对于这些更大的模型或大的 batch size，我们还有其他选择吗？幸好有一些解决方案。它们要么会把一些张量移动到 CPU，要么会把权重/梯度/优化器状态张量切分到多张 GPU 设备上！让我们开始深入了解它们。

切分主要有两类方法：并行（张量、上下文或流水线并行）和分片（DeepSpeed ZeRO 或 PyTorch FSDP）。这两类方法在某种程度上是正交的，实际上也可以组合使用！

分片范式与 DP 关系紧密，所以我们先通过研究 ZeRO 方法来看看它！

### ZeRO（**Ze** ro **R** edundancy **O** ptimizer）

在本节中，我们将介绍 DeepSpeed ZeRO（**Ze** ro **R** edundancy **O** ptimizer），这是一项显存优化技术，旨在减少 LLM 训练中的显存冗余。

虽然数据并行是一种高效的扩展训练方式，但在每个 DP rank 上朴素复制优化器状态、梯度和参数会引入显著的显存冗余。ZeRO 通过沿数据并行维度对优化器状态、梯度和参数分区来消除显存冗余，同时仍允许使用完整参数集合进行计算。这有时需要 DP ranks 之间进行更多通信，而这些通信可能能完全重叠，也可能不能，我们接下来会看到！

本文将重点介绍 ZeRO-1 到 ZeRO-3，因为这应该能让你大致了解它如何帮助降低显存，同时展示需要考虑的取舍。你可以在 [DeepSpeed docs](https://www.deepspeed.ai/tutorials/zero/) 中找到更多 ZeRO 变体。

这种方法被组织成 ZeRO 的三个可能优化阶段：

  * ZeRO-1：优化器状态分区
  * ZeRO-2：优化器状态 + 梯度分区
  * ZeRO-3（也称为 FSDP，即 “Fully Sharded Data Parallelism”）：优化器状态 + 梯度 + 参数分区

当我们说分区时，意思是沿 DP 轴进行分区，因为 ZeRO 是数据并行的一部分。稍后我们会看到，也可以沿其他轴分区。

你可能会注意到，可分片的东西里没有激活。由于模型的每个 DP 副本接收不同的微批，每个 DP rank 上的激活也不同，所以它们不是重复的，因此不能被分片！

我们来更仔细地看看每个 ZeRO 阶段的分区能帮我们节省多少显存！

#### 重新审视显存占用

你很可能还记得上一节中标准训练期间优化器状态、梯度和参数的显存占用。我们把模型的参数量称为 \Psi（之前是 N，但这里使用原始 ZeRO 论文的记号）。在混合精度训练中（更多细节见后面的章节），使用 Adam 优化器时，我们需要存储的每一项显存占用如下：

  * 模型参数（半精度，即 bf16/fp16）：2\Psi
  * 模型梯度（半精度，即 bf16/fp16）：2\Psi
  * fp32 中的模型参数和优化器状态：4\Psi + (4\Psi + 4\Psi)
  * fp32 中的模型梯度：4\Psi（可选，只有当我们想以 fp32 累积梯度时才计入）

如果不在 fp32 中累积梯度，总显存消耗就是 2\Psi + 2\Psi + 12\Psi；如果累积，则是 2\Psi + 6\Psi + 12\Psi。为简单起见，我们现在先关注没有 fp32 梯度累积的情况；不过你只需把额外字节加到梯度项中即可，而这个梯度项会受到 ZeRO-2 和 ZeRO-3 的影响。

ZeRO 的思想是将这些对象在 DP ranks 之间分片，每个节点只存储这些内容的一片，并在需要时重构，从而按数据并行度 N_d 划分显存占用：

![zero_memory.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/zero_memory.svg)

这里 \Psi 表示参数数量，k 表示优化器状态的显存乘数（如我们刚刚看到的，对 Adam 来说 k=12），N_d 表示 DP degree。

我们通过探索每个 ZeRO 阶段的工作方式来解释这张图及其数值。先从 ZeRO-1 开始。

#### ZeRO-1：分区优化器状态

在 vanilla DP 中，所有 ranks 在反向传播后收集相同的梯度，并同时执行相同的 optimizer step。这看起来有大量重复工作。我们能否避免它，同时降低显存占用？

在 ZeRO-1 中，优化器状态被分区成 N_d 个相等部分，其中 N_d 是 DP degree。这意味着分布在每个 DP rank 上的每个模型副本只跟踪优化器状态中的 \frac{1}{N_d}。在优化步骤期间，只有 \frac{1}{N_d} 的 float32 权重会被更新。

然而，在前向传播期间，每个副本都需要所有参数，因此我们需要在 optimizer step 后添加一次额外的 **_all-gather_**（这是我们遇到的第二类 collective communication primitive！），这样每个模型副本都拥有完整的更新后权重集合。

这解释了上图中的显存公式 2\Psi + 2\Psi + \frac{k\Psi}{N_d}！下面总结单个训练 step 的操作序列：

  * 每个副本使用相同且完整的一组 bf16 参数进行前向传播，但副本之间的微批不同
  * 每个副本都会在反向传播中产生完整的梯度张量集合；不同副本的张量集合相同，但由于微批不同，梯度数值不同
  * 对梯度执行一次 reduce-scatter（我们会在下面的图中解释 reduce-scatter 原语）
  * 每个副本在其本地优化器状态上执行 optimizer step（只有 \frac{1}{N_d} 的优化器状态），得到更新后的 \frac{1}{N_d} fp32 参数，然后可以将其转换成完整 bf16 参数集合中的 \frac{1}{N_d}。
  * 在 bf16 参数之间执行一次 all-gather，把缺失切片发送回每个副本。这是 ZeRO 中的新操作，在 vanilla DP 中不会使用。

注：reduce-scatter 比 all reduce 快 2 倍！_耶，第三个通信原语！_

你可能会想，这个 "reduce-scatter" 操作到底是什么，以及整个过程看起来怎样。让我们借助下面的图把它画得更直观一些。我们会走过一次前向/反向传播循环的所有步骤：

![dp_zero1.gif](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_zero1.gif)

在实际通信方面，与 vanilla DP 相比，ZeRO-1 会把我们的 "all-reduce" 梯度通信改为 "reduce-scatter" 操作，并在 optimizer step 后对所有参数增加一次 all-gather 操作。它看起来如下：

![dp_zero1_overlap.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_zero1_overlap.svg)

如果你一直跟到这里，会记得在 vanilla DP 中，我们可以将 all-reduce 梯度通信与反向传播计算重叠。在 ZeRO-1 中，我们也可以研究如何高效重叠新增的 bf16 参数 all-gather。主要有两种策略：

  * 在 optimizer step 期间：可以在优化器更新部分参数后立即发起 all-gather。这允许通信有可能与其他参数更新重叠。
  * 在前向传播期间：可以将每一层参数的 all-gather 与前向传播重叠。

📝 注

不幸的是，这些技术并不容易实现，需要复杂地使用 hooks/bucketing。在实践中，我们可以直接使用 PyTorch 原生的 ZeRO-3/FSDP 实现，并将 FSDPUnit 设置为整个模型，更多细节稍后介绍。

在 ZeRO-1 中，优化器状态已经被分区，这意味着每个副本只更新 \frac{1}{N_d} 的优化器状态。敏锐的读者一定已经注意到，实际上没有必要一开始就在所有 DP ranks 上拥有全部梯度，因为优化步骤只需要其中一个子集。认识一下 ZeRO-2！

#### ZeRO-2：加入**梯度分区**

既然每个副本只需要拥有与优化器状态分片对应的梯度分片，那么像分片优化器状态一样分片梯度也很合理。在反向传播期间，我们不再对梯度执行 all-reduce，而是只执行一次 **_reduce-scatter_** 操作！这样每个 rank 只在显存中保留所需的 \frac{1}{N_d} 梯度，相比 ZeRO-1 能节省更多显存。

在 FP32 梯度累积的情况下，我们只需要保留 \frac{1}{N_d} 的 fp32_grads，在其中累积来自 reduce-scatter 的 bf16 grads。并且在 optimizer step 中使用这 \frac{1}{N_d} 的 fp32_grads。

![dp_zero2.gif](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_zero2.gif)

现在很容易看出，分片梯度会得到 2\Psi + \frac{2\Psi+k\Psi}{N_d}，随着 N_d 增大，相比基线最多可将显存占用降低到 1/8（即 8x reduction）。在通信方面，应用的流程与 ZeRO-1 相同，唯一区别是我们一边通信一边释放。总体来看，ZeRO-2 因此在通信方面也等价于 vanilla DP 训练。

在通信方面，ZeRO-2 与 ZeRO-1 类似，它们都需要对梯度做 reduce-scatter，并对所有参数做 all-gather。

![dp_zero2_overlap.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_zero2_overlap.svg)

注：你可能会注意到，使用 ZeRO-2 相比 ZeRO-1 并没有真正的额外开销，而事实上 ZeRO-2 通常是最佳选择。

现在我们也分片了梯度，我们完成了吗，还是还能继续薅出收益？嗯，某种程度上可以。ZeRO-3 登场！

#### ZeRO-3：加入**参数分区**

对于 Stage 3，我们把上面在 DP 副本之间分片优化器状态和梯度的方法扩展到分片模型参数。

📝 注

在 PyTorch 原生实现中，这个阶段也叫 FSDP（Fully Sharded Data Parallelism）。这篇博文中我们只称它为 ZeRO-3，但你在任何看到它的地方都可以把它理解为 FSDP。

那么，如果模型的所有部分都分布在各处，实践中该如何做前向或反向传播呢？很简单，我们在需要时按需 gather 它们。在前向传播中，它看起来如下：

![dp_zero3_fwd.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_zero3_fwd.svg)

因此，在执行前向传播并顺序穿过各层时，我们会按需取回必要参数，并在不再需要它们时立即从显存中清除。反向传播的工作方式相同，只是流程反过来，并且我们会产生梯度分片：

![dp_zero3_bwd.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_zero3_bwd.svg)

另一个问题是，我们需要在整个前向和反向 step 中连续执行这些 all-gather。与 ZeRO-2 相比，这相当于在**一个训练 step** 中额外执行 2\cdot \text{num\\_layers} -1 次 all-gather，每次都会带来一点 **base latency** 开销，如下图所示：

![dp_zero3_overlap.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/dp_zero3_overlap.svg)

前向传播期间，我们在需要参数时对参数执行 all-gather，因此有 \Psi 的通信税。由于我们在前向传播中使用完参数后会立即丢弃它们，所以反向传播期间还需要再做一次 all-gather，从而又产生 \Psi 的通信税。最后，我们还需要像 ZeRO-2 一样对梯度执行相同的 **_reduce-scatter_**，这也花费 \Psi 的通信量，于是总通信成本达到 3\Psi，而 ZeRO-2 是 2\Psi。

这听起来可能像是很大的通信开销，但实际上还好，因为我们可以把下一层参数的通信与当前层的前向传播重叠，这称为 **prefetching**。通过 prefetching，我们会在前向传播中执行当前 _Layer n_ 的 forward 时，"all-gather" *Layer n+1* 的权重；类似地，在执行 _Layer n_ 的 backward 时，"all-gather" _Layer n-1_ 的权重。当然，只有在 DP 扩展不过多时，这种重叠才成立。（经验法则是 DP 不应超过 512）

从显存角度看，我们的方程现在达到了最终形式 \frac{2\Psi +2\Psi+k\Psi}{N_d}，这意味着如果能增加 DP rank，至少对于模型相关参数而言，我们可以无限降低显存占用。注意，它对中间激活没有帮助；对此我们可以像前几章看到的那样使用激活重计算和梯度累积。

**让我们总结一下目前关于 DP 和 ZeRO 的旅程：我们已经看到，可以通过 DP 显著增加训练吞吐量，也就是简单地通过添加更多模型副本来扩展训练。借助 ZeRO，我们甚至可以训练通常无法放进单张 GPU 的模型，方法是在 DP 之间分片参数、梯度和优化器状态，同时付出较小的通信成本。**

如果你想阅读更多关于 FSDP1、FSDP2 以及围绕它们的一些实现复杂性的内容，可以花点时间看看[这篇很好的博文](https://christianjmills.com/posts/mastering-llms-course-notes/conference-talk-012/)。

不过这里存在一个限制：只有当模型的一层能放进单张 GPU 时，DP 才能工作；而 ZeRO 只能分区参数、梯度和优化器状态，不能分区激活显存！我们回忆一下激活显存讨论，这部分显存会随序列长度和 batch size 扩展。当然，我们可以直接限制它们，但在实践中，我们不希望因为硬件而只能用短序列长度训练。

为了解决这些问题，是时候探索一个新的、正交的并行轴了：张量并行（TP）。不同于依赖大量参数通信的 ZeRO-3，TP 提出在设备之间分片参数、梯度、优化器状态和激活，并且不需要在 GPU 之间通信模型参数。

什么？这怎么可能？！让我们一起探索这种看似神奇的方法吧！🙂

## 张量并行

你的浏览器不支持音频元素。

为了给你的阅读体验增加一点播客的感觉，阅读时也欢迎收听
NotebookLM 主持人讨论本书下面这些章节的内容。

前面我们已经用 ZeRO 对模型参数、梯度和优化器状态做了分片，但一旦激活显存超过我们的显存预算，就会碰到瓶颈。
欢迎来到张量并行 (TP)：这是一种会对权重、梯度、优化器状态以及激活都做分片的方法，而且不需要在计算之前把它们全部 gather 起来。
听起来像是在做梦！我们先来看张量并行如何用于简单的矩阵乘法。

张量并行利用了矩阵乘法 A \times B 的数学性质。为了理解它的工作方式，我们先看两个使这种并行化可行的基本等式：

\begin{aligned} &\text{1.} \quad A\cdot B = A \cdot \begin{bmatrix} B_1 & B_2 &
\cdots \end{bmatrix} = \begin{bmatrix} AB_1 & AB_2 & \cdots \end{bmatrix} \\\
&\text{2.} \quad A\cdot B =\begin{bmatrix} A_1 & A_2 & \cdots \end{bmatrix}
\begin{bmatrix} B_1 \\\ B_2 \\\ \vdots \end{bmatrix} = \sum_{i=1}^n A_i B_i
\end{aligned}

这意味着我们可以通过两种方式计算矩阵乘积：1) 分别乘以 B 的每一列，或者 2) 分别乘以每一行并合并结果。在神经网络里，矩阵乘法更常表示为下面这种形式：X \times W，其中：

  * X 表示输入或激活值
  * W 表示 `nn.Linear` 的权重

实际中，一个很小的运算示例如下：

![TP diagram](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tp_diagram.svg)

我们来看看如何并行化这个运算！在张量并行中，张量会沿某个特定维度被切成 N 个分片，并分布到 N 张 GPU 上。矩阵既可以按列切分，也可以按行切分，从而得到行并行和列并行。下面我们会看到，选择按行分片还是按列分片，会需要不同的通信原语。

第一种选择是使用按列分片（也称为 **_column-linear_**）：我们会把完整的输入矩阵复制到每个 worker，这需要一个叫做 **_broadcast_** 的操作，并把权重矩阵切成列。随后用输入分别乘以这些局部权重矩阵，最后用 **_all-gather_** 操作合并结果。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tp_diagram2.png)

下面是按列张量并行的代码实现：

👉 Picotron 中的列并行 TP 实现（点击展开）

第二种选择叫做按行分片（也称为 **_row-linear_**）：细心的读者可能已经猜到，row-linear 意味着我们把权重矩阵切成若干行块。不过，这也要求我们切分输入，因此需要的是 **_scatter_** 操作，而不是 column-linear 分片里使用的 broadcast。每个 worker 上的结果已经具有正确的形状，但最终结果需要把它们相加，所以这种情况下需要 all-reduce 操作。

这里我们看到了第四个分布式原语：**_scatter_**！

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tp_diagram3.png)

下面是按行张量并行的实现：

👉 Picotron 中的行并行 TP 实现（点击展开）

现在我们已经有了 TP 的基本构件，接下来看看如何在一个 Transformer 层内部有效地组合它们！

### Transformer Block 中的张量并行

为了制定一套可遵循的策略，我们先从玩具示例转到真实模型的构建块。Transformer 模型由两个主要构建块组成：前馈层 (MLP) 和多头注意力 (MHA)。我们可以把张量并行应用到二者上。

前馈部分可以通过一个 “Column linear” 后接一个 “Row Linear” 来并行化，这在前向传播中相当于用 broadcast 复制输入，再用 all-reduce。在实际训练中，如果我们能够确保输入已经在 TP rank 之间同步，就不需要这个 broadcast。相比先用 "Row Linear" 再接 "Column Linear"，这个设置更高效，因为我们可以跳过两个切分操作之间的中间 all-reduce。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tp_diagram4.png)

现在我们已经为 Transformer 的前馈部分找到了一个高效方案，再来看看多头注意力块 (MHA)。

我们通常可以采用类似方法：Q、K、V 矩阵按列并行方式切分，输出投影则沿行维度切分。对于多头注意力，列并行方法有一个非常自然的解释：每个 worker 计算一个头或一部分头的注意力。同样的方法也适用于 [**_multi-query_** (MQA)](https://arxiv.org/abs/1911.02150) 或 [**_grouped query attention_** (GQA)](https://arxiv.org/abs/2305.13245)，其中 key 和 value 在 query 之间共享。

不过值得注意的是，张量并行度不应该超过 Q/K/V head 的数量，因为每个 TP rank 上都需要完整的 head（否则我们就无法在每张 GPU 上独立计算 attention，并且需要额外的通信操作）。如果使用 GQA，TP 度实际上应该小于 K/V head 的数量。例如，Llama-3 8B 有 8 个 Key/Value head，因此张量并行度最好不要超过 8。如果对这个模型使用 TP=16，就需要在每张 GPU 上复制 K/V head，并确保它们保持同步。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tp_full_diagram.png)

最后要注意，张量并行仍然不是训练中的万能解法。我们在模型的计算路径上直接加入了多个分布式通信原语，因此很难把它们完全隐藏起来或与计算重叠（不像我们在 ZeRO 中所做的那样）。最终性能会取决于计算和显存收益与新增通信开销之间的权衡。我们来说明这一点：

![Forward pass in Tensor Parallelism](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tp_overlap.svg)

通过执行块矩阵乘法，并配合异步通信/计算，可以部分隐藏这类通信。

观察张量并行 MLP（Attention 也类似）的操作时间线，我们能更好地理解其中的权衡。在每个 decoder layer 的前向传播中，我们会在 AllReduce 操作处遇到一个同步点，它无法与计算重叠。这种 _exposed communication_ 开销是必要的，因为需要先把张量并行 rank 上的局部结果合并起来，最终 LayerNorm 才能应用。

例如，Megatron-LM/Nanotron 实现了 all-gather 与 FC1 计算的部分重叠：矩阵乘法结果的一部分会在另一部分仍在计算时就开始发送给另一张 GPU。

张量并行确实有助于减少矩阵乘法中的激活显存，因为中间激活会分片到多张 GPU 上。不过，对于 LayerNorm 等操作，我们仍然需要 gather 完整激活，这意味着我们拿不到本可获得的全部显存收益。此外，TP 会引入大量通信需求，而且高度依赖网络基础设施。这个特定 AllReduce 无法完全被计算掩盖/无法完全与计算重叠，因此它会直接加入前向传播的关键路径。

这个方向仍然是一个活跃研究领域，最近的工作如 Domino 正在探索新的技术，以最大化这种重叠。

我们来更仔细地看看随着 TP 度扩展时的权衡：

提高 TP 会导致单 GPU 吞吐量下降（左图），但能够处理更大的 batch size（右图），这说明了分布式训练中计算效率和显存可用性之间的权衡。

实践中，如上面左图所示，当扩展到超过 8 张 GPU 后，张量并行的通信开销会变得尤其明显。单节点内的张量并行可以利用高速 NVLink 互连，但跨节点时则需要更慢的网络连接。我们观察到，从 TP=8 到 TP=16 会出现显著下降，而从 TP=16 到 TP=32 的下降更陡。在更高并行度下，通信开销会变得非常高，很快主导计算时间。

话虽如此，张量并行通过把模型参数、梯度、优化器状态和激活（在一定程度上）分布到多张 GPU 上，为显存占用带来了重要收益。我们来看它对一个 70B 参数模型的影响：

提高张量并行度会降低每张 GPU 上模型参数、梯度和优化器状态所需的显存，直到我们可以开始把一个大模型放进由 8 张 GPU 组成的单节点中。

有没有办法从这项技术中获得更多收益？我们已经看到，层归一化和 dropout 仍然需要在每张 GPU 上 gather 完整激活，这会部分抵消显存节省。通过找到也能并行化这些剩余操作的方法，我们可以做得更好。

📝 注

关于张量并行训练中的层归一化，有一点很有意思：由于 all-gather 之后每个 TP rank 看到的是相同的激活，layer norm 权重在反向传播后其实不需要 all-reduce 来同步梯度。它们会在各个 rank 之间自然保持同步。不过，对于 dropout 操作，我们必须确保在 TP rank 之间同步随机种子，以维持确定性行为。

接下来我们探索张量并行的一个小而自然的扩展，叫做 **序列并行**，它做的正是这件事。

### 序列并行

**序列并行 (SP)** 是指把模型中不由张量并行 (TP) 处理的部分（如 Dropout 和 LayerNorm）的激活与计算也进行切分，但它不是沿 hidden dimension 切分，而是沿输入序列维度切分。

📝 注

序列并行这个术语有点被过度使用：本节中的序列并行与张量并行紧密耦合，并应用于 dropout 和 layer norm 操作。不过，当我们转向更长序列时，attention 计算会成为瓶颈，这就需要 Ring-Attention 等技术；这些技术有时也被称为 _Sequence Parallelism_，但我们会把它们称为 _Context Parallelism_，以区分这两种方法。所以每次看到序列并行，都请记住它是与张量并行一起使用的（不同于上下文并行，后者可以独立使用）。

这是必要的，因为这些操作需要访问完整的 hidden dimension 才能正确计算。例如，LayerNorm 需要完整的 hidden dimension 来计算均值和方差：

\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} +
\beta

其中 \mu = \text{mean}(x) 和 \sigma^2 = \text{var}(x) 是沿 hidden dimension h 计算的。

所以，即使这些操作的计算量很小，它们仍然需要显著的激活显存，因为它们需要完整的 hidden dimension。SP 允许我们改为沿序列维度切分，从而把这部分**显存**负担分片到多张 GPU 上。

实践中，我们会从左图变到右图：

![TP/SP diagram](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tp_sp_diagram.png)

这张图展示了我们如何使用不同的 collective operation（标记为 "f" 和 "g"）在张量并行区域与序列并行区域之间转换。关键挑战是，在保持低显存占用和正确性的同时，高效管理这些转换。

在前向传播中：

  * "f" 是 no-op（无操作），因为激活已经在各 rank 上复制好了
  * "f*" 是 all-reduce，用于同步激活并确保正确性

在反向传播中：

  * "f*" 是 no-op，因为梯度已经在各 rank 上复制好了
  * "f" 是 all-reduce，用于同步梯度

这些 "f" 和 "f*" 操作被称为 **conjugate** 对，因为它们互相补充：一个在前向传播中是 no-op，另一个就在反向传播中是 all-reduce，反之亦然。

对于序列并行 (SP)，我们使用标记为 "g" 和 "g*" 的不同操作。具体来说，我们避免在 SP 区域使用 all-reduce，因为那会要求 gather 完整激活并增加峰值显存占用，从而违背 SP 的目的。

那么这里实际发生了什么？套用某个著名 LLM 的说法，我们一步一步来看：

**初始 LayerNorm（SP 区域）**

  * 输入张量 X1 _和 X2_ (b,s/2,h) 进入 LayerNorm，它们已经沿序列维度切分
  * 每张 GPU 在自己的序列块上独立计算 LayerNorm，并得到 Y1 _和 Y2_

**第一次转换（SP → TP）**

  * "g" 操作 (all-gather) 把 Y1 _和 Y2_ 合并回完整序列长度
  * 恢复 Y (b,s,h)，因为 column linear 需要完整的 hidden dimension h

**第一个 Linear（TP 区域）**

  * A1 是 column-linear，因此它沿 hidden dimension 切分 Y
  * GeLU 在每张 GPU 上独立应用
  * Z1* 是 (b,s,h/2)

**第二个 Linear（TP 区域）**

  * B1 是 row-linear，因此它会恢复 hidden dimension
  * W1 是 (b,s,h)

**最终转换（TP → SP）**

  * "g*" 操作 (reduce-scatter) 会为了前一个 row-linear 的正确性先做 reduce，同时沿序列维度 scatter
  * W1* 是 (b,s/2,h)

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tp_sp_diagram_zoomed.png)

序列并行的一个关键优势是，它降低了我们需要存储的最大激活大小。在只有张量并行时，我们必须在多个位置存储形状为 (b,s,h) 的激活。而有了序列并行后，由于我们总是要么沿序列维度切分，要么沿 hidden dimension 切分，最大激活大小会降低到 \frac{b \cdot s \cdot h}{tp}。

要追踪 TP 和 TP/SP 中所有以不同方式分片的部分确实有点困难。相信我们，我们自己也觉得很难对应，所以做了下面这张小表，总结前向传播期间激活（也就是 `hidden_states`）的形状如何沿 hidden dimension h 和 sequence dimension s 变化：

区域 | 仅 TP | TP + SP  
---|---|---  
进入 TP (Column Linear) | h: 分片（weight_out 被分片）  
s: 完整 | h: 分片（weight_out 被分片）  
s: **all-gather** 到完整  
TP 区域 | h: 分片  
s: 完整 | h: 分片  
s: 完整  
退出 TP (Row Linear) | h: 完整（weight_out 完整 + 为保证正确性执行 **all-reduce**）  
s: 完整 | h: 完整（weight_out 完整 + 为保证正确性执行 **reduce-scatter**）  
s: **reduce-scatter** 到分片  
SP 区域 | h: 完整  
s: 完整 | h: 完整  
s: 分片  
  
对于 embedding layer：

区域 | 普通 TP | TP + SP  
---|---|---  
Embedding Layer（在 vocab 上分片的 Row Linear） | h: 完整（weight_out 完整 + 为保证正确性执行 **all-reduce**）  
s: 完整 | h: 完整（weight_out 完整 + 为保证正确性执行 **reduce-scatter**）  
s: **reduce-scatter** 到分片  
  
通过使用序列并行，我们可以进一步节省激活显存，让 batch size 和 sequence length 超过仅用张量并行时可达到的范围。我们来看看这对前面那个 70B 模型示例意味着什么：

可以看到，我们再次大幅降低了每张 GPU 的最大显存占用，使我们能够在 TP/SP=16 时容纳 16k token 的序列长度，这比普通 TP 情况有所提升！（如上一节所见，TP=16 仍然有点大，但下一节我们会看到如何改进这一点。）

你可能会问，使用 TP+SP 是否比普通 TP 带来更多通信？答案是既是也不是。在普通 TP 的前向传播中，每个 Transformer block 有两个 all-reduce；而在 SP 中，每个 Transformer block 有两个 all-gather 和两个 reduce-scatter。因此 SP 的通信操作数量是 TP 的两倍。但由于 all-reduce 操作可以拆成一个 all-gather + reduce-scatter（见附录中的 A quick focus on Ring AllReduce 小节），它们在通信量上其实是等价的。反向传播也同理，因为我们只是使用每个操作的 conjugate（no-op ↔ allreduce，以及 allgather ↔ reducescatter）。

如果你一直很仔细，就会注意到我们说的是每层中有 4 个通信操作（Attention 2 个，MLP 2 个）。使用 Tensor + Sequence Parallelism 时，MLP 的 profiling 如下：

![tp_sp_overlap.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tp_sp_overlap.svg)

和普通 TP 一样，TP+SP 也不容易与计算重叠，因此吞吐量高度依赖通信带宽。这里同样和普通 TP 一样，TP+SP 通常只在节点内使用（把 TP 度限制在每个节点的 GPU 数量以内，例如 TP≤8）。

我们可以 benchmark 随着张量并行度扩展，这种通信开销如何变得越来越成问题。我们对一个 seqlen 为 4096 的 3B 模型测量 TP + SP 扩展时的吞吐量和显存利用率：

这里同样存在计算效率（左图）与显存容量（右图）之间的权衡。更高的并行度通过减少激活显存，可以处理显著更大的 batch size，但它们也会降低单 GPU 吞吐量，尤其是在超过一个与每节点 GPU 数量对应的阈值之后。

我们总结一下观察结果：

  * 对两种方法来说，当从 TP=8 移到 TP=16 时，我们都注意到最大的性能下降，因为这时通信从只在单节点内部 (NVLink) 进行，变成了节点间通信 (EFA)
  * 使用 TP + SP 带来的激活显存节省，帮助我们容纳比单独 TP 大得多的 batch

**我们已经看到，TP 如何通过沿 hidden dimension 切分 attention 和 feedforward 操作，帮助我们把激活分片到多张 GPU 上；也看到 SP 如何作为自然补充，通过沿 sequence dimension 切分来处理剩余操作。**

📝 注

由于 SP 区域中的 LayerNorm 操作的是序列的不同部分，它们在 TP rank 之间的梯度会不同。为了确保权重保持同步，我们需要在反向传播期间对它们的梯度做 all-reduce，类似于 DP 确保权重保持同步的方式。不过这只是很小的通信开销，因为 LayerNorm 的参数相对很少。

不过，TP 和 SP 有两个限制：1) 如果我们扩展序列长度，TP 区域中的激活显存仍然会爆炸；2) 如果模型大到即使用 TP=8 也放不下，那么由于节点间连接，我们会看到巨大的减速。

问题 1) 可以用上下文并行处理，问题 2) 可以用流水线并行处理。我们先来看上下文并行！

## 上下文并行

通过张量并行和序列并行，我们可以显著降低每张 GPU 的显存需求，因为模型权重和激活都会分布到多张 GPU 上。不过，当训练越来越长的序列时（例如扩展到每个序列 128k 或更多 token），我们仍可能超过单节点可用显存，因为在 TP 区域内部时仍然必须处理完整的序列长度。

此外，即使我们使用完整的激活重计算（这会带来约 30% 的沉重计算开销），仍然需要在内存中保留一些层边界处的激活，而这些激活会随序列长度线性增长。我们来看看上下文并行如何帮到我们：

上下文并行的核心思想，是把与序列并行方法类似的想法（也就是沿序列长度切分）应用到我们已经使用张量并行的模块上。因此，我们会沿两个维度切分这些模块，从而也降低序列长度带来的影响。基于前面已经讲过的内容，你会觉得这种方法相当直观，不过……这里有个诀窍，所以请保持清醒！

对于上下文并行，就像序列并行一样，我们会沿序列维度切分输入；但现在我们把这种切分应用到完整模型上，而不是像之前 Tensor + Sequence Parallelism 那样只应用在模型的序列并行区域。

切分序列不会影响 MLP 和 LayerNorm 等大多数模块，因为每个 token 都是独立处理的。它也不需要像 TP 那样昂贵的通信，因为只切分输入，而不切分权重矩阵。和数据并行一样，计算完梯度后，会发起 all-reduce 操作来同步上下文并行组内的梯度。

不过有一个重要例外，我们需要特别注意 **Attention blocks**（哈哈……双关 :D）。在 attention 模块里，每个 token 都需要访问来自 **所有** 其他序列 token 的 key/value 对；在 causal attention 的情况下，至少也要关注它之前的每个 token。

由于上下文并行会沿序列维度把输入切分到多张 GPU 上，attention 模块就需要 GPU 之间进行完整通信，以交换必要的 key/value 数据。

如果天真地这么做，听起来会非常昂贵。有没有办法比较高效、快速地完成它？好在有：一种高效处理 key/value 对通信的核心技术叫做 _Ring Attention_。

📝 注

上下文并行与 Flash Attention（后面会更详细介绍）在概念上有一些相似之处：两种技术都依赖在线 softmax 计算来减少显存占用。Flash Attention 侧重于优化单张 GPU 上的 attention 计算本身，而上下文并行通过把序列分布到多张 GPU 上来降低显存。

### 探索 Ring Attention

在这种 attention 机制的实现中，每张 GPU 会先发起一个异步通信操作，把自己的 key/value 对发送给其他 GPU。在等待其他 GPU 数据时，它会对自己显存中已经拥有的那部分数据计算 attention score。理想情况下，在这次计算完成之前，它已经从另一张 GPU 收到了下一组 key/value 对，从而可以在完成第一轮计算后立即开始下一轮计算。

我们来说明一下。假设有 4 张 GPU 和一个包含 4 个 token 的输入。最开始，输入序列会沿序列维度均匀切分，所以每张 GPU 只有一个 token 以及对应的 Q/K/V 值。假设 Q1、K1 和 V1 表示第一个 token 的 query、key 和 value，它们位于第 1 张 GPU 上。attention 计算需要 4 个时间步完成。在每个时间步，每张 GPU 会依次执行下面三个操作：

  1. 以非阻塞方式把“当前 keys and values”发送给下一台机器（最后一个时间步除外），这样我们可以在这个步骤完成前就开始下一步
  2. 在本地对它已经拥有的“当前 keys and values”计算 attention score，这通常涉及执行 Softmax(\frac{QK^T}{\sqrt{d}}) * V。
  3. 等待接收来自上一张 GPU 的 keys and values，然后回到步骤 1，此时“当前 keys and values”就是刚从上一张 GPU 收到的 key/values。

我们执行这 3 个步骤四次，就完成了 attention 计算。

下面的动画展示了 4 张 GPU 上的完整过程：

![ring-attention.gif](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/ring-attention.gif)

从这个动画里，你大概很容易看出作者为什么把这种方法叫做 Ring Attention。

不过这里有一个大问题：朴素的 Ring Attention 实现会导致 GPU 之间出现很强的不均衡，这来自 causal attention 矩阵的形状。我们通过带 causal attention mask 的 attention score 矩阵，来看一下 SoftMax 计算：

![cp_attnmask.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/cp_attnmask.svg)

SoftMax 是逐行计算的，这意味着只要某张 GPU 收到某一行的所有 token，就可以计算这一行。我们看到 GPU1 可以立即计算，因为它一开始就有 token 1-4，而且 GPU1 实际上不需要从任何其他 GPU 接收任何信息。不过，GPU2 需要等到第二轮也收到 1-4，才会拥有 token 1-8 的所有值。而且，GPU1 似乎比其他所有 GPU 做的工作都少得多。

我们看看是否可以更好地平衡计算：

### Zig-Zag Ring Attention：一种计算均衡的实现

我们需要一种更好的输入序列分配方式。可以通过不把 token 纯粹按顺序分配给 GPU，而是稍微混合顺序来实现，使每张 GPU 上都有早期和晚期 token 的良好混合。这种方法叫做 Zig-Zag attention。在这种新的排列中，attention mask 会显示出更均匀的计算分布；如果你数一数彩色方块的数量，就会发现现在计算已经在所有 GPU 之间均衡了。

![cp_zigzagmask.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/cp_zigzagmask.svg)

同时我们也会看到，为了完成所有行，每张 GPU 都需要来自所有其他 GPU 的信息。

我们有两种通用方式来重叠计算和通信：一种是执行通用的 all-gather，一次性把所有 KV 在每张 GPU 上重新聚合（以一种 ZeRO-3 式的方式）；另一种是按需从每张 GPU 到每张 GPU 逐个 gather：

![cp_overlap_allgather.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/cp_overlap_allgather.svg)

![cp_overlap_all2all.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/cp_overlap_all2all.svg)

这两种实现的关键差异在于通信模式和显存占用：

**1\. AllGather 实现：**

  * 所有 GPU 同时从所有其他 GPU gather 完整的 key/value 对
  * 需要更多临时显存，因为每张 GPU 都需要一次性存储完整 KV 对
  * 通信一步完成，但显存开销更大

**2\. All-to-All (Ring) 实现：**

  * GPU 以环形模式交换 KV 对，一次交换一个 chunk
  * 显存效率更高，因为每张 GPU 临时只需要额外存储一个 chunk
  * 通信被分散开来，并与计算重叠，不过多次通信步骤会带来一些额外的基础延迟开销

All-to-All 方法通常以稍复杂的通信模式为代价，提供更好的显存效率；而 AllGather 方法更简单，但在 attention 计算期间需要更多临时显存。

我们现在已经看到，如何用 TP 把模型拆到一个节点内以驯服大模型，也看到可以用 CP 驯服长序列带来的激活爆炸。

不过，我们仍然知道 TP 在跨节点时扩展得不好；那么如果模型权重无法轻松放进 1 个节点，我们该怎么办？这时另一种并行维度，也就是我们的第四种并行方法 **流水线并行**，就来救场了！

## 流水线并行

你的浏览器不支持音频元素。

为了给你的阅读体验增加一点播客的感觉，阅读时也欢迎收听
NotebookLM 主持人讨论本书下面这些章节的内容。

在张量并行一节中，我们看到，当试图把 Tensor parallelism 扩展到超过单节点 GPU 数量（通常是 4 或 8）时，会碰到一种带宽更低的网络，叫做“节点间连接”，这会非常明显地损害性能。我们在集群上跨多个节点 benchmark all-reduce 操作时，可以清楚看到这一点（每个节点有 8 张 GPU）：

跨不同节点数的节点间通信带宽测量，展示 AllReduce、AllGather 和 ReduceScatter 操作的中位数（线）以及第 5-95 百分位范围（阴影区域）。

序列并行和上下文并行可以帮助长序列场景，但如果显存问题的根源不是序列长度，而是模型本身的大小，它们帮助不大。对于大模型（70B+），仅权重大小就可能超过单节点 4-8 张 GPU 的限制。我们可以通过召唤第四个（也是最后一个）并行维度来解决这个问题：“流水线并行”。

流水线并行是一种简单但强大的技术：我们把模型的层切分到多张 GPU 上！例如，如果有 8 张 GPU，我们可以把第 1-4 层放在 GPU 1 上，第 5-8 层放在 GPU 2 上，依此类推。这样，每张 GPU 只需要存储和处理模型层的一部分，从而显著降低每张 GPU 的显存需求。我们来看流水线并行对一个 8B 模型显存占用的实际影响：

这项技术可能会让你想起我们在 ZeRO-3 中关于把模型参数切分到多张 GPU 上的讨论。我们稍后会在 5D 并行概览小节中详细比较这两种技术。

观察上图，我们会注意到一个有趣现象：虽然模型参数很好地分布到了多张 GPU 上，但每张 GPU 上的激活显存仍然一样！这是因为每张 GPU 仍然需要处理完整 batch 的数据，只是处理的是不同层。一张 GPU 层产生的激活会被发送到下一张 GPU，以继续前向传播。

这引入了一种新的通信模式：我们现在不是像数据并行中的 ZeRO-3 那样通信参数，而是在 GPU 之间沿“流水线”顺序传递激活张量。虽然概念上很简单，但高效实现这项技术相当棘手。我们直接深入细节！

### 在不同节点上切分层：All forward, all backward

假设我们只是简单地把层分布到多个设备上，例如第一张 GPU 负责前几层，第二张 GPU 负责模型的第二部分，依此类推。现在，模型的前向传播只需要把这批数据沿模型顺序传递，因此依次使用每个计算设备。

我们立刻得到第一个优势：所需互连带宽保持相当低，因为只在模型深度方向上的少数位置发送中等大小的激活。相比例如张量并行中的通信（每一层内部都会发生多次），这会产生巨大差异。

但你可能已经隐约感到麻烦要来了：
**“sequentially”** 和 **“successively”**？！？在并行计算的世界里，这听起来并不高效，尤其是在我们讨论过计算和通信重叠之后。

确实如此，读者！流水线并行的主要挑战是如何高效绕开 PP 的顺序性质，让 GPU 始终保持忙碌，避免只有一张 GPU 在计算而其他 GPU 都在等待。下面是对模型做朴素简单的前向和反向传播时 GPU 利用率的样子（这里的数字表示模型层）：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/pp_afab.svg)

一个流水线并行示例：一个 16 层模型分布在 4 张 GPU 上。数字对应 layer ID。

剩余的空闲时间用灰色表示，通常称为“bubble”。看到这个画面可能会让你很心痛，毕竟我们已经花了这么多时间优化吞吐量。

我们可以通过观察由于 bubble 损失了多少时间，来量化一个流水线设置的效率。假设 t_f 和 t_b 分别是在一个 microbatch 和流水线的一个 stage 上测得的前向传播和反向传播时间（一个常见的简单假设是 t_b \approx 2 \times t_f，你可以在上图中看到这一点）。如果能够完美并行化，理想总时间会是 t_{id}=t_f + t_b。不过，从图中可以数出，由于 pipeline bubble，会有额外时间 t_{pb}=(p-1)*(t_f+t_b)（其中 p 是流水线并行度，也就是上图中的 GPU 数量），即每张 GPU 在其他 GPU 计算时等待的时间。

我们可以计算额外 bubble 时间与理想时间的比值：

r_{bubble} = \frac{(p-1)*(t_f+t_b)}{t_f+t_b} = p-1

因此，随着增加更多 stage，bubble 时间会增加，利用率会下降。可以看到，朴素实现中的 bubble 可能非常大！

好在已经有多种流水线并行方案被设计出来，用于 **减小 bubble 的大小**。

我们先从工具箱中拿出第一个工具，考虑把 batch 切成更小的小块，使它们可以并行处理，或几乎并行处理，就像我们之前在数据并行中做过的那样。现在当第二张 GPU 忙着处理 micro-batch 1 时，第一张 GPU 已经可以开始处理 micro-batch 2。下面是一个使用 8 个 micro-batch 的 schedule：

![pp_afab2.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/pp_afab2.svg)

前一张图中的数字表示层，但从现在开始，包括这张图在内的所有 pipeline parallel 图中的数字都表示 microbatch。你可以把这里的每个方块理解为包含前一张图中看到的若干层。

上面的 schedule 称为 **_all-forward-all-backward (AFAB)_** schedule，因为我们先执行所有前向传播，然后才执行所有反向传播。它的优势是前向和反向步骤通常仍然是顺序的，因此保留了模型训练代码的总体组织方式。这使得这种 PP 实现成为最简单的实现之一。

你可以在 picotron 中找到 AFAB pipeline 的完整实现：

👉 Picotron 中的 AFAB PP 实现（点击展开）

我们来估计这个示例中的 bubble。和第一个示例的区别在于，现在处理 m 个 microbatch 的理想时间是 t_{id} = m*(t_f+t_b)：

r_{bubble} = \frac{(p-1)*(t_f+t_b)}{m*(t_f+t_b)} = \frac{p-1}{m}

可以看到，我们可以通过增加更多 microbatch 来对抗 pipeline stage 的一些低效，把 bubble 大小降低 m 倍。

不过，与 bubble 同样令人头疼的是存储所有激活所需的显存。我们需要把所有激活保留在显存中，直到到达 backward stage，这会在这些 PP 实现中迅速导致显存爆炸。能不能做得更好，避免这种显存爆炸？

既然显存爆炸是由我们为反向传播存储的激活触发的，那我们就试试看，能不能在仍在执行其他前向计算部分时就开始执行反向传播。这样我们就可以尽快丢弃一部分反向传播所需的激活。

### One-forward-one-backward 和 Llama 3.1 方案

这种 schedule 叫做 **_one-forward-one-backward (1F1B)_**，因为其中间/稳态阶段会交替执行一次前向传播和一次反向传播。总体思路是尽可能早地开始执行反向传播。schedule 如下所示：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/pp_1f1b.svg)

如果你仔细数，会发现 bubble 的大小仍然相同，因此训练效率并没有显著提升。不过我们只需要存储 p 个 micro-batch 的激活（其中 p 是流水线并行度），而不是 m 个（其中 m 是 microbatch 数量），这可以减少 AFAB schedule 中的激活显存爆炸。因此我们可以增加更多 microbatch，而这又会真正减小 bubble。

这个设置的一个主要复杂性在上图中很明显：前向和反向传播不再整洁地顺序执行，而是跨设备并行且交错执行。这意味着我们必须在每个设备上独立调度从前向传播到反向传播的切换，而不是像通常那样在一个简单且统一的中央训练循环中完成。

这也是实现流水线并行通常需要对训练代码以及建模代码进行相当大修改的原因之一。

你同样可以在 picotron 中找到 1F1B 的完整实现：

👉 Picotron 中的 1F1B PP 实现（点击展开）

我们来看看 1F1B 流水线并行 schedule 在实践中如何扩展，下面是我们集群上的一些 benchmark：

![Throughput scaling of Pipeline Parallelism with varying microbatch sizes](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/pp_1f1b_scaling.png)

左图中，当 microbatch 数量等于或小于 PP 度减一 (m = p - 1) 时，我们看到 pipeline bubble 会带来多么有害的影响：性能很低，而且随着 PP 扩展甚至会下降。右图显示，使用远多于 PP 度的 microbatch (m = 32 \gg p - 1) 有助于提升低 PP 度下的性能，但在非常大的 PP 度下仍然受限。实践中，不可能为了维持 m \gg p - 1 的比例而任意增加 microbatch 数量，因为我们最终会受到目标全局 batch size 的约束。随着我们增加 PP 度，在最大可能 microbatch 数量下，最终仍然不得不按照 r_{bubble} = \frac{p - 1}{m} 增大 bubble 大小。

有趣的是，在 micro-batch 数量较小时，从一个节点 (p = 8) 扩展到两个节点 (p = 16) 时性能只下降 14%，这比张量并行在类似跨节点场景中通常约 43% 的性能下降要好得多。当碰到带宽更低的节点间网络时，这类行为使流水线并行对于跨多节点的分布式训练尤其有吸引力。

虽然 1F1B 显著降低了我们的激活显存占用，但从最后一张图可以看到，pipeline bubble 仍然是主要效率瓶颈。由于 bubble 大小仍然与 pipeline stage 数量成正比，我们仍然让宝贵的 GPU 计算资源空闲着。能不能设计一个更聪明的 schedule，尽量减少这种浪费的计算时间？

### 交错 stage

1F1B schedule 已经让我们改善了显存占用，但对空闲 bubble 的大小改善不多。还能继续推进这个边界吗？

事实证明，如果我们愿意引入一些额外的通信操作，这是可以做到的。是时候谈谈 **_interleaved stages_** 了。

到目前为止，我们只是沿模型深度维度朴素地切分模型，例如把第 1-4 层放在第一张 GPU 上，把第 5-8 层放在第二张 GPU 上。但我们也可以考虑其他切分层的方式，例如把奇数层 1、3、5、7 放在第一张 GPU 上，把偶数层 2、4、6、8 放在第二张 GPU 上。

这通常可以看作一种“循环流水线”：一个 micro-batch 在通过模型做前向传播时，会从一张 GPU 到下一张 GPU 一圈圈移动。我们通过图来看它是如何工作的：

![pp_1f1b_interleaved.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/pp_1f1b_interleaved.svg)

一个 interleaved pipeline parallelism 示例：一个模型的层分布在 4 张 GPU 上。数字仍然对应 microbatch ID，但为了清晰起见，我们用不同颜色标出了模型最前和最后的层，以说明层如何分布在 GPU 之间。

因此可以看到，对于同一份此前只需要一次通过的计算，模型现在会多次经过每张 GPU，从而产生额外通信。不过，每次前向和反向传播都会除以因子 v，其中 v 是每张 GPU 上的 stage 数或 model chunk 数，因为我们能够更好地交错前向和反向传播。

\begin{aligned} &t;_{pb} = \frac{(p-1)*(t_f+t_b)}{v} \\\ &r;_{bubble} =
\frac{1}{v}\frac{(p-1)*(t_f+t_b)}{m*(t_f+t_b)} = \frac{p-1}{v*m} \end{aligned}

因此我们现在可以通过增加 microbatch 和 interleaved stage 来降低 bubble，但要注意，从数量上看，通信量也会增加 v 倍，所以这是一个权衡。在下面的图中，你可以看到 p=8 的 PP 设置下的几种配置；其中特殊情况 m=1, v=1 对应朴素流水线并行，v=1 的配置是 AFAB 或 1F1B 设置，而 v \neq 1 是 interleaved 配置。

这里的调度也会变得更复杂，因为我们必须决定在某张 GPU 的某个时刻，究竟优先处理通过较后层的较早 micro-batch，也就是尽快闭合前向和反向循环（所谓 “depth-first”，即优先让 batch 尽快离开模型），还是优先让较晚的 micro-batch 先通过较早层（所谓 “breadth-first”，即优先尽可能填满流水线）。这个选择在很好的 "Breadth-Fist Pipeline" 论文中有详细解释。

现在你已经具备理解 Llama 3.1 中流水线并行方法的全部要素：它使用 one-forward-one-backward 设置，配合 interleaved stages，并且有一个可在 depth-first 与 breadth-first 之间调节的优先级设置。

![pp_llama3.1_schedule.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/pp_llama3.1_schedule.png)

不过，我们还没有走到所有可能 pipeline schedule 的尽头。最近有人提出了一些方法，可以 **把 bubble 几乎降低到零**！这些技术例如就用在 DeepSeek V3/R1 的实现中。勾起你好奇心了吗？在离开流水线并行世界之前，我们最后快速看一看这些神奇的 schedule！

### Zero Bubble 和 DualPipe

最近提出了更复杂的方式来降低 bubble，并达到了接近 “zero bubble” 的状态。这里的秘诀是把涉及的操作拆到更细粒度，以便以最高效的方式交错它们。例如 DeepSeek V3/R1 中名为 DualPipe 的 pipeline 实现方法，就达到了接近 zero bubble 的状态。

DeepSeek V3 技术报告中的终极 "flex"：作者表示他们的设置 "achiev[ed] a near-zero all-to-all communication overhead"。

我们通过总结 ZeroBubble 工作，简要看看这能如何实现；它是 DualPipe 的前身。ZeroBubble 的基本观察是，矩阵乘法的反向传播其实涉及两个彼此分离的操作：针对输入的 backward operation (B)，以及针对权重的 backward operation (W)：

虽然 B（输入的反向传播）的输出是执行更低层反向传播所必需的，但权重的反向传播 W 对剩余反向传播来说并非必要，通常只需要在 optimizer step 之前执行即可。我们可以在下面的图中看到这一点：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/pp_zerobubble_compgraph.png)

这意味着 W 可以灵活地调度到同一 stage 对应的 B 之后的任意位置。这允许有策略地放置 W 来填补 pipeline bubble。右上角的 ZB-H2 schedule 就是利用这种细粒度分解实现零 bubble 的一个（理论）schedule 示例。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/pp_zerobubble_ppschedule.png)

上方（ZeroBubble 论文中的 Figure 2）：经典 1F1B schedule，它交错前向和反向传播，但仍保留粗粒度的反向传播。下方两张图（ZeroBubble 论文中的 Figure 3）展示了 ZeroBubble schedule 的两个变体，它们把反向操作拆成更细粒度的 "B" 和 "W" 操作。最后一个 schedule，即所谓 "ZB-H2"，是利用这种细粒度分解实现零 bubble 的一个（理论）schedule 示例。

DeepSeek 在 V3 技术报告中介绍的 DualPipe，把这种分解方法扩展到了另一种情况：两条 stream 从 PP 维度的两端同时传播，并将这些 stream 交错起来，以进一步最小化 GPU 的空闲时间。这个 schedule 展示在下面的调度图中，而且比前面的那些更加复杂：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/pp_zerobubble_dualpipe.png)

一般来说，要完全优化这类复杂 schedule，需要仔细测量各种细粒度操作的持续时间，并求解一个 ILP 来最小化最终 bubble 时间。例如，可以参见 ZeroBubble 论文中关于执行这种调度的启发式方法和算法的讨论。因此，ZeroBubble 和 DualPipe schedule 太复杂，我们无法在这里给出代码片段，但你应该已经开始对相关概念有了大致认识。

至此，我们完成了对 pipeline schedule 和 bubble 世界的巡游。希望你喜欢这次导览！

现在，是时候转向我们要详细介绍的最后一种并行方法了；它也可用于高效训练大模型：**专家并行**。

## 专家并行

这是我们要讨论的最后一种并行方法。在处理它之前，如果你还没有接触过 Mixture-of-Experts，欢迎阅读我们前段时间发布的 [这篇更短的旧博客文章](https://huggingface.co/blog/moe)，它应该会帮助你更好地理解一般意义上的 Mixture-of-Experts (MoE) 架构。

Mixture-of-expert 模型最近随着 GPT-4、Mixtral，以及更近的 DeepSeek-V3/R1 等模型获得了更多关注和能见度。基本思想是，与其每层只有一个 feedforward 模块，我们可以拥有多个并行模块，并把 token 路由到其中一个或另一个模块中，以便以不同方式处理。

![ep_moe.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/ep_moe.png)

取自 Switch Transformers 论文的 MoE layer 示意图

MoE layer 的设计实际上让在 expert 维度上实现并行变得容易；我们称之为 **专家并行** (EP)。由于 feedforward layer 完全独立，我们可以简单地把每个 expert 的 feedforward layer 放到不同 worker 上。与 TP 相比，它轻量得多，因为我们不需要切分矩阵乘法，只需要把一个 token 的 hidden states 路由到正确的 expert。

实践中，EP 通常会与其他形式的并行结合使用，例如数据并行。这是因为 EP 只影响 MoE layer，并不会切分输入 token（不同于上下文并行，后者沿序列长度维度切分 token）。这意味着如果只使用 EP，GPU 会对所有非 MoE block 做冗余计算。通过把 EP 和 DP 结合起来，我们可以高效地同时对 expert 和输入 batch 在 GPU 上做分片，如下面的简化图所示：

![ep_schema.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/ep_schema.png)

来源：A Survey on Mixture of Experts

但我们先不要跑得太快；下一节会专门讨论不同并行策略之间的所有交互，所以如果你现在还不理解最后这张图，不用担心。

实践中，有一些技巧可以让 EP 高效工作，而且它们与模型设计紧密相关。例如，DeepSeek-V3 会在 router 中强制施加一个约束，确保每个 token 最多发送到 M 个节点（在他们的案例中是 4 个），从而让 token 保持在单个节点内并减少通信开销。虽然专家并行已经存在了一段时间，但随着 MoE 架构获得更多关注，它现在才重新获得新的热度。

我们计划很快在 picotron/nanotron 中加入一个更完整的 EP 示例，敬请期待！

## 5D 并行概览

恭喜读者，你现在已经看到了可以用来扩展模型训练的全部 5 种并行策略：

  1. 数据并行 (DP) – 沿 batch 维度
  2. 张量并行 (TP) - 沿 hidden dimension
  3. 序列并行和上下文并行 (SP/CP) - 沿 sequence dimension
  4. 流水线并行 (PP) - 沿 model layers
  5. 专家并行 (EP) - 沿 model experts

以及 3 种 ZeRO 策略，它们可以与数据并行组合以减少显存占用：

  1. ZeRO-1 – 在 DP 副本之间分片 optimizer states
  2. ZeRO-2 – 在 DP 副本之间分片 optimizer states 和 gradients
  3. ZeRO-3 – 在 DP 副本之间分片 optimizer states、gradients 和 parameters

到了这个阶段，你很可能好奇的一点是：所有这些并行和 ZeRO 策略彼此如何比较，又如何相互作用。换句话说，我们应该使用并高效组合哪些策略，又应该让哪些策略保持分离？

我们来看相似性和相互影响。我们先把流水线并行和 ZeRO-3 并排比较，因为它们有一些非常接近的相似之处，也有重要差异。

**流水线并行 vs. ZeRO-3 -** PP 和 ZeRO-3 都是把模型权重划分到多张 GPU 上，并沿模型深度轴执行通信/计算的方法（例如在 ZeRO-3 中，我们会在计算当前层时预取下一层）。这意味着在两种情况下，每个设备上都会计算完整的层操作；而 TP 或 EP 等方法则不同，它们是在子层单元上执行计算。

下面我们说“一个 layer”是为了简化；更一般地说，应该称为“一组 layer”（作为模型的基本分片单元）。

不过，PP 和 ZeRO-3 方法之间有几个主要差异：

| **ZeRO-3** | **流水线并行**  
---|---|---  
每个计算单元存储 | 一个 layer 的一小部分 | 一个完整 layer  
通信用于传输 | 权重 | 激活  
编排 | 模型无关 | 模型无关  
实现挑战 | 处理模型分区和通信很复杂 | 处理高效 PP schedule 很复杂  
扩展考虑 | 偏好较大的 mbs 和 seq\\_len 来隐藏通信 | 偏好较大的 \text{grad\\_acc} 来隐藏 bubble  
  
可以看到，ZeRO-3 和 PP 解决的是同一个挑战，但采用不同方法；二者之间的选择取决于你决定把通信重点放在权重上还是激活上。虽然它们可以组合，但实践中并不常见，因为这么做需要显著增加全局 batch size 来摊薄通信成本，从而在全局 batch size、模型大小、网络带宽和训练效率之间形成权衡。如果你决定组合它们，应配置 ZeRO-3 在一系列 PP micro-batch 期间把权重保留在显存中，以尽可能减少不必要的通信开销。

另一方面，ZeRO-1 和 ZeRO-2 关注优化器状态和梯度，可以很容易与流水线并行组合，并且与它互补。组合它们不会引入任何特别的新挑战。例如，DeepSeek-v3 的训练就使用了 PP 结合 ZeRO-1（确实如此）。

**张量并行**（配合序列并行）天然是互补的，并且可以与流水线并行和 ZeRO-3 组合，因为它依赖矩阵乘法的分配律，使权重和激活能够先被分片并独立计算，然后再合并。

![TP & SP diagram](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/5d_nutshell_tp_sp.svg)

我们不希望只用 TP 作为并行方法的主要原因是，实践中 TP 有两个我们在前面几节已经讨论过的限制：第一，由于它的通信操作是计算关键路径的一部分，一旦超过某个点，通信开销开始占主导，就很难继续良好扩展。第二，不同于模型无关的 ZeRO 和 PP，TP 需要仔细处理激活分片：有时沿 hidden dimension（在 TP 区域中），有时沿 sequence dimension（在 SP 区域中）。这使它更难正确实现，并且需要模型特定知识，才能确保整个模型中的分片模式正确。

因此，在组合并行策略时，TP 通常会保留给高速节点内通信，而 ZeRO-3 或 PP 可以用于跨越较低速节点间通信的并行组，因为它们的通信模式需要的带宽更低（对 PP 而言），或者更容易与计算重叠（对 ZeRO-3 而言）。组合这些技术时的主要考虑，是为每个并行维度高效组织 GPU 分组，以最大化吞吐量并最小化通信开销，同时留意 TP 的扩展限制。例如，用于 TP 通信的 GPU 组应该保持在节点内部。

**上下文并行** 和 **专家并行** 也帮助我们分片激活，可以看作 TP 的补充。前者处理长序列，后者支持分布式 Mixture of Experts 训练，并且它们可以毫无特别问题地组合使用。

**上下文并行 (CP)** 专门针对超长序列训练的挑战：它沿序列维度把激活分片到多张 GPU 上。虽然 MLP 和 LayerNorm 等大多数操作可以独立处理这些分片序列，但 attention layer 需要通信，因为每个 token 都需要访问来自完整序列的 keys/values。正如我们在 CP 一节中看到的，这可以通过 ring attention 模式高效处理，这类模式会重叠计算和通信。当扩展到极端序列长度（128k+ token）时，CP 尤其有价值，因为即使使用完整激活重计算，attention 的显存需求在单张 GPU 上也会令人难以承受。

![CP diagram](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/5d_nutshell_cp.svg)

**专家并行 (EP)** 专门针对训练 Mixture of Experts (MoE) 模型的挑战：它把专门化的 "experts" 分片到多张 GPU 上，并在计算期间动态地把 token 路由到相关 expert。EP 中的关键通信操作是 `all-to-all`，用于把 token 路由到分配给它们的 expert，并 gather 回结果。虽然这个操作会引入一些通信开销，但它能够显著扩展模型容量，因为每个 token 在推理（和训练）期间只由总参数中小得多的一部分处理。从分布式训练/推理角度看，当模型扩展到大量 expert 时，将 expert 划分到多张 GPU 上就变得有意义。

例如 DeepSeek V3 使用了 256 个 expert。

![EP diagram](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/5d_nutshell_ep.svg)

📝 注

EP 和 DP 在输入处理方面的这种相似性，是一些实现把专家并行视为数据并行子组的原因；关键区别在于，EP 使用专门的 expert routing，而不是让所有 GPU 通过相同模型副本处理输入。

**范围和重点** 我们也快速总结一下这些不同并行策略对模型哪些子部分影响最大：

  * 张量并行（以及序列并行）通过同时分片权重和激活，影响整个模型中的计算。
  * Context Parallelism 主要影响 attention layer，因为那里需要跨序列通信；其他层则在分片序列上独立运行。
  * 专家并行主要影响 MoE layer（它们替代标准 MLP block），attention 和其他组件保持不变
  * 流水线并行和 ZeRO 并不特别针对某个子模块或组件；例外是流水线并行中模块和层需要保持均衡，因此由于额外的 embedding layer，第一层和最后一层通常会被区别对待。

**Tensor + Sequence Parallel** | **Context Parallel** | **Expert Parallel**  
---|---|---  
沿 hidden/seq dim 分片权重和激活 | 沿 sequence dim 分片激活 | 分片专门化 expert 的权重和激活  
矩阵乘法操作（column/row linears）需要通信 | attention key/values 需要通信 | token 路由到 expert 需要通信  
需要模型特定实现 | 除 attention 外模型无关 | 除 MoE layer 外模型无关  
偏好高带宽节点内通信 | 偏好较大的序列长度 | 需要 MoE  
  
**总结全部内容–** 那么，如果把我们见过的所有技术汇总并组合到一张图中会怎样？没错，我们准备接受这个挑战！

在这张总结图中，你会看到单个 Transformer layer（它的 MoE 变体）的激活和模块。我们还展示了前面所有章节中一直讨论的各种并行方向和通信操作。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/5d_full.svg)

我们也可以并排表示这些策略各自节省显存的 **完整概览**。我们会用不同的序列长度，以及 selective（上）和 full（下）重计算来绘图，这样你就能看到它们如何与激活相互作用：

![5Dparallelism_8Bmemoryusage.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/5Dparallelism_8Bmemoryusage.svg)

最后，我们以一个高层视角结束本节，总结所有这些技术的主要底层思想和主要瓶颈：

**方法** | **显存节省具体作用于** | **并行/分片维度** | **缺点**  
---|---|---|---  
DP | 激活（减小本地 batch size） | Batch | 受最大 batch size 限制  
PP | 模型参数 | Model layers | 空闲 bubble 和复杂 schedule  
TP/SP | 模型参数和激活 | Hidden dimension / Sequence length | 需要高带宽通信  
CP | 激活 | Sequence length | 在 attention 模块中增加通信开销  
EP | Expert 参数 | Expert dimension | 需要 MoE layer，并增加路由通信开销  
ZeRO-1 | 优化器状态 | 在 DP 副本之间分片 | 参数通信开销  
ZeRO-2 | 优化器状态和梯度 | 在 DP 副本之间分片 | 参数通信开销  
ZeRO-3 | 优化器状态、梯度和模型参数 | 在 DP 副本之间分片 | 参数通信开销  
  
显然，这些技术没有哪一个是魔法般扩展的万能解法，我们通常必须以某种方式组合它们。我们能否真正总结出几条规则，帮助我们找到在它们之间选择和组合它们的良好起点？这将是下一节的主题。

## 寻找最佳训练配置

现在，我们已经讲完了所有实际用于分布和训练更大模型的并行技术，也讲清楚了它们如何以及为何可以组合在一起。还剩下一个总体问题：我们最终应该选择哪些技术，又该如何决定一个具体的组合？

上一节里我们已经稍微触及了这个问题；现在让我们一步一步详细走过一个可能的决策流程。请记住，考虑到你的计算集群有各种物理属性、网络带宽、每个节点的 GPU 数量、每块 GPU 的显存等因素，你始终需要跑一些实验，才能为自己的计算集群找到最终的最优设置。

### Step 1: 让一个训练 step 放进显存

首先，我们需要弄清楚如何把一个完整的模型实例放到 GPU 上。这里有两种总体情形。

**GPU 充裕情形 🤑** \- 当你有大量可用 GPU 时：

  * 对于 10B 参数以下的模型，你可以使用单一并行技术，例如张量并行，或者在 8 块 GPU 上使用带 Full Recompute 的 ZeRO-3/DP
  * 对于 10B-100B 参数之间、需要超过 8 块 GPU 的模型，你有几种选择：
    * 将张量并行（TP=8）与流水线并行结合
    * 将张量并行（TP=8）与数据并行（ZeRO-3）结合
    * 只使用 ZeRO-3（也就是只使用纯数据并行） 
  * 在 512+ GPU 规模时，纯数据并行/ZeRO-3 会因为通信成本而开始变得低效，此时将 DP 与张量并行或流水线并行结合可能更好
  * 在 1024+ GPU 规模时，一个推荐设置可以是张量并行 TP=8，加上数据并行（ZeRO-2）和流水线并行

我们现在先关注如何放下一个单独实例，虽然为了达成这个目标，我们可能会用到 DP 形式的 ZeRO；这里我们只关心它在与 ZeRO-3 一起使用时提供的模型参数显存节省。

特殊考虑：

  * 对于很长的序列，你可能会想在节点之间加入上下文并行（CP）。
  * 对于 Mixture of Experts 架构，你可以有利地在节点之间使用专家并行（EP）。

**GPU 紧缺情形 😭** \- 当你的 GPU 资源可能比较少时：

  * 你可以启用完整激活重计算，用一些计算换显存（训练也会慢一点）。
  * 你可以增加梯度累积，以便在有限显存下处理更大的 batch。 

现在，我们已经让第一个模型实例开始训练了，接下来需要确保 batch size 合适。

### Step 2: 达到目标全局 batch size

取决于第 1 步之后我们的微批大小和 DP 情况，当前 batch size 可能太小，也可能太大。现在是时候达到目标 batch size 了。

要提高当前的全局 batch size：

  * 我们可以扩大数据并行或增加梯度累积步数
  * 对于长序列，可以利用上下文并行

要降低当前的全局 batch size：

  * 我们可以减少数据并行，转而使用其他并行化策略
  * 对于长序列，可以减少上下文并行

好了，现在模型已经以我们希望的总体配置运行起来了，模型规模和 batch size 都大体合适；但它是不是以最快的方式训练呢？现在让我们开始尽可能优化吞吐量。

### Step 3: 优化训练吞吐量

我们希望确保训练尽可能快地运行，让所有宝贵的 GPU 始终得到充分利用。只要显存和通信还不是瓶颈，就可以尝试下面这些做法：

  * 扩大张量并行（利用快速的节点内带宽），直到并行度接近单节点 GPU 数量，从而减少其他并行方式
  * 在保持目标 batch size 的同时，使用 ZeRO-3 增加数据并行
  * 当数据并行通信开始成为瓶颈时，转向使用流水线并行
  * 逐个尝试扩大不同的并行方式
  * 试验几个不同的微批大小（mbs），以在最大 GBS、模型规模、计算和通信之间取得最优平衡。

### 对数千种配置进行 benchmark

现在我们已经讲完了逐步流程，接下来把这个搜索过程落到现实中。

在 [nanotron](https://github.com/huggingface/nanotron) 仓库中，你会找到几个脚本，可以用来运行上面讨论过的所有实验，并在真实环境中对你自己的模型和集群进行 benchmark。

为了产出本书到目前为止介绍过的结果，我们自己也实际跑了 benchmark，覆盖了**数千种分布式配置**，包含上面讨论过的每一种模型规模，以及大量可以尝试的集群配置（也就是 1-64 个节点，每个节点 8xH100）。

我们也想借这个机会向同事们道歉，因为我们占用了科研集群的大部分资源；同时，我们也原谅那些可能被低声说出来的威胁。

现在，让我们退后一步，汇总并分析所有 benchmark 的结果，看看在理论之外，我们是否能在真实世界数据上发现各种配置相互比较时的表现。

下面所有 benchmark 都是在序列长度 4096、全局 batch size 为 1M token 的设置下进行的。我们收集了每种模型和集群规模下的所有最佳配置，并将它们画成了下面的热力图：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/what_we_learnt_heatmap.svg)

这张热力图展示了不同模型规模和计算节点数量下的最优训练配置（每个节点有 8 块 GPU）。对于每种组合，配置细节包括数据并行（DP）、张量并行（TP）、流水线并行（PP）、梯度累积步数（GAS）、微批大小（MBS）以及 ZeRO 优化阶段。颜色强度表示 Model FLOPs Utilization（MFU），颜色越亮代表效率越高。

从这个高层可视化中，我们可以得到几个重要洞见：

首先，随着节点数量增加（并行度更高），我们观察到效率会下降。这个现象在较小模型上尤其明显，因为它们的计算量相对模型规模的比值更低。虽然通常可以通过增加 batch size 来弥补模型规模较小的问题，但这里我们受限于 1M 的全局 batch size 上限。

其次，更大的模型带来了不同的挑战。随着模型规模增加，显存需求会大幅增长。节点较少时会出现两种情况：要么模型根本放不下，要么勉强放得下，但由于运行在接近 GPU 显存上限的位置而效率很低（例如 4 个节点上训练 80B 参数模型的情形）。

最后，我们的 benchmark 表明，性能高度依赖实现质量。刚开始实现这两种并行策略时，张量并行（TP）的表现优于流水线并行（PP）。在优化 PP 代码之后，它变成了更快的选项。现在我们正在改进 TP 实现中的通信重叠，因此预期它会重新取得性能领先。

### 关于 benchmark 的经验教训

这本书的目标不仅是讨论理论和实现，也希望提供真实数据点。所以计划很简单：为每个模型和若干集群规模（也就是 1-64 个节点，每个节点 8xH100）运行所有可能的分布式配置。即使排除了不可能的配置，我们仍然需要运行数千个实验。

纸面上看，这听起来很容易：我们可以在集群上轻松启动大型作业数组。然而，第一批实验一启动，麻烦就开始了：

  * PyTorch 进程有时无法正确清理
  * Slurm 作业管理器会强制终止作业，导致节点故障 
  * 本应只需要几分钟的简单 benchmark 会拖成几个小时
  * 一些作业会无限期挂起

要在有限时间内跑完所有实验，需要额外的工程工作；最后我们在下面这些事情上花了大量时间：

  * 尽量缩短集群重启时间，并优化空闲时间
  * 分析详细的 NCCL debug 日志
  * 理解显存占用模式和 CUDA 显存分配器行为
  * 提高多节点上的流水线并行性能

这些挑战值得单独讲成一个故事，但它们也教会了我们关于分布式训练基础设施复杂性的宝贵经验。理论上看似简单的事情，在实践中往往需要细心照看许多相互关联的环节。

在实践中复现理论结果很有挑战，尤其是考虑到可用于生产的训练代码很有限。通过 [nanotron](https://github.com/huggingface/nanotron) 和 [picotron](https://github.com/huggingface/picotron) 这样的开源项目，我们希望能帮助分布式训练技术变得更易获得，也希望围绕简单高效的代码库展开协作，帮助研究者和实践者更充分地利用自己的硬件资源。

* * *

这就结束了我们对 5D 并行分布方法的深度探索。

退后一步看，到目前为止，我们的讨论经常依赖一个关键假设：计算和通信可以在 GPU 上高效重叠，而且不会影响计算吞吐量。现实要更微妙一些。使用 NCCL send/recv 这类常见通信原语时，我们会面对计算资源和通信资源之间隐藏的争用，因为通信 kernel 通常会使用与计算相同的 GPU 流式多处理器（SM），导致通信与计算重叠时吞吐量下降。要真正优化分布式训练，我们需要更深入地进入 GPU 架构本身。

此外，将计算和通信重叠时的同步模式，也未必总是对我们的并行策略最优。比如，你可以在 PyTorch 团队的[这篇博客文章](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487)中找到一个例子。

该关灯并激活 CUDA 模式了！

## 深入 GPU：融合、线程、混合

你的浏览器不支持 audio 元素。

如果你想给阅读体验加一点播客的感觉，可以在阅读时听听 NotebookLM 主持人对本书以下几节的讨论。

到目前为止，我们的讨论都集中在模型操作的高层组织上。我们在各种加速器之间移动计算，同时考虑总体显存约束和计算单元的高层调度。

但这忽略了所有可以在更低层次进行的优化：只要我们仔细理解模型操作如何在每块 GPU 上被调度和执行，就能做这些优化。

本节会更详细地深入 GPU 架构，尤其是 NVIDIA 的 GPU 架构；但和往常一样，其中的一般思想也可以复用到类似的加速器单元上。

我们会先简要解释 GPU 是如何组织的，然后介绍 Flash-Attention 革命、如何在 GPU 上高效调度工作负载，最后解释如何在 GPU 上高效使用各种精度。

### GPU 入门

一般来说，GPU 的组织结构非常层次化。在这段入门介绍中，我们会把讨论保持在后续内容所必需的概念层面。

在计算侧，GPU 由一组称为 **Streaming Multiprocessors**（SM）的计算单元构成。每个 SM 包含并控制一组流处理器，也称为核心。例如，一块 Nvidia H100 GPU 有 132 个 SM，每个 SM 有 128 个核心，总计 16,896 个核心（详情见 [docs for tensor cores](https://resources.nvidia.com/en-us-tensor-core)），每个核心都能同时处理多个线程。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/diving_primergpu.svg)

来源：https://blog.codingconfessions.com/p/gpu-computing

显存侧同样高度层次化，由多层缓存和内存组成：**Registers** 是最小的单元，在执行期间由线程私有使用；**Shared Memory** 和 **L1 cache** 由运行在单个 SM 上的线程共享；再往上是所有 SM 共享的 **L2 cache**；最后是 **Global Memory**，也就是 GPU 上最大的内存（例如 H100 标称的 80 GB），但它也是访问和查询最慢的。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/diving_primergpu2.svg)

来源：https://www.youtube.com/watch?v=ZQKMZIP3Fzg

GPU 的目标，是利用这种计算/显存的层次化组织，在 GPU 核心上并行运行尽可能多的工作负载。

运行在 GPU 某个核心上的一段代码称为 **kernel**。例如，它可以用 **CUDA** 或 **Triton** 以高层方式编写，然后被编译成 Parallel Thread Execution，即 PTX，也就是 NVIDIA GPU 使用的低层汇编。

要运行 kernel，还需要一段特定代码，称为 **host code**，它在 **CPU/host** 上执行，负责准备数据分配以及加载数据和代码。

// Host code void vecAdd(float* h_A, float *h_B, float *h_c, int n) { //
Allocate vectors in device memory int size = n * sizeof(float); float *d_A,
*d_B, *d_C; cudaMalloc(&d;_A, size); cudaMalloc(&d;_B, size); cudaMalloc(&d;_C,
size); // Copy vectors from host memory to device memory cudaMemcpy(d_A, h_A,
size, cudaMemcpyHostToDevice); cudaMemcpy(d_B, h_B, size,
cudaMemcpyHostToDevice); // Invoke kernel int threadsPerBlock = 256; int
blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;
VecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N); // Copy result
from device memory to host memory // h_C contains the result in host memory
cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost); // Free device memory
cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); }

用于添加两个向量的 CUDA kernel 的 host code。改编自
https://docs.nvidia.com/cuda/cuda-c-programming-guide/ 和
https://blog.codingconfessions.com/p/gpu-computing

// Device code __global__ void VecAdd(float* A, float* B, float* C, int N) { int
i = blockDim.x * blockIdx.x + threadIdx.x; if (i < N) C[i] = A[i] + B[i]; }

包含向量加法 kernel 定义的 device code，改编自
https://docs.nvidia.com/cuda/cuda-c-programming-guide/ 和
https://blog.codingconfessions.com/p/gpu-computing

kernel 通常按如下方式调度：

  * 线程会被分组成大小为 32 的 **warps**。同一个 warp 中的所有线程会同步，同时对数据的不同部分执行指令。
  * **warps** 会被分组成更大的 **blocks**，大小更灵活（例如大小为 256），每个 block 仍然会被分配到单个 SM。一个 SM 可以并行运行多个 block；不过，取决于资源情况，并非所有 block 都会立即被分配执行，有些可能进入等待队列等待资源。

这些细节中最需要记住的是：这里存在各种大小和分配约束（各种内存的大小、warp 中并发 block 和线程的数量），而要以最高效的方式使用 GPU 架构，就必须考虑这些约束。

大多数时候，你不需要深入到这种精确层次，而且幸运的是，你可以复用社区其他成员准备好的 kernel 和代码。但无论如何，我们希望给你一个关于如何开始使用 kernel 的入门介绍！

### 如何用 kernel 提升性能？

如果你想添加一个缺少优化 kernel 的新操作，或者想加速某个现有 PyTorch 函数，从头编写 kernel 可能看起来是最直接的路线。然而，从头创建高性能 CUDA kernel 需要大量经验，并且学习曲线很陡。通常，更好的起步方式是利用 `torch.compile`；它会通过捕获你的操作并生成更低层、更高性能的 triton kernel，来动态优化 PyTorch 代码。

假设你想为一个名为 Exponential Linear Unit 的激活函数编写 kernel：

\text{ELU}(x) = \begin{cases} e^x - 1 & \text{if } x < 0 \\\ x & \text{if } x
\geq 0 \end{cases}

你可以先写一个简单的 pytorch 实现，然后只在顶部加上 `@torch.compile` 装饰器：

@torch.compile def elu(x, alpha=1.0): return torch.where(x < 0, alpha *
(torch.exp(x) - 1), x)

编译版本和非编译版本之间的差异非常明显，尤其是考虑到我们只添加了一个装饰器。下面的图展示了这个显著差异（N 是列数）：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/torch-compile-triton.png)

不过，如果这种性能提升仍然不够，你可以考虑实现 Triton kernel。作为起点，你可以看看 @torch.compile 生成的 triton kernel。要做到这一点，只需要把环境变量 `TORCH_LOGS` 设置为 `"output_code"`：

export TORCH_LOGS="output_code"

当你运行带有 `@torch.compile` 装饰器的 Python 脚本后，它会生成并输出对应的 Triton kernel；在这个例子中是：

@triton.jit def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
xnumel = 100000000 xoffset = tl.program_id(0) * XBLOCK xindex = xoffset +
tl.arange(0, XBLOCK)[:] xmask = xindex < xnumel x0 = xindex tmp0 =
tl.load(in_ptr0 + (x0), xmask) tmp1 = 0.0 tmp2 = tmp0 < tmp1 tmp3 =
tl_math.exp(tmp0) tmp4 = 1.0 tmp5 = tmp3 - tmp4 tmp6 = tl.where(tmp2, tmp5,
tmp0) tl.store(out_ptr0 + (x0), tmp6, xmask)

为了提高可读性，我们可以修改变量名、添加注释，并做一些小调整（或者让 LLM 帮我们做），如下所示：

@triton.jit def elu_kernel(input_ptr, output_ptr, num_elements, BLOCK_SIZE:
tl.constexpr): # Calculate the starting index for this block block_start =
tl.program_id(0) * BLOCK_SIZE # Create an array of indices for this block
block_indices = block_start + tl.arange(0, BLOCK_SIZE)[:] # Create a mask to
ensure only valid indices are processed valid_mask = block_indices <
num_elements # Load input values from the input pointer based on valid indices
input_values = tl.load(input_ptr + block_indices, valid_mask) # Define the ELU
parameters zero_value = 0.0 # Threshold for ELU activation negative_mask =
input_values < zero_value exp_values = tl.math.exp(input_values) # Define the
ELU output shift one_value = 1.0 shifted_exp_values = exp_values - one_value
output_values = tl.where(negative_mask, shifted_exp_values, input_values) #
Store the computed output values back to the output pointer tl.store(output_ptr
+ block_indices, output_values, valid_mask)

这里，`tl.program_id(0)` 会提供一个唯一的 block ID，我们用它来决定该 block 要处理哪一段数据。利用这个 block ID，`block_start` 会计算每个 block 段的起始索引，而 `block_indices` 指定这一段内的索引范围。`valid_mask` 确保只处理 `num_elements` 以内的索引，并用 `tl.load` 安全地加载数据。随后应用 ELU 函数，根据数值是否为负来修改它们，并用 `tl.store` 将结果写回内存。

当我们使用 `triton.testing.Benchmark` 对生成的 kernel 进行 benchmark 时，得到如下性能：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/torch-compile-triton-kernel.png)

与 `@torch.compile` 相比，这个独立 kernel 甚至在较小规模下表现更好，不过这可能只是 `torch.compile` 编译时间造成的假象。无论如何，请记住，你可以从这种生成的 kernel 出发，把注意力集中在优化它的性能上，从而在过程中节省大量时间。

即使使用 Triton，有时我们也无法完全达到设备的峰值性能，因为这种语言在处理共享内存和流式多处理器（SM）内部调度等低层细节时存在限制。Triton 的能力被限制在 block 以及跨 SM 的 block 调度层面。若要获得更深层的控制，你需要直接用 CUDA 实现 kernel，在那里你可以访问所有底层低级细节。

继续下探到 CUDA 后，可以使用多种技术来提高 kernel 效率。这里我们只介绍其中几种：优化内存访问模式以降低延迟，使用共享内存存储经常访问的数据，以及管理线程工作负载以尽量减少空闲时间。

在更深入 CUDA 示例之前，让我们先总结一下已经见过的、可用于编写 kernel 代码并在 GPU 上执行指令的工具：

  1. PyTorch：简单但慢
  2. torch.compile：简单、快速，但不灵活
  3. triton：更难、更快，也更灵活
  4. CUDA：最难、最快，也最灵活（如果你写对了）

让我们来谈谈 CUDA 中最常用的技术之一：优化内存访问。与缓存相比，GPU 中的全局内存（也就是上图中最大的内存）延迟很长、带宽较低，这通常会成为大多数应用的主要瓶颈。高效访问全局内存中的数据，可以显著提高性能。

#### 内存合并（Memory Coalescing）

要有效利用全局内存的带宽，理解它的架构至关重要。在 CUDA 设备中，全局内存是用 DRAM 实现的。

Memory coalescing 利用了 DRAM 传送数据的方式：每当访问一个内存地址时，DRAM 会以突发方式传送数据，也就是传送一段连续内存位置的范围。每次访问一个 DRAM 位置时，包含所请求位置在内的一串连续位置，会由 DRAM 芯片中的多个感测电路并行读取。读取完成后，这些数据就可以作为一次突发快速传送给处理器。在 CUDA 中，coalescing 利用这种突发行为来最大化内存访问效率，方法是确保同一个 warp 中的线程，也就是以锁步方式执行同一条指令的 32 个线程（SIMD），访问连续的内存位置。例如，如果线程 0 访问位置 M，线程 1 访问 M + 1，线程 2 访问 M + 2，以此类推，GPU 硬件就会把这些请求 coalesce 或组合成一次大的、高效的 DRAM 突发访问请求，而不是单独处理每次访问。

以矩阵乘法为例。一个简单直接的实现会让每个线程计算输出矩阵中的一个元素，像这样：

__global__ void matmul_naive(int M, int N, int K, const float *A, const float
*B, float *C) { const uint x = blockIdx.x * blockDim.x + threadIdx.x; const uint
y = blockIdx.y * blockDim.y + threadIdx.y; if (x < M && y < N) { float tmp =
0.0; for (int i = 0; i < K; ++i) { tmp += A[x * K + i] * B[i * N + y]; } C[x * N
+ y] = tmp; } }

下面是来自这篇[精彩博客文章](https://siboehm.com/articles/22/CUDA-MMM)的 kernel 可视化：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/memorycoalescing.png)

不过，当我们用 `ncu` 这样的工具对这个 kernel 做 profiling 时，可以看到一些问题，包括较低的内存吞吐量和未 coalesced 的内存访问。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/memorycoalescing2.png) ![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/memorycoalescing3.png)

原因在于，在这个 kernel 中，同一个 block 中 Thread IDs 为 `(0, 0)` 和 `(1, 0)` 的两个线程（它们最终会落在同一个 warp 中），都会从矩阵 `B` 的同一列加载数据，但会从矩阵 `A` 的不同行加载数据。由于矩阵元素按行主序存储（也就是同一行中的元素位于连续内存地址中，如下图所示），线程 `(0, 0)` 会加载 A_{0,0}，而线程 `(1, 0)` 会在第一次迭代 `i =
0` 中加载 A_{1,0}。这些元素在内存中并不相邻，而且这种错位会出现在每次迭代中，因此会阻止内存访问被 coalesced。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/memorycoalescing4.png)

为了提升 kernel 性能，我们可以把坐标 ``x` 和 `y` 的计算方式改成下面这样：

const int x = blockIdx.x * BLOCKSIZE + (threadIdx.x / BLOCKSIZE); const int y =
blockIdx.y * BLOCKSIZE + (threadIdx.x % BLOCKSIZE); if (x < M && y < N) { float
tmp = 0.0; for (int i = 0; i < K; ++i) { tmp += A[x * K + i] * B[i * N + y]; }
C[x * N + y] = tmp; }

我们不再使用 2D block，而是切换到 1D block，并重新定义如何确定 `x` 和 `y` 的值。在这个新方法中，同一个 warp 内的线程（它们有相近的 `threadIdx.x` 值）会共享相同的 `x` 值，但拥有不同的 `y` 值。这意味着它们会加载矩阵 `A` 的同一行，但加载矩阵 `B` 的不同列。因此，对于按行主序存储的矩阵，内存访问可以被 coalesced。

当我们对新的 kernel 做 profiling 时，会注意到关于未 coalesced 内存访问的警告消失了，而且 **GPU 的内存吞吐量大约提高了 10 倍**。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/memorycoalescing5.png)

我们还注意到，kernel 的执行时间**下降了 10 倍**！很棒。

现在，让我们介绍另一个你经常会在文献中看到的技术：**tiling**。

#### 平铺（Tiling）

Tiling 是一种利用 _shared memory_ 来优化内存访问模式的技术。正如前面所说，共享内存是一种小而快的内存，一个 block 内的所有线程都可以访问它。它允许数据被多个线程复用，减少反复从较慢的全局内存加载数据的需求。

例如在矩阵乘法中，一个 block 中的每个线程可能都需要来自两个矩阵（比如 A 和 B）的元素。如果每个线程都独立地从全局内存加载自己需要的行和列，就会产生很多冗余加载，因为一个 block 中的多个线程会访问重叠数据。相反，我们可以使用 tiling，把 A 和 B 的一个 block（或 tile）只加载一次到共享内存中，让该 block 中的所有线程复用同一份共享数据。

在 tiling 方法中，每次迭代都需要一个 block 内的所有线程协作地把两个 tile 加载到共享内存中，一个来自矩阵 A，另一个来自矩阵 B。具体来说，线程会加载一个矩阵 A 的 tile（大小为 `BLOCK_SIZE_M` 乘 `BLOCK_SIZE_K`）和一个矩阵 B 的 tile（大小为 `BLOCK_SIZE_K` 乘 `BLOCK_SIZE_N`）。一旦 tile 进入共享内存，线程就在这些 tile 上执行矩阵乘法；由于所有必要数据都可以快速访问，计算也就更高效。tile 乘法的结果存储在一个保存中间结果的累积矩阵中。每次迭代后，当前 tile 乘法得到的结果都会加到这个累积矩阵中，直到两个矩阵的所有 tile 都处理完毕。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/tiling.png)

来自 <https://cnugteren.github.io/tutorial/pages/page4.html>

让我们看看实现中需要理解的重要部分：

// Set pointers to the starting elements A += blockRow * TILE_SIZE * K; // Start
at row = blockRow, column = 0 B += blockCol * TILE_SIZE; // Start at row = 0,
column = blockCol C += blockRow * TILE_SIZE * N + blockCol * TILE_SIZE; // Start
at row = blockRow, column = blockCol float sum = 0.0; // The outer loop moves
through tiles of A (across columns) and B (down rows) for (int tileIdx = 0;
tileIdx < K; tileIdx += TILE_SIZE) { sharedA[localRow * TILE_SIZE + localCol] =
A[localRow * K + localCol]; sharedB[localRow * TILE_SIZE + localCol] =
B[localRow * N + localCol]; // Ensure all threads in the block have completed
data loading __syncthreads(); // Shift pointers to the next tile A += TILE_SIZE;
B += TILE_SIZE * N; // Compute the partial dot product for this tile for (int i
= 0; i < TILE_SIZE; ++i) { sum += sharedA[localRow * TILE_SIZE + i] * sharedB[i
* TILE_SIZE + localCol]; } // Synchronize again to prevent any thread from
loading new data // into shared memory before others have completed their
calculations __syncthreads(); } C[localRow * N + localCol] = sum;  为了简化，我们考虑一个正方形 tile。

每个线程开始时都会把 **Matrix A** 和 **Matrix B** 中的一个元素加载到共享内存。在这种场景中，实现 coalesced 内存访问很直接：把 `threadIdx.x` 分配为**局部列索引（localCol）**，同一个 warp 内的线程就会访问两个矩阵中相邻的元素。在 block 中的每个线程都完成元素加载到共享内存之后（通过调用 `__syncthreads()` 保证），它们继续计算两个 tile 的点积。一旦线程遍历完所有 tile，也就是横向遍历 **Matrix A**、纵向遍历 **Matrix B**，结果 sum 就会被存储到 **Matrix C** 的相应位置。

使用 ncu 对这个 kernel 进行 benchmark 时，我们注意到内存吞吐量提高到 410 Gb / s，kernel 执行时间下降了约 43%，达到约 6.6 TFLOPs 的性能。

#### 线程粗化（Thread Coarsening）

tiling 技术已经显著提升了 kernel 的性能。不过，当分析 warp states，也就是量化每种状态中花费了多少周期时，我们观察到如下结果：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/threadcoarsening.png)

这些晦涩状态名的含义可以在 [NVidia's profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-reference) 的 **Warp Stall Reasons** 部分找到。那里写道：

_`"smsp__pcsamp_warps_issue_stalled_mio_throttle`: Warp was stalled waiting for
the MIO (memory input/output) instruction queue to be not full. This stall
reason is high in cases of extreme utilization of the MIO pipelines, which
include special math instructions, dynamic branches, as well as shared memory
instructions. When caused by shared memory accesses, trying to use fewer but
wider loads can reduce pipeline pressure."_

所以看起来，warp 正在停顿，等待共享内存访问返回！为了解决这个问题，我们可以应用一种称为 **Thread Coarsening** 的技术，它会把多个线程合并成一个更粗粒度的线程。由于每个粗粒度线程可以处理多个输出元素，这会显著减少共享内存访问。

让我们简要看一下编写或改进自定义 kernel 时最后一个重要考量：**Minimizing Control Divergence**。

#### 最小化控制流分歧（Minimizing Control Divergence）

Streaming Multiprocessor（SM）被设计为使用 Single Instruction, Multiple Data（SIMD）模型执行一个 warp 中的所有线程。这意味着在任何给定时刻，都会为 warp 内的所有线程取出并同时执行一条指令。当一个 warp 被执行时，其中的线程会在数据的不同片段上运行，但遵循同一条指令，因此称为 Single Instruction, Multiple Data。SIMD 的主要优势是效率：负责取指和分发指令的控制硬件会在多个执行单元之间共享。这种设计将控制功能相关的硬件开销降到最低，让更大比例的硬件能够专注于提高算术吞吐量。

当同一个 warp 内的线程走向不同执行路径时，就会发生 control divergence。例如，如果一个条件语句（比如 `if` 语句）导致一些线程执行一个代码块，而其他线程执行另一个代码块，那么 warp 就必须串行化这些执行过程，结果是空闲线程等待其他线程完成。为了最小化 control divergence，我们需要设计 kernel，确保同一个 warp 内的线程遵循相同的执行路径。可以通过重构代码来减少分支，使用能确保所有线程遵循相似执行路径的数据结构，或者采用 predication 等技术来做到这一点。

* * *

我们已经介绍了编写自定义 kernel 以及提高 GPU 操作性能和显存占用效率时的一些主要考量。但在进入真实例子之前，还有一个重要概念，也就是“kernel fusion”。

### 融合 Kernels

在前面几个地方，我们都提到过 GPU 和 CPU 操作可以是异步的。尤其是，CPU 上的 host code 可以以非阻塞方式在 GPU 上调度工作负载。

非阻塞对于重叠通信和计算很有用，正如一路上我们已经多次看到的那样；但它还可以扩展到一个更一般的思想：尽可能避免在 host 和 GPU kernel 命令之间来回切换。

这个思想被 [Horace He](https://horace.io/brrr_intro.html) 用这些图漂亮地展示了出来：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/fused_kernels1.png)

一串 kernel，需要在全局内存和计算单元之间来回移动

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/fused_kernels2.png)

与其把三角形送回全局内存、随后又读回来，不如一次性完成所有操作。

如何避免这种来回移动呢？最好的方式是让 GPU 尽可能自主。实现方法是把尽可能多的连续计算操作打包到一个单独的 kernel 中交给 GPU 运行，这称为 “Fused Kernel”。

对于一连串逐点操作，也就是对每个输入 token 独立执行的操作，fused kernel 尤其高效且容易编写。在这种情况下，先把计算结果带回 Global Memory，然后再把它们移到 SM memory 并启动一个新 kernel，是没有意义的。更高效的做法是在一连串计算完成之前，把所有值都保留在本地。

在 Transformer 模型中，有很多地方可以应用这种 "fusing" 方法：每当我们有一连串 point-wise 操作时，例如 Layer norms 中涉及的计算。

现在，我们已经具备了惊叹于 kernel 工程真正杰作所需的全部理解：**_Flash Attention_**

### Flash Attention 1-3

Flash attention 由 [Tri Dao](https://tridao.me) 提出，目标是通过编写自定义 CUDA kernel 来优化 attention 计算，使其快得多，且显存效率也高得多。Flash Attention 背后的思想是高效利用 GPU 的多种内存，避免过度依赖最慢的那一种：GPU 的全局内存。

请注意，GPU 的全局内存容易令人困惑地被称为 "High Bandwidth
Memory"，即 HBM 🫠

attention 机制的基础实现会在内存和 worker 之间产生大量传输。它需要在 HBM 中物化 S 和 P 矩阵，这意味着结果需要被送到 HBM，然后再送回 SRAM 以进行下一步计算：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/flashattn.png)

由于 HBM 中的带宽低得多，这会在 attention 计算中引入严重瓶颈。我们能做得更好吗？Tri Dao 说可以！

关键在于，把 S 矩阵分成可以放入 SM 中较小共享内存的小块来计算。但我们甚至可以做得更好：完全避免物化非常大的 S 矩阵，改为只保留计算 softmax 归一化因子所需的统计量。这样，我们就可以直接在 SRAM 中通过一次计算得到 O 的一部分，而不是把中间结果来回移动。在这种情况下，我们不仅使用了共享内存，还解除了物化模型中最大激活矩阵之一（在长上下文长度下），也就是 attention 矩阵，所带来的显存瓶颈。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/flashattn2.png)

来源：FlashAttention paper

flash attention 的思想解决了模型训练中的许多瓶颈，因此很快成为所有 Transformer 架构中执行 attention 的默认方式：

  * 通过避免物化 S 矩阵，我们**降低了 attention 的显存负担**
  * 我们还去除了**原始 attention 中 S^2 成本造成的大部分开销**

因此，在 Transformer 架构发明后不久发展起来的所有线性 attention 变体和近似 attention 的次二次方法，基本都被搁置了，取而代之的是这种精确且快速的 flash attention 实现和机制。

在 Flash-attention 1 之后，同一实验室又发布了两个连续改进版本：Flash-attention 2 和 3。与 Flash-attention 1 相比，Flash-attention 2 和 3 的改进重点不太在整体 attention 机制上，而更多是在低层实现上更专门地适配 GPU：包括（1）尽可能减少非 matmul 操作的数量，（2）仔细地在 warp 和 thread block 之间划分工作负载（Flash Attention 2），以及针对最新 Hopper（H100）架构上的 FP8 和 Tensor Core 支持进行细致优化（Flash Attention 3）。

Flash attention 会对哪些 attention pattern 可以被加速施加一些限制。可以看看 [FlexAttention](https://pytorch.org/blog/flexattention/)，这是一个快速_且_灵活的变体。

Flash-Attention 是一个大师级示范，展示了当你考虑当前 GPU 加速器内部的内存/计算设计时，可以带来怎样的突破性改进。

* * *

到目前为止，这个操作融合小节中描述的技术，为了加速训练，都要求我们修改建模代码，并为某些操作编写自定义 kernel。

在低层深入计算操作本身的最后一节中，我们会看看一系列与建模代码无关、可用于任何模型的方法。它们应用极广，已经成为行业标准：**Mixed Precision Training**！

### 混合精度训练

在本书前面的各节中，我们已经谈到过较低精度格式，以及它们对存储激活、参数和优化器状态所需显存的影响。现在是时候更深入地研究这些格式的细节，并更好地理解它们的权衡、优势和限制了。

Mixed Precision Training，顾名思义，就是在训练时混合使用不同精度。PyTorch 张量的默认数值精度是单精度浮点格式，也称为 FP32 或 float32，这意味着每个存储的数字占用 32 bit 或 4 byte。用于表示一个数字的可用 bit 被分成 3 个部分：

  * Sign：第一位决定数字是正还是负
  * Mantissa：决定一个数字的有效数字
  * Exponent：控制数字的数量级

![sign-mantissa-exponent.svg](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/sign-mantissa-exponent.svg)

浮点数的原理可以通过回忆数字的科学计数法轻松说明，例如 - 5.734 \times 10^{7}，其中首先是符号，然后是 mantissa 和 exponent。这样，我们就可以用自适应精度来表示跨越宽广数量级范围的数字。虽然 float32 是默认格式，但 PyTorch 中还提供了一系列浮点格式：

**Format** | **Total bits** | **Sign** | **Exponent** | **Mantissa**  
---|---|---|---|---  
float32 | 32 | 1 | 8 | 23  
float16 | 16 | 1 | 5 | 10  
bfloat16 | 16 | 1 | 8 | 7  
float8 (e4m3) | 8 | 1 | 4 | 3  
float8 (e5m2) | 8 | 1 | 5 | 2  
Note: 你可能会好奇 bfloat16 里的 “b” 来自哪里。这个格式是在 Google Brain 开发的，因此这里的 “b” 代表 “brain”。

减少总 bit 数是有代价的（这里也没有免费的午餐），但我们可以在如何付出代价上有一些控制。我们可以在 mantissa 或 exponent 上牺牲更多 bit。因此，也存在两种 float8 格式，根据 exponent 和 mantissa 命名，以便灵活选择最合适的格式。我们可以看看每种格式可能表示的数字范围：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/mixedprecision.png)

可以看到，float32 跨越了 80 个数量级，而 float16 牺牲了大量范围；bfloat16 则保留了完整范围。两种 float8 格式进一步缩小了范围，其中 e5m2 可以保持 float16 的范围，而 e4m3 的范围更小。

为什么有些格式能够保持范围，而有些不能？让我们通过绘制 1 到 2 之间的 10,000 个点来研究分辨率。每个点都会被舍入到每种格式中最近的可表示数字：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/mixedprecision_2.png)

可以看到，bfloat16 相比 float16 保留了 float32 的范围，但代价是牺牲了更多精度。对于 float8，情况甚至更严峻，因为 e4m3 在 1-2 区间内只能表示 7 个数字，而 e5m2 只能表示 3 个数字。

衡量一种格式分辨率的常见指标是 epsilon：1.00 之后第一个可表示数字。可以看到，对于 float32 格式，10^{-4} 是一个上界（实际是 1.19^{-7}）。对于 float16，它约为 10^{-3}，而 bfloat 还要再高 10 倍。

混合精度训练的思想，是在保持全精度训练性能的同时，使用这些较低精度格式中的一些。

事实证明，我们**不能**完全放弃 float32，通常仍然需要让某些部分保持全精度。这就是为什么低精度训练通常被称为 **_mixed precision_** training。

现在让我们先看看用 16 bit 训练模型，然后再看看能否更进一步，一路降到 8 bit。

#### FP16 和 BF16 训练

天真地把所有张量和操作都切换到 float16 很遗憾并不可行，结果通常是 loss 发散。不过，最初的混合精度训练论文提出了三个技巧，使其能够匹配 float32 训练：

  1. **FP32 copy of weights** ：float16 权重可能有两个问题。训练过程中，一些权重会变得非常小，并被舍入到 0。不过，即使权重本身并不接近 0，如果更新非常小，数量级差异也可能导致权重在加法过程中下溢。一旦权重变成 0，由于不再有梯度信号通过，它们在余下训练中都会保持为 0。
  2. **Loss scaling** ：梯度也有类似问题，因为梯度往往远小于 1，因此存在下溢风险。一个简单但有效的策略是在反向传播前缩放 loss，并在反向传播后反缩放梯度。这样可以确保反向传播过程中没有下溢，并且由于我们会在进一步处理梯度（例如 clipping）和优化步骤之前反缩放，所以这种缩放不会影响训练。 
  3. **Accumulation** ：最后，当以 16-bit 精度执行某些算术操作（例如平均或求和）时，也可能遇到下溢或上溢。解决方法是在操作期间用 float32 累积中间结果，只在最后把最终结果 cast 回 16 bit 精度。

通过这些技术，我们可以获得稳定训练，同时受益于更快的低精度算术操作所带来的更高吞吐量。自然，作为一个好奇的读者，而且到现在你可能已经有点沉迷于最大化吞吐量，你可能会问：我们能不能比 16-bit 精度走得更远、更快？

也许可以！

#### FP8 预训练

即使我们完美地将通信与计算重叠，最终也总会遇到硬件自身的低层理论 FLOPS 极限，也就是硬件上每个单独操作的效率。这里，数值精度就变得至关重要。例如，在 NVIDIA 的 H100 GPU 上，FP8 矩阵乘法（GEMM 操作）的理论 FLOPS 是 bfloat16 的两倍，这让低精度训练成为进一步优化的一条有吸引力的路径。

近期研究，包括 FP8-LM、torchao 和 DeepSeek-V3，已经展示了 FP8 训练在大规模模型上的潜力。不过，FP8 预训练仍然引入了一个重大挑战：稳定性。在较低精度下，数值不稳定性经常导致 loss 发散，使其很难匹配更高精度训练的准确性。

我们知道，对于固定模型规模，随着学习率升高，不稳定性会增加，这让 FP8 预训练尤其棘手。

下面是 FP8 训练中一个典型发散 loss 曲线的例子：

首个成功的、非常大规模的 FP8 mixed precision 训练公开报告来自 DeepSeek-V3。作者仔细分析了前向传播（Fprop）的每个操作，以及激活反向传播（Dgrad）和权重反向传播（Wgrad）。类似于 BF16 mixed precision 训练，一些聚合操作和 master weights 会保留在更高精度，而操作本身则以 FP8 执行。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/fp8_diagram.png)

为了从高精度（例如 FP32 或 BF16）切换到范围更小的低精度（例如 FP16 或 FP8），我们需要对激活值范围进行归一化，例如计算它们的绝对最大值。DeepSeek-V3 进一步引入了一种特定量化方案，其中范围按 tile 归一化：inputs/activations 使用 1x128，weights 和 scale elements 使用 128x128。这使归一化受到激活中 outlier values 的影响更弱。他们还提出了一些额外技巧，以进一步降低显存和通信占用；可以在 DeepSeek-V3 technical report 的第 3.3 节中查看。

下面总结了几种已知的 FP8 训练方法：

| GEMM's precision | Master model weights | Accumulated gradients | Model weights | Gradients | Optimizer States | Total Memory  
---|---|---|---|---|---|---|---  
bfloat16 with fp32 mixed precision baseline | bf16 | fp32 | fp32 | bf16 | bf16 | fp32 + fp32 | 4 + 4 + 2 + 2 + 4 + 4 = 20 bytes  
Above without FP32 grad accumulation | bf16 | fp32 | n/a | bf16 | bf16 | fp32 + fp32 | 4 + 2 + 2 + 4 + 4 = 16 bytes  
Transformer Engine | fp8 | n/a | n/a | fp32 | fp32 | fp32 + fp32 | 4 + 4 + 4 + 4 = 16 bytes (20% reduction)  
FP8-LM's O3 level | fp8 | fp16 | fp16 | fp8 | fp8 | fp8 + fp16 | 2 + 2 + 1 + 1 + 1 + 2 = 9 bytes (55%)  
DeepSeek-V3 | fp8 | fp32 | fp32 | fp8 | bf16 | bf16 + bf16 | 4+4+1+2+2+2 = 15 (25%)  
nanotron's FP8 | fp8 | bf16 | fp32 | fp8 | fp8 | fp8 + fp8 | 2 + 4 + 1 + 1 + 1 + 1 = 10 bytes (50%)  
  
总体而言，FP8 在 2025 年初仍然是一项实验性技术，方法也仍在演进。鉴于它的收益非常明显，它很可能成为标准，并很快取代 bf16 mixed-precision。若要查看 FP8 训练技术的开源实现，请前往 nanotron 在[这个 PR](https://github.com/huggingface/nanotron/pull/70) 中的实现。 

再往未来看，下一代 NVIDIA 芯片 Blackwell [已经宣布](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)支持 FP4 训练，这会进一步加速训练，但毫无疑问也会引入新的训练稳定性挑战。

* * *

最后这一节结束了我们在数十到数千块 GPU 上进行快速大模型训练之地的漫长旅程。现在该慢慢让我们的 GPU 集群休息一下，并退后一步总结沿途学到的一切。

## 总结

恭喜，亲爱的读者，你读到了最后！我们完成了一段相当长的旅程：从理解如何在单块 GPU 上训练一个简单模型开始，一直到掌握高效训练 Llama-405B 和 DeepSeek-V3 这样的大规模语言模型所需的所有复杂技术，而这些模型会在数千块 GPU 上训练。到现在，你已经可以（相对）轻松地读懂一张图，比如 Llama-3 的 4D 并行设置：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/conclusion_llama3_parallelism.png)

协调大型 GPU 集群来高效训练 LLM 绝非易事。我们学习了如何优化 GPU 之间的计算和通信，让它们始终以最高利用率运行。这涉及为给定模型和集群规模选择合适的并行化策略，在可能的地方重叠通信和计算，以及编写考虑硬件布局的自定义 kernel，使某个操作在 GPU 上尽可能快地执行。

你可能仍然认为，这些知识有些小众，只与预训练 LLM 的少数人有关。从历史上看，这也许是真的；但随着 [AI builder community](https://huggingface.co) 和模型规模都在快速增长，使用分布式技术进行推理、微调和训练的人群也在指数级增加，分布式训练设置也变得越来越常见。因此，更深入地研究所有分布式相关内容，可能正当其时。

这是一段漫长的学习旅程，但不只是对你而言！在 GPU 集群上运行数千个 benchmark 比我们预想的更具挑战，我们也想分享一些自己学习经历中的亮点。

### 那么，接下来做什么？

你现在已经很好地概览了主要分布式训练概念，但与此同时，我们也只是触及了其中几个工具和技术的表面。深入一个主题的方式有很多，这里是我们推荐的一些步骤：

  * 仔细阅读一些里程碑式或非常新的论文。你可以在 References 中找到一份非常详尽的清单，包含最有影响力的论文、博客文章和书籍。
  * 从零开始，自己实现一个算法。通常，只有当你亲手实现过，一个方法才会真正融会贯通。
  * 深入一个广泛使用的框架并开始贡献：修 bug、回答 issue，或者实现新功能。这是在任何 ML 领域入门的最佳方式！

我们希望这本书能帮助你开始分布式训练，也希望你能伴着 GPU 集群的嗡鸣，训练出下一代出色模型！

* * *

**最后一句话**，送给我们的第一批读者。我们非常喜欢这篇作品，因此决定限量印制一些实体版本，作为礼物送给我们的第一批读者。

如果你是前 50 位在下面填写邮箱地址的人之一，我们会在今年晚些时候联系你，在把它排版成印刷本后，给你寄送一本真正的实体版本。

我们预计这本书大约会有 100-150 页，覆盖与这篇博客文章相同的内容；但也可能根据作为印刷品什么更合理，决定缩短或加长它。

要获取实体副本，请在下面的 [google form](https://forms.gle/e1GkAShUCtgcwnne8) 中填写你的邮箱地址。

无论你是我们的第一批读者之一，还是很久以后才来到这篇博客文章，我们都非常高兴看到你喜欢这次知识分享。愿开源和开放科学的原力永远与你同在。

### 致谢

我们感谢 [Elie](https://huggingface.co/eliebak) 进行了细致审阅，并使用 NotebookLM 创建了音频组件。特别感谢 [Hynek](https://huggingface.co/hynky) 优化了前端性能。我们也感谢 [Simon](https://huggingface.co/sbrandeis) 解决了 hub 上的一些问题。

### 讨论页面

如果你想讨论这篇博客文章的内容、提问、提出修改，或者只是打个招呼，请在 [discussion page](https://huggingface.co/spaces/nanotron/ultrascale-playbook/discussions) 上开启一个 thread。

## 参考资料

### 里程碑式 LLM 扩展论文

[**Megatron-LM**](https://arxiv.org/abs/1909.08053)

介绍了用于训练大语言模型的张量并行和高效模型并行技术。

[**Megatron-Turing NLG 530B**](https://developer.nvidia.com/blog/using-deepspeed-and-megatron-to-train-megatron-turing-nlg-530b-the-worlds-largest-and-most-powerful-generative-language-model/)

描述了如何结合 DeepSpeed 和 Megatron-LM 框架训练一个 530B 参数模型。

[**PaLM**](https://arxiv.org/abs/2204.02311)

介绍了 Google 的 Pathways Language Model，展示了其在数百个语言任务和推理能力上的强劲表现。

[**Gemini**](https://arxiv.org/abs/2312.11805)

介绍了 Google 的多模态模型架构，该架构能够处理文本、图像、音频和视频输入。

[**Llama 3**](https://arxiv.org/abs/2407.21783)

Llama 3 模型家族

[**DeepSeek-V3**](https://arxiv.org/abs/2412.19437v1)

DeepSeek 关于 DeepSeek-V3 模型架构和训练的报告。

### 训练框架

[**Nanotron**](https://github.com/huggingface/nanotron)

我们的用于训练大语言模型的框架，支持多种并行策略

[**Megatron-LM**](https://github.com/NVIDIA/Megatron-LM)

NVIDIA 用于训练大语言模型的框架，支持多种并行策略。

[**DeepSpeed**](https://www.deepspeed.ai/)

Microsoft 的深度学习优化库，包含 ZeRO 优化阶段和多种并行策略。

[**FairScale**](https://github.com/facebookresearch/fairscale/tree/main)

面向大规模训练的 PyTorch 扩展库，提供多种并行和优化技术。

[**ColossalAI**](https://colossalai.org/)

集成式大规模模型训练系统，包含多种优化技术。

[**torchtitan**](https://github.com/pytorch/torchtitan)

一个 PyTorch 原生的大模型训练库。

[**GPT-NeoX**](https://github.com/EleutherAI/gpt-neox)

EleutherAI 用于训练大语言模型的框架，曾用于训练 GPT-NeoX-20B。

[**LitGPT**](https://github.com/Lightning-AI/litgpt)

Lightning AI 对先进开源 LLM 的实现，重点关注可复现性。

[**DiLoco**](https://github.com/PrimeIntellect-ai/OpenDiLoCo)

使用 DiLoco 跨计算集群训练语言模型。

[**torchgpipe**](https://github.com/kakaobrain/torchgpipe)

一个 PyTorch 中的 GPipe 实现。

[**OSLO**](https://github.com/EleutherAI/oslo)

OSLO：面向大规模优化的开源项目。

### 调试

[**Speed profiling**](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

PyTorch 官方教程，介绍如何使用 profiler 分析模型性能和瓶颈。

[**Memory profiling**](https://pytorch.org/blog/understanding-gpu-memory-1/)

理解和优化 PyTorch 中 GPU 显存占用的综合指南。

[**Memory profiling walkthrough on a simple example**](https://huggingface.co/blog/train_memory)

在 PyTorch 中可视化和理解 GPU 显存。

[**TensorBoard Profiler Tutorial**](https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html)

使用 TensorBoard profiling 工具分析 PyTorch 模型的指南。

### 分布式技术

[**Data parallelism**](https://siboehm.com/articles/22/data-parallel-training)

对深度学习中数据并行训练的全面解释。

[**ZeRO**](https://arxiv.org/abs/1910.02054)

介绍了用于大模型训练显存优化的 ZeRO（Zero Redundancy Optimizer）。

[**FSDP**](https://arxiv.org/abs/2304.11277)

PyTorch 中 Fully Sharded Data Parallel 训练的实现。

[**Tensor and Sequence Parallelism + Selective Recomputation**](https://arxiv.org/abs/2205.05198)

用于高效大规模模型训练的高级技术，结合了不同的并行策略。

[**Pipeline parallelism**](https://developer.nvidia.com/blog/scaling-language-model-training-to-a-trillion-parameters-using-megatron/#pipeline_parallelism)

NVIDIA 关于为大模型训练实现流水线并行的指南。

[**Breadth first Pipeline Parallelism**](https://arxiv.org/abs/2211.05953)

包含围绕 PP 调度的广泛讨论。

[**All-reduce**](https://andrew.gibiansky.com/blog/machine-learning/baidu-allreduce/)

对分布式训练中使用的环形 all-reduce 算法的详细解释。

[**Ring-flash-attention**](https://github.com/zhuzilin/ring-flash-attention)

将 ring attention 机制与 flash attention 结合起来实现高效训练。

[**Ring attention tutorial**](https://coconut-mode.com/posts/ring-attention/)

解释 ring attention 概念和实现的教程。

[**ZeRO and 3D**](https://www.deepspeed.ai/tutorials/large-models-w-deepspeed/#understanding-performance-tradeoff-between-zero-and-3d-parallelism)

DeepSpeed 关于理解 ZeRO 与 3D 并行策略之间权衡的指南。

[**Mixed precision training**](https://arxiv.org/abs/1710.03740)

介绍了用于深度学习模型的混合精度训练技术。

[**Visualizing 6D Mesh Parallelism**](https://main-horse.github.io/posts/visualizing-6d/)

解释了 6D 并行网格中涉及的集体通信。

### 硬件

[**Fire-Flyer - a 10,000 PCI chips cluster**](https://www.arxiv.org/abs/2408.14158)

DeepSeek 关于设计一个包含 1 万块 PCI GPU 的集群的报告。

[**Meta's 24k H100 Pods**](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)

Meta 对其使用 NVIDIA H100 GPU 构建的大规模 AI 基础设施的详细概述。

[**Semianalysis - 100k H100 cluster**](https://www.semianalysis.com/p/100000-h100-clusters-power-network)

对大规模 H100 GPU 集群及其对 AI 基础设施影响的分析。

[**Modal GPU Glossary**](https://modal.com/gpu-glossary/readme)

给人读的 CUDA 文档

### 其他

[**Stas Bekman's Handbook**](https://github.com/stas00/ml-engineering)

一本覆盖 LLM 训练各个方面的综合手册。

[**Bloom training chronicles**](https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/chronicles.md)

BLOOM 模型训练过程和挑战的详细文档。

[**OPT logbook**](https://github.com/facebookresearch/metaseq/blob/main/projects/OPT/chronicles/OPT175B_Logbook.pdf)

Meta 记录 OPT-175B 模型训练过程的详细日志。

[**Harm's law for training smol models longer**](https://www.harmdevries.com/post/model-size-vs-compute-overhead/)

研究模型大小与训练开销之间的关系。

[**Harm's blog for long context**](https://www.harmdevries.com/post/context-length/)

从数据和训练成本角度研究长上下文训练。

[**GPU Mode**](https://www.youtube.com/@GPUMODE/videos)

一个 GPU 阅读小组和社区。

[**EleutherAI Youtube channel**](https://youtube.com/playlist?list=PLvtrkEledFjqOLuDB_9FWL3dgivYqc6-3&si=fKWPotx8BflLAUkf)

ML Scalability & Performance Reading Group

[**Google Jax Scaling book**](https://jax-ml.github.io/scaling-book/)

如何扩展你的模型

[**@fvsmassa & @TimDarcet FSDP**](https://github.com/facebookresearch/capi/blob/main/fsdp.py)

独立的约 500 行 FSDP 实现

[**thonking.ai**](https://www.thonking.ai/)

Horace He 的一些博客文章 - Making GPUs go BRRR..

[**Aleksa's ELI5 Flash Attention**](https://gordicaleksa.medium.com/eli5-flash-attention-5c44017022ad)

对 Flash Attention 的简明解释

[**TunibAI's 3D parallelism tutorial**](https://github.com/tunib-ai/large-scale-lm-tutorials)

使用 PyTorch 的大规模语言建模教程。

## 附录

### A0：并行编程速成课

在整篇博客中，我们会把 LLM 训练从一块 GPU 扩展到数百块 GPU。这需要在所有机器之间通信并同步权重、梯度和数据。有一组专门用于实现这些事情的分布式模式，叫做 **_collective operations_**。在本节中，我们会快速过一遍 _Broadcast, AllReduce, Scatter_ 等操作。我们开始吧！

总体设定是：我们有若干个独立节点，它们可以是 CPU 核、GPU 或计算节点。每个节点会执行一些计算，然后我们希望把结果或结果的一部分传给其他节点，用于下一步计算 (t+1)。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a0_general.png)

也许我们需要把一个节点的结果发送给所有其他节点，或者需要把每个节点上的中间结果求和，以报告总体结果。通常，会有一个地位更高的节点扮演中心角色，这里用 `root` 表示，它是某些操作的目标或源。让我们从最简单的原语之一开始：broadcast 操作。

#### Broadcast

一个非常常见的模式是，你在 Node 1 上有一些数据，并希望把它分享给所有其他节点，让它们可以用这些数据做计算。broadcast 操作做的正是这件事：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a0_broadcast.png)

PyTorch 原生提供了 collective operations，所以我们可以很容易写一个小例子来展示 broadcasting 如何工作。我们首先需要用 `dist.initi_process_group` 初始化一个进程组，它会设置通信后端（我们稍后会讨论 NCCL），确定存在多少个 worker（也就是节点），并为每个 worker 分配一个 rank（可以通过 `dist.get_rank` 获取）。最后，它会在这些 worker 之间建立连接。

为了展示 `dist.broadcast` 操作，我们在 `rank=0` 上创建一个包含非零值的张量，并在其他 worker 上创建全零张量。然后我们把 `rank=0` 张量通过 `dist.broadcast(tensor, src=0)` 分发给所有其他 rank：

import torch import torch.distributed as dist def init_process():
dist.init_process_group(backend='nccl') torch.cuda.set_device(dist.get_rank())
def example_broadcast(): if dist.get_rank() == 0: tensor = torch.tensor([1, 2,
3, 4, 5], dtype=torch.float32).cuda() else: tensor = torch.zeros(5,
dtype=torch.float32).cuda() print(f"Before broadcast on rank {dist.get_rank()}:
{tensor}") dist.broadcast(tensor, src=0) print(f"After broadcast on rank
{dist.get_rank()}: {tensor}") init_process() example_broadcats()

你可以用 `torchrun --nproc_per_node=3 dist_op.py` 运行上面的脚本（这需要 3 块 GPU；或者相应修改 `nproc_per_node`），你应该会看到如下输出：

Before broadcast on rank 0: tensor([1., 2., 3., 4., 5.], device='cuda:0') Before
broadcast on rank 1: tensor([0., 0., 0., 0., 0.], device='cuda:1') Before
broadcast on rank 2: tensor([0., 0., 0., 0., 0.], device='cuda:2') After
broadcast on rank 0: tensor([1., 2., 3., 4., 5.], device='cuda:0') After
broadcast on rank 1: tensor([1., 2., 3., 4., 5.], device='cuda:1') After
broadcast on rank 2: tensor([1., 2., 3., 4., 5.], device='cuda:2')

很好，看起来它按预期工作。注意，由于我们无法控制哪条 print 语句先执行，rank 消息可能不会按顺序打印（这里为了可读性把它们排好了）。现在让我们继续看 Reduce 和 AllReduce 模式！

#### Reduce & AllReduce

Reduce 模式是分布式数据处理里最基础的模式之一。其思想是，你希望通过某个函数 `f()` 合并每个节点上的数据，例如求和或求平均。在 Reduce 范式中，结果只会被发送到 root 节点；而在 AllReduce 情况下，结果会被 broadcast 到所有节点：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a0_reduce_allreduce.png)

当然，并不存在一个能执行该操作的神奇“自由飞行”节点；通常每个节点都会在由节点构成的环形或树形结构中执行一部分计算。下面是一个简单例子：假设我们需要对每个节点上的数字求和，并且节点以环形模式连接。第一个节点把自己的数字发给一个邻居，后者会把自己的数字加到收到的数字上，然后再转发给下一个邻居。沿节点环完成一轮之后，第一个节点就会收到总和。

下面的代码运行一个简单的 Reduce 操作来对张量求和；我们用 `op=dist.ReduceOp.SUM` 指定要使用的操作（你可以在 [PyTorch docs](https://pytorch.org/docs/stable/distributed.html#torch.distributed.ReduceOp) 中找到关于支持操作的更多信息）：

def example_reduce(): tensor = torch.tensor([dist.get_rank() + 1] * 5,
dtype=torch.float32).cuda() print(f"Before reduce on rank {dist.get_rank()}:
{tensor}") dist.reduce(tensor, dst=0, op=dist.ReduceOp.SUM) print(f"After reduce
on rank {rank}: {tensor}") init_process() example_reduce()

注意，在 Reduce 操作中，只有 `dst` 节点上的张量会被更新：

Before reduce on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0') Before
reduce on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1') Before reduce on
rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2') After reduce on rank 0:
tensor([6., 6., 6., 6., 6.], device='cuda:0') After reduce on rank 1:
tensor([2., 2., 2., 2., 2.], device='cuda:1') After reduce on rank 2:
tensor([3., 3., 3., 3., 3.], device='cuda:2')

类似地，我们也可以执行 AllReduce（在这种情况下不需要指定目标）：

def example_all_reduce(): tensor = torch.tensor([dist.get_rank() + 1] * 5,
dtype=torch.float32).cuda() print(f"Before all_reduce on rank {dist.get_rank()}:
{tensor}") dist.all_reduce(tensor, op=dist.ReduceOp.SUM) print(f"After
all_reduce on rank {dist.get_rank()}: {tensor}") init_process()
example_all_reduce()

在这种情况下，所有节点上都可以得到结果：

Before all_reduce on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before all_reduce on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before all_reduce on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2') After
all_reduce on rank 0: tensor([6., 6., 6., 6., 6.], device='cuda:0') After
all_reduce on rank 1: tensor([6., 6., 6., 6., 6.], device='cuda:1') After
all_reduce on rank 2: tensor([6., 6., 6., 6., 6.], device='cuda:2')

现在让我们转向下一个分布式通信操作。在许多真实场景中，每个节点会各自执行许多复杂计算，然后我们需要在节点之间共享最终结果。Gather 和 AllGather 正是这种情况下要用的操作。我们来看一下！

#### Gather & AllGather

Gather 和 AllGather 与 Broadcast 很相似，因为它们都允许在不修改数据的情况下在节点间分发数据。与 Broadcast 的主要区别在于，这里并不是有一个值需要从一个节点分享给所有其他节点，而是每个节点都有自己的一块数据，我们希望要么把所有数据聚合到一个节点上（Gather 情况），要么把所有数据聚合到所有节点上（AllGather 情况）。一图胜千言，我们来看图：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a0_gather_allgather.png)

注意，虚线表示有些数据实际上完全没有移动（因为它已经在该节点上了）。

在 gather 操作中，我们需要准备一个容器对象来存放聚合后的张量，在这个例子中就是 `gather_list`：

def example_gather(): tensor = torch.tensor([dist.get_rank() + 1] * 5,
dtype=torch.float32).cuda() if dist.get_rank() == 0: gather_list = [
torch.zeros(5, dtype=torch.float32).cuda() for _ in range(dist.get_world_size())
] else: gather_list = None print(f"Before gather on rank {dist.get_rank()}:
{tensor}") dist.gather(tensor, gather_list, dst=0) if dist.get_rank() == 0:
print(f"After gather on rank 0: {gather_list}") init_process() example_gather()

我们可以看到，`gather_list` 确实包含了所有 rank 的张量：

Before gather on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0') Before
gather on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1') Before gather on
rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2') After gather on rank 0:
[tensor([1., 1., 1., 1., 1.], device='cuda:0'), tensor([2., 2., 2., 2., 2.],
device='cuda:0'), tensor([3., 3., 3., 3., 3.], device='cuda:0')]

对于 AllGather 示例，我们唯一需要改变的是：每个节点都需要为结果准备一个占位容器：

def example_all_gather(): tensor = torch.tensor([dist.get_rank() + 1] * 5,
dtype=torch.float32).cuda() gather_list = [ torch.zeros(5,
dtype=torch.float32).cuda() for _ in range(dist.get_world_size()) ]
print(f"Before all_gather on rank {dist.get_rank()}: {tensor}")
dist.all_gather(gather_list, tensor) print(f"After all_gather on rank
{dist.get_rank()}: {gather_list}") init_process() example_all_gather()

确实，我们可以看到现在每个节点都拥有所有数据：

Before all_gather on rank 0: tensor([1., 1., 1., 1., 1.], device='cuda:0')
Before all_gather on rank 1: tensor([2., 2., 2., 2., 2.], device='cuda:1')
Before all_gather on rank 2: tensor([3., 3., 3., 3., 3.], device='cuda:2') After
all_gather on rank 0: [tensor([1., 1., 1., 1., 1.], device='cuda:0'),
tensor([2., 2., 2., 2., 2.], device='cuda:0'), tensor([3., 3., 3., 3., 3.],
device='cuda:0')] After all_gather on rank 1: [tensor([1., 1., 1., 1., 1.],
device='cuda:1'), tensor([2., 2., 2., 2., 2.], device='cuda:0'), tensor([3., 3.,
3., 3., 3.], device='cuda:0')] After all_gather on rank 2: [tensor([1., 1., 1.,
1., 1.], device='cuda:2'), tensor([2., 2., 2., 2., 2.], device='cuda:2'),
tensor([3., 3., 3., 3., 3.], device='cuda:2')]

那么 gather 的反向操作是什么呢？在这种情况下，我们会在一个节点上拥有所有数据，并希望把它分发/切分给各个节点，也可能中间还要做一些处理。我们可以使用 Scatter；如果中间包含一个操作，则可以使用 Reduce Scatter 模式：

#### Scatter & ReduceScatter

顾名思义，Scatter 操作的目标是拿一个节点上的数据，并把它的切片分发给所有其他节点。因此它不同于不做切片、只复制数据的 Broadcast；它在逻辑上是 Gather 操作的反向操作。

ReduceScatter 模式稍微复杂一些：想象一下，你像 Reduce 情况那样应用一个操作，但不是把结果只移动到一个节点，而是还把结果均匀分发给所有节点：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a0_scatter_reducescatter.png)

Scatter 操作用代码写出来时，和 Gather 正好相反：我们不是准备一个张量列表作为目标，而是把源数据准备成一个我们想要分发的张量列表。我们还需要指定 `src`：

def example_scatter(): if dist.get_rank() == 0: scatter_list = [ torch.tensor([i
+ 1] * 5, dtype=torch.float32).cuda() for i in range(dist.get_world_size()) ]
print(f"Rank 0: Tensor to scatter: {scatter_list}") else: scatter_list = None
tensor = torch.zeros(5, dtype=torch.float32).cuda() print(f"Before scatter on
rank {dist.get_rank()}: {tensor}") dist.scatter(tensor, scatter_list, src=0)
print(f"After scatter on rank {dist.get_rank()}: {tensor}") init_process()
example_scatter()

结果中我们可以看到，空张量被 `scatter_list` 的内容填充了：

Rank 0: Tensor to scatter: [tensor([1., 1., 1., 1., 1.], device='cuda:0'),
tensor([2., 2., 2., 2., 2.], device='cuda:0'), tensor([3., 3., 3., 3., 3.],
device='cuda:0')] Before scatter on rank 0: tensor([0., 0., 0., 0., 0.],
device='cuda:0') Before scatter on rank 1: tensor([0., 0., 0., 0., 0.],
device='cuda:1') Before scatter on rank 2: tensor([0., 0., 0., 0., 0.],
device='cuda:2') After scatter on rank 0: tensor([1., 1., 1., 1., 1.],
device='cuda:0') After scatter on rank 1: tensor([2., 2., 2., 2., 2.],
device='cuda:1') After scatter on rank 2: tensor([3., 3., 3., 3., 3.],
device='cuda:2')

让我们创建一些更有趣的数据来展示 ReduceScatter 逻辑：在每个节点上，我们都创建一个由 2 元素向量组成的列表，其中数值随节点 rank 缩放，并对列表中的不同张量施加不同幂次（这有点难以想象，所以直接看下面的例子）：

def example_reduce_scatter(): rank = dist.get_rank() world_size =
dist.get_world_size() input_tensor = [ torch.tensor([(rank + 1) * i for i in
range(1, 3)], dtype=torch.float32).cuda()**(j+1) for j in range(world_size) ]
output_tensor = torch.zeros(2, dtype=torch.float32).cuda() print(f"Before
ReduceScatter on rank {rank}: {input_tensor}")
dist.reduce_scatter(output_tensor, input_tensor, op=dist.ReduceOp.SUM)
print(f"After ReduceScatter on rank {rank}: {output_tensor}") init_process()
example_reduce_scatter()

让我们打印出所创建的数据模式。我们也立刻可以看到 ReduceScatter 模式：第一个 rank 收到了来自每个节点的第一个张量之和，第二个 rank 包含每个节点上第二个张量的和，依此类推：

Before ReduceScatter on rank 0: [tensor([1., 2.], device='cuda:0'), tensor([1.,
4.], device='cuda:0'), tensor([1., 8.], device='cuda:0')] Before ReduceScatter
on rank 1: [tensor([2., 4.], device='cuda:1'), tensor([ 4., 16.],
device='cuda:1'), tensor([ 8., 64.], device='cuda:1')] Before ReduceScatter on
rank 2: [tensor([3., 6.], device='cuda:2'), tensor([ 9., 36.], device='cuda:2'),
tensor([ 27., 216.], device='cuda:2')] After ReduceScatter on rank 0: tensor([
6., 12.], device='cuda:0') After ReduceScatter on rank 1: tensor([14., 56.],
device='cuda:1') After ReduceScatter on rank 2: tensor([ 36., 288.],
device='cuda:2')

让我们快速看一下 AllReduce 的一个常见实现：使用 ReduceScatter 和 AllGather 的 Ring AllReduce。

#### 快速聚焦 Ring AllReduce

**_Ring AllReduce_** 是 AllReduce 的一种具体实现，针对可扩展性做了优化。它不是让所有设备彼此直接通信，因为那样可能造成通信瓶颈；Ring All-Reduce 可以拆成两个关键步骤：ReduceScatter 和 AllGather。它的工作方式如下：

  1. **ReduceScatter**
     * 每个设备把自己的数据（例如梯度）切成多个 chunk，并把一个 chunk 发送给邻居。同时，每个设备也会从另一个邻居接收一个 chunk。
     * 当每个设备接收到一个 chunk 时，它会把自己对应的 chunk 加到接收到的 chunk 上（reduce）。
     * 这个过程会沿环持续进行，直到每个设备都持有一个部分 reduce 后的 chunk，表示该 chunk 在所有设备上的梯度之和。
  2. **AllGather**
     * 现在，每个设备都需要从其他设备收集完全 reduce 后的 chunk。
     * 各设备开始把自己 reduce 后的 chunk 发送给邻居。
     * 每个设备会继续转发它收到的 chunk，直到每个设备都拥有所有完全 reduce 后的 chunk，从而让每个设备得到完整的、求和后的梯度。

让我们用下面的 gif 来说明这个过程。这里我们有 5 块 GPU，每块 GPU 上都有一个长度为 5 的张量。第一段动画展示了 ReduceScatter 步骤，在最后，每块 GPU 都会收到某一特定数据 chunk 的 reduce 结果（橙色矩形）。

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a0_reduce_scatter.gif)

下一段动画展示 AllGather 步骤，在最后，每块 GPU 都会得到 AllReduce 操作的完整结果：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a0_all_gather.gif)

你可能已经注意到，在 reduce-scatter 和 all-gather 两个步骤中，N 块 GPU 中的每一块都会发送和接收 N-1 次值。每次传输时，每块 GPU 发送 \frac{K}{N} 个值，其中 K 是在 GPU 间被求和的数组中的总值数。因此，每块 GPU 传入和传出的总数据量是 2 \times (N-1) \times \frac{K}{N}。当 N（GPU 数量）很大时，每块 GPU 传入和传出的总数据量近似为 2 \times K，其中 K 是总参数数量。

**关于 AllReduce，有两个关键点需要记住：**

  1. 当 N（GPU 数量）很大时，AllReduce 的通信成本约为 2xK。
  2. 一个 AllReduce 操作可以分解成一个 reduce-scatter，后接一个 all-gather。ReduceScatter 和 AllGather 各自的通信成本约为 AllReduce 的一半，也就是约 K。

可以看到，这种实现即使在节点间带宽有限的情况下也能高效利用带宽。

我们现在已经看过分布式操作的主要构件了，不过在看到它们实际发挥作用之前，先来看一种用于同步的特殊操作：Barrier。

#### Barrier

Barrier 是一个用于同步所有节点的简单操作。只有当所有节点都到达 barrier 之后，barrier 才会解除；之后它们才被允许继续后续计算：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a0_barrier.png)

我们可以通过在每个节点上设置不同的 sleep 时间，轻松模拟延迟节点，并观察它们全部通过 barrier 需要多长时间：

def example_barrier(): rank = dist.get_rank() t_start = time.time() print(f"Rank
{rank} sleeps {rank} seconds.") time.sleep(rank) # Simulate different processing
times dist.barrier() print(f"Rank {rank} after barrier time delta:
{time.time()-t_start:.4f}") init_process() example_barrier()

我们可以看到，虽然第一个 rank 完全没有 sleep，但它也花了 2 秒才通过 barrier：

Rank 0 sleeps 0 seconds. Rank 1 sleeps 1 seconds. Rank 2 sleeps 2 seconds. Rank
0 after barrier time delta: 2.0025 Rank 1 after barrier time delta: 2.0025 Rank
2 after barrier time delta: 2.0024

像这样同步所有节点时需要小心，因为这会违背并行独立操作的目的，因而可能拖慢整个处理流程。在许多情况下，如果一个快节点已经开始处理下一个任务，也完全可以接受；因为这个快节点也可能在下一次迭代中变慢，从而在整个过程中把延迟摊平。

在转向实际的分布式训练实现之前，让我们先解开一个谜题：NCCL 到底是什么？

#### NCCL: NVIDIA Collective Communications Library

在许多 GPU 上训练大模型时，我们有时可能会淘到金子，但总会遇到 nickel（或 NCCL 🥁）！那是什么？

有几个实现 collective communication 并受到 PyTorch 支持的库：经典的 **_MPI_**（Message Passing Interface）、Meta 的 **_Gloo_**，最后还有 `NCCL`（NVIDIA Collective Communications Library）。它们在 collective communication 模式方面提供相似功能，但针对不同硬件设置做了优化；NCCL 设计用于高效服务 GPU-GPU 通信，而 MPI 和 Gloo 则设置用于 CPU-CPU 或 CPU-GPU 通信。PyTorch 提供了一个[很棒的指南](https://pytorch.org/docs/stable/distributed.html#which-backend-to-use)，帮助你决定使用哪一个：

  * GPU 训练：使用 NCCL
  * CPU 训练：使用 Gloo

决策树里还有一些更细的点，我们留给读者去探索上面引用的 PyTorch 指南。

现在我们已经讲完了分布式训练的基础操作，你应该已经准备好轻松跟上这篇博客了。

### A1：分布式训练 Profiling

#### Kernel

让我们先假设目前这些 kernel 已经集成进 PyTorch。作为一个简单例子，我们可以看 PyTorch 中实现为 `torch.nn.functional.layer_norm` 的 Layer Normalization 函数。有几种方法可以 profile 这个函数底层的 kernel。最直接的方法可能是使用 Python 的 `time` 模块。不过，由于 CUDA 操作是异步的，用这种方法计时只会捕获在 Python 中启动 kernel 的开销，而不是 kernel 本身的实际执行时间。

为了解决这个问题，我们可以使用 `torch.cuda.Event` 进行准确计时，并使用 `torch.cuda.synchronize()` 指令确保我们等待 kernel 执行完成。下面的代码片段展示了这种方法：

def profile_pytorch(func, input): # Create CUDA events to track time. CUDA
operations are asynchronous, start = torch.cuda.Event(enable_timing=True) #
Event to mark the start time end = torch.cuda.Event(enable_timing=True) # Event
to mark the end time # Warmup to eliminate any overhead from the first run,
which might not reflect # the actual performance. for _ in range(10):
func(input) # Record the start time before executing the function start.record()
func(input) # Call the function we want to profile # Record the end time after
the function has completed end.record() # Synchronize the CUDA operations to
ensure all operations are completed # before measuring the elapsed time.
torch.cuda.synchronize() # Calculate and return the elapsed time in
milliseconds. return start.elapsed_time(end)

更有效的 profiling 方法是使用前面解释过的 PyTorch Profiler。例如，考虑下面的代码：

import torch import torch.nn.functional as F def pytorch_layer_norm(input):
return F.layer_norm(input, input.size()[1:]) a = torch.randn(10000,
10000).cuda() with torch.profiler.profile( activities=[
torch.profiler.ProfilerActivity.CPU, # Profile CPU activities
torch.profiler.ProfilerActivity.CUDA, # Profile CUDA activities ], # Define a
schedule for the profiler schedule=torch.profiler.schedule( wait=1, # Wait for 1
iteration before starting to profile warmup=3, # Warm up for 3 iterations to
stabilize performance active=2, # Profile for 2 active iterations repeat=1, #
Repeat the profiling schedule once ),
on_trace_ready=torch.profiler.tensorboard_trace_handler('.'), ) as p: for iter
in range(10): pytorch_layer_norm(a) p.step() # Print a table of the profiling
results, sorted by total CUDA time, limited to the top 10 entries
print(p.key_averages().table(sort_by="cuda_time_total", row_limit=8))

这会打印按总 CUDA 时间排序的聚合 profiling 结果，输出如下：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a1_kernels.png)

你也可以像前面提到的那样，在 `chrome://tracing/` 上尝试检查 trace。

💡 提示

如果你刚开始使用这个工具，可以用左右方向键在 trace 中导航。此外，还可以按住 **Alt** 键并用鼠标左右滚动来放大和缩小。

放大之后，你可以在这个 trace 中观察调用 `layer_norm` 时的操作流：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a1_profile_trace.png)

这个序列从 CPU（上半部分）中的 `aten::layer_norm` 开始，进入 `aten::native_layer_norm`，然后转到 `cudaLaunchKernel`。从这里开始，我们进入 GPU，在那里会调用 `vectorized_layer_norm_kernel` kernel。

📝 说明

你可以通过在 profiler 中把 `profile_memory` 设置为 `True` 来启用 memory profiling。不过，这可能会生成更复杂的 trace。

虽然 PyTorch Profiler 能快速概览性能，**NVIDIA Nsight Compute (ncu)** 则能提供对 GPU 性能更深入的洞察，包括每个 kernel 的详细执行时间和显存占用。运行 profiler 非常简单：

ncu --set full python layer_norm.py

其中 `layer_norm.py` 是一个直接执行 layer normalization 函数的文件。这个命令会生成日志输出，但更有效的可视化结果方式是设置输出标志：

ncu --set full -o output python layer_norm.py

然后用 Nsight Compute 打开 `output.ncu-rep` 文件，你会看到类似下面的视图：

![image.png](https://huggingface.co/spaces/nanotron/ultrascale-playbook/resolve/main/assets/images/a1_ncu.png)

它会清楚地警告计算和显存利用率情况，并说明如何让 kernel 更好地平衡计算与显存、达到最大 occupancy。

#### CPP 扩展

如果你想 profile 的 kernel 还没有集成进 PyTorch，可以使用 PyTorch 的 `cpp_extension` 模块轻松编译并运行自定义 CUDA 代码。这个流程很直接：只需要在 `.cu` 文件中创建你的 CUDA kernel，并使用 `load` 函数从 `cpp_extension` 模块在 Python 中加载它。

`.cu` 文件对于一个简单的 `add` kernel 会像这样：

#include  #include  #include  __global__ void add_kernel(float* x, float* y,
float* output, int size) { int index = blockIdx.x * blockDim.x + threadIdx.x; if
(index < size) { output[index] = x[index] + y[index]; } } void
add_cuda(torch::Tensor x, torch::Tensor y, torch::Tensor output) { int threads =
1024; int blocks = (x.size(0) + threads - 1) / threads;
add_kernel<<>>(x.data_ptr(), y.data_ptr(), output.data_ptr(), x.size(0)); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("add_cuda", &add;_cuda, "Vector
addition (CUDA)"); }

加载该 kernel 的 python 文件如下：

import torch from torch.utils.cpp_extension import load # Load and compile the
CUDA extension vector_add = load( name="vector_add", sources=["add_kernel.cu"],
verbose=True ) # Define input tensors size = 10000 x = torch.randn(size,
device='cuda') y = torch.randn(size, device='cuda') output = torch.empty(size,
device='cuda') # Run the CUDA kernel vector_add.add_cuda(x, y, output)

使用这种方法，你就可以像前面用 PyTorch profiler 或 NVIDIA 工具演示的那样，对自定义 CUDA kernel 进行 profiling。

### A2：LLM 训练中的典型尺度

让我们对 LLM 训练中各种东西的典型大小建立直觉。当我们谈到显存或计算时，经常是在数“元素”，你可以把它们理解为张量中的数字。要得到实际的内存字节数，需要乘以每个数字的大小（例如 bf16 是 2 字节，fp32 是 4 字节）。

下面是一些快速的粗略量级：

  * **输入 token：** 对于每个 batch，我们处理 seq \cdot mbs 个 token，其中 mbs 是微批大小，seq 是序列长度。
  * **激活（hidden states）：** 对于单层，hidden state 张量大小是 seq \cdot mbs \cdot h 个元素。
  * **模型权重和梯度：** 模型中的每个权重矩阵（比如 linears 中的矩阵）大约有 h^2 个元素。这是针对每个权重矩阵而言。梯度大小与权重相同。
  * **优化器状态：** 对于每个权重矩阵（包含 h^2 个元素），如果你使用像 Adam 这样的优化器并采用混合精度训练，它会以 fp32 精度保存 momentum 和 variance 状态（2 \cdot h^2），再加上 fp32 的 master weights（h^2）。因此每个权重矩阵的 optimizer states 总量大约是 (6 \cdot h^2)。
  * **总模型参数：** 对于每个 Transformer block：
    * 注意力参数：
      * QKV 投影：3h^2 个参数
      * 输出投影：h^2 个参数
    * 带 GLU 的 MLP 参数：
      * gate 和 up 投影：8h^2 个参数（2 个大小为 h \times 4h 的矩阵）
      * down 投影：4h^2 个参数（1 个大小为 4h \times h 的矩阵）
    * 每个 block 总计：使用 GLU MLP 时为 16h^2，不使用 GLU 时为 12h^2
    * 对于完整模型：16h^2 \cdot num\_layers（使用 GLU）
    * 额外参数：
      * 输入嵌入：vocab\_size \cdot h
      * LM head：vocab\_size \cdot h（如果不与输入嵌入绑定）
      * 位置嵌入（如果使用）：max\_seq\_len \cdot h
  * **前向传播和反向传播计算量（FLOPs）：** 对前向传播 FLOPs 的非常粗略估计是 2 \cdot num\_tokens \cdot num\_params。而反向传播计算量是它的两倍：4 \cdot num\_tokens \cdot num\_params。

### A3：计算/通信重叠的数学

使用上一节中的公式，我们可以估计在分布式训练中，计算和通信什么时候能够有效重叠。让我们以数据并行（ZeRO-0）为例。

#### 数据并行通信分析

需要通信的梯度总大小是：

  * 梯度 = 参数 ≈ num\_layers \cdot 16h^2

在反向传播期间，这些梯度会以 bucket（默认 25MB）的形式通信。对每个 bucket 执行 all-reduce 的通信时间是：

t_{comm} = t_{comm\_bucket} = \frac{bucket\_size \cdot 2(DP-1)}{DP \cdot
peak\_bw}

📝 说明

对于带宽计算，我们使用 [NCCL documentation](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md#summary) 中的总线带宽公式。这些公式在计算 GPU 之间的有效带宽时，会考虑具体的通信模式。

反向传播的计算时间是：

t_{compute} = \frac{4 \cdot num\_tokens \cdot num\_params}{peak\_flops}

为了实现有效重叠，我们需要：

\frac{t_{comm}}{t_{compute}} = \frac{num\_params}{2 \cdot num\_tokens} \cdot
\frac{DP-1}{DP} \cdot \frac{peak\_flops}{peak\_bw} \leq 1

这个比值有助于判断通信是否会成为训练瓶颈。当该比值小于 1 时，通信可以完全与计算重叠。

#### ZeRO-3 (FSDP) 通信分析

对于 ZeRO-3，参数和梯度会在 GPU 间分片。让我们分析一个模型的通信模式，其中每个 Transformer block 大小为 16h^2 个参数：

  * 对于前向传播中的每个 Transformer block：
    * Allgather 参数：每个 rank 为 16h^2/DP 字节
  * 对于反向传播中的每个 Transformer block：
    * Allgather 参数：每个 rank 为 16h^2/DP 字节
    * Reducescatter 梯度：每个 rank 为 16h^2/DP 字节
  * 每个 block 的总通信量：3 \cdot 16h^2/DP 字节
  * 完整模型的总通信量：3 \cdot num\_layers \cdot 16h^2/DP 字节

allgather 操作的通信时间是：

t_{comm} = 16h^2 \cdot \frac{DP-1}{DP \cdot peak\_bw}

一个 decoder layer 前向传播的计算时间是：

t_{compute} = \frac{32 \cdot seq\_len \cdot mbs \cdot h^2}{peak\_flops}

为了让计算与通信有效重叠，我们需要：

\frac{t_{comm}}{t_{compute}} = \frac{1}{2 \cdot seq\_len \cdot mbs} \cdot
\frac{DP-1}{DP} \cdot \frac{peak\_flops}{peak\_bw} \leq 1

当这个比值小于 1 时，下一层参数的通信可以隐藏在当前层计算背后。

`

#### TP 通信分析

对于张量并行（TP），在线性层期间，激活会在 GPU 间分片。让我们分析这种通信模式：

  * 对于前向传播中的每个 column linear：
    * Allgather 激活：每个 rank 为 seq \cdot mbs \cdot h/TP 字节
  * 对于反向传播中的每个 column linear：
    * Reducescatter 梯度：每个 rank 为 seq \cdot mbs \cdot h/TP 字节
  * row linears 反过来也是如此。每个 Transformer block 有 2 个 column linears 和 2 个 row linears。
  * 每个 block 的总通信量：8 \cdot seq \cdot mbs \cdot h/TP 字节
  * 完整模型的总通信量：8 \cdot num\_layers \cdot seq \cdot mbs \cdot h/TP 字节

让我们分析一下，是否可以把某一层的 allgather 通信与下一个 linear 的计算重叠起来。allgather 操作的通信时间是：

t_{comm} = \frac{seq \cdot mbs \cdot h \cdot (TP-1)}{TP \cdot peak\_bw}

而下一个 linear（参数为 h^2）的计算时间是：

t_{compute} = \frac{2 \cdot seq \cdot mbs \cdot h^2}{TP \cdot peak\_flops}

为了实现有效重叠，我们希望通信时间小于计算时间：

\frac{t_{comm}}{t_{compute}} = \frac{TP-1}{2 \cdot h} \cdot
\frac{peak\_flops}{peak\_bw} \leq 1

这个比值告诉我们，是否能成功把 allgather 通信隐藏在下一个 linear 的计算背后。有意思的是，这个比值只取决于 hidden size h 和张量并行度 TP，而不取决于序列长度或 batch size。

#### PP 通信分析

对于流水线并行（PP），激活和梯度会在流水线阶段之间通信。让我们分析这种通信模式：

  * 对于前向传播中的每个 microbatch：
    * 接收并发送激活：2 \cdot seq \cdot mbs \cdot h 字节
  * 对于反向传播中的每个 microbatch：
    * 接收并发送梯度：2 \cdot seq \cdot mbs \cdot h 字节
  * 每个 microbatch 的总通信量：4 \cdot seq \cdot mbs \cdot h 字节
  * 对于梯度累积步数（gas），总通信量为：4 \cdot gas \cdot seq \cdot mbs \cdot h 字节

让我们分析一下，是否可以把激活/梯度通信与下一个 Transformer block 的计算重叠起来。下一个流水线阶段中 Transformer blocks 的计算时间是：

t_{compute} = \frac{32 \cdot seq \cdot mbs \cdot h^2 \cdot
num\_layers\_in\_next\_pp}{peak\_flops}

而 P2P 传输的通信时间是：

t_{comm} = \frac{seq \cdot mbs \cdot h}{peak\_bw}

为了实现有效重叠，我们希望：

\frac{t_{comm}}{t_{compute}} = \frac{peak\_flops}{32 \cdot h \cdot
num\_layers\_in\_next\_pp \cdot peak\_bw} \leq 1

与 TP 类似，这个比值与序列长度和 batch size 无关。它取决于 hidden size h、下一个流水线阶段中的层数，以及硬件的计算能力与 P2P 带宽能力之比。

### 引用

在学术场景中归属本工作时，请按如下方式引用：

    
    
    Tazi et al., "The Ultra-Scale Playbook: Training LLMs on GPU Clusters", 2025.

BibTeX 引用

    
    
    @misc{ultrascale_playbook,
          title={The Ultra-Scale Playbook: Training LLMs on GPU Clusters},
          author={Nouamane Tazi, Ferdinand Mom, Haojun Zhao, Phuc Nguyen, Mohamed Mekkouri, Leandro Werra, Thomas Wolf},
          year={2025},
    }
