20261129

#### 一、基础知识学习

##### GPU硬件架构

![GPU 硬件架构](20261129/figures/gpu-hardware-architecture.png)

一张 GPU 卡上有多个 SM（streaming multiprocessor），每个 SM 都拥有自己的计算资源、寄存器资源、共享内存和 Warp 调度器。

##### GPU存储层次结构

![GPU 存储层次结构](20261129/figures/gpu-memory-hierarchy.png)

性能优化即让数据尽可能在高速存储中完成多次复用，减少低速存储层次的数据搬运。

##### GPU 算子执行流程

![GPU 算子执行流程](20261129/figures/gpu-operator-execution-flow.png)

##### 线程

CUDA 把并行线程组织成：

```
Grid（网格）
└── Block（线程块）
    └── Thread（线程）
```

1、在单次核函数调用中，只有一个 Grid（如果使用了多流 Stream 并发cudaStreamCreate(&stream1)，或者使用了 CUDA Cooperative Groups 等高级特性，可能会有多个 Grid 同时在 GPU 上跑）

2、GPU严格按照<<<blocks, threads>>>写的数量去分配

```cpp
int threads = 256;
int blocks = (N + threads - 1) / threads;
vector_add<<<blocks, threads>>>(A, B, C, N);
//<<<>>> 里就是Block 的配置和 Thread 的配置。它们也可以是二维、三维。
```

但不能乱写。NVIDIA GPU 规定一个 Block 最多只能有 1024个线程，Grid 的维度最多是 3 维（x, y, z）。

3、GPU喜欢并行，切分策略通常遵循一定原则。threads 通常设为 128、256 或 512。如果 PyTorch 调用底层 cuBLAS 的矩阵加法，内置启发式算法（Heuristic）。它会检测当前 GPU 是什么型号（比如 A100 还是 RTX 4090）、数据的维度（是一维数组还是二维矩阵）、数据类型（float16 还是 float32），然后从几百个预先调优好的配置（比如 <<<128, 512>>> 或 <<<256, 128>>>）中选一个跑得最快的。

4.Warp（线程束）是 GPU 硬件执行的最小基本单位。无论你在代码里怎么写，GPU 硬件在底层都会把线程按 32 个一组打包成 Warp。如果最后剩下的线程不够 32 个（比如100 个线程），硬件会把它凑成一个 Warp（有 32 个位置，其中 4 个位置闲置/空转）。在 GPU Kernel 中，需要尽可能避免同一个 Warp 内的复杂数据相关分支，因为Warp 采用 SIMT（Single Instruction Multiple Threads，单指令多线程）执行模式。

grid -> 给SM分配（多个）block -> SM内部的warp scheduler把block拆成若干warp -> warp执行（SM是发射指令的最小单位）

##### tiling

```cpp
float sum = 0.0f;
// 沿着 K 维度（维度长度1024）分 64 次搬运
for (int k_tile = 0; k_tile < 1024; k_tile += 16) {
    // 1. 把 A 和 B 的 16x16 小块搬进 Shared Memory (sA, sB)
    // ... __syncthreads() 等待搬运完成 ...

    // 2. 在 Shared Memory 里做 16x16 的小规模乘法
    for (int k = 0; k < 16; ++k) {
        sum += sA[threadIdx.y][k] * sB[k][threadIdx.x];
    }
    // ... __syncthreads() 等待算完 ...
}
C_global[row][col] = sum; // 最终写回
```

私以为，tiling的核心在于把需要复用的数据拆分到能够装进shared memory内的大小，节省访存时间以实现算子性能优化。

那么tiling的难度实则在于找到合适的分而治之的方式吗？是否有些算子需要的数据是强绑定强先后顺序关联的，导致tiling了也没有效果呢（因为要反复拿不在shared momery的数据）？

把这个问题丢给ai解答了一下：

一、在实际写高性能算子（比如手写 FlashAttention 或者优化 Conv2D）时，Tiling 的难度体现在以下几个方面：

1. 切分维度与数据复用率：
   对于矩阵乘法，经典的分块是把 $A$ 的 Tile 和 $B$ 的 Tile 放进 SMEM。但如果是卷积（Convolution），怎么切？是切特征图（Spatial）、切通道（Channel）还是同时切？切出来的数据，在 SMEM 里的复用次数能达到多少？这直接决定了算子的计算强度。
2. Bank Conflict（存储体冲突）：
   Shared Memory 虽然快，但它被划分为 32 个 Bank（对应 Warp 里的 32 个线程）。如果切分方式不对，比如线程 0 和线程 16 恰好去读了 SMEM 里同一个 Bank 的数据，就会发生严重的冲突，导致 SMEM 的读取速度暴降几十倍。为了解决这个问题，工程师往往要在切分的基础上，额外加一些“Padding（填充）”或者“Swizzling（地址重排）”。
3. 边界处理（Boundary Handling）与分支发散：
   现实中的矩阵大小（比如 $1023 \times 1023$）往往不是 Tile 大小（比如 $16 \times 16$）的整数倍。在边界处，有些线程会越界。如果处理不当，同一个 Warp 里的线程一部分在干活，一部分在空转（Thread Divergence），会严重拖慢性能。
4. 占用率（Occupancy）的博弈：
   Tile 切得越大，shared memory（SMEM）用得越多，数据复用率越高；但是，SMEM 用多了，一个 SM 里能同时容纳的 Block 就少了，Occupancy 变低（SM中SMEM总量固定，切大的tile导致每个block分配的SMEM必须大到足够装下该tile），遇到延迟可能掩盖不住。这是一个极其复杂的“调参”和“架构权衡”过程。

二、 是否存在强绑定/强先后顺序的算子，导致 Tiling 无效？

绝对存在！这类算子不仅存在，而且在大模型时代反而越来越重要。

如果数据的复用率极低，或者存在严苛的时序依赖，Tiling 是无效甚至是有害的（因为搬运数据进 SMEM 本身也要花时间和带宽）。

我们可以把它们分为三大类：

1. 毫无复用率的“访存密集型”算子（Memory-Bound）

- 典型代表：Element-wise 算子（如 `Add`, `ReLU`, `Dropout`）、激活函数（GeLU）。
- 为什么 Tiling 无效：每个元素只读一次，只写一次。没有任何数据能被多个线程复用。你把它搬到 SMEM 纯粹是脱裤子放屁——多了一次无谓的拷贝，直接读显存算完就走才是最优的。这类算子的性能天花板就是显存带宽。

2. 强时序依赖（Sequential Dependency）的算子

- 典型代表：RNN（循环神经网络）的序列计算、自回归生成（如大模型的 Decode 阶段）。
- 为什么 Tiling 无效：在第 $t$ 步的计算，必须严格依赖第 $t-1$ 步的输出。你无法提前把未来的数据搬进 SMEM 并行算，因为未来的数据取决于现在的计算结果。这种“强绑定”把 GPU 庞大的并发能力直接打骨折，只能退化为串行执行。

3. 需要全局视野的“归约（Reduction）”算子

- 典型代表：Softmax、LayerNorm、全局求和（Sum）。
- 为什么 Tiling 受限：以 Softmax 为例，你要算某个元素的概率，必须先求出整个数组的最大值或总和。
  - 在单个 Block 内部，可以通过 Tiling 让一个 Block 算出一部分和，然后再汇总（Reduce）。这叫 Two-pass（两遍法）。
  - 但如果数据极大，跨了多个 Block 甚至多张 GPU，Tiling 就遇到了瓶颈：你无法在一个 Block 的 SMEM 里装下全局数据。你必须先跑一遍 Kernel 算出全局统计量，存到显存，然后再启动第二个 Kernel 去算最终结果。这种全局同步的代价极其高昂。

三、 遇到这类算子怎么优化？（现代 GPU 的破局之道）

既然 Tiling 不是万能的，工业界是怎么解决这些“强依赖”或“零复用”算子的呢？

1. 算子融合（Kernel Fusion）：
   如果 `A + B` 后面跟着一个 `ReLU`，不要启动两个 Kernel。直接写一个 Kernel：`C[i] = max(A[i] + B[i], 0)`。数据从显存读一次，算完直接写回，省去了中间的 Global Memory 读写。这也是为什么 Triton 或 TVM 这种编译器现在这么火的原因，它们极其擅长自动做算子融合。
2. Pipeline（流水线掩盖延迟）：
   虽然数据有依赖（比如 RNN），但可以通过把“搬运显存数据”和“计算 SMEM 数据”做成流水线（异步拷贝 `cp.async`）。计算第 $t$ 步的时候，同时在后台预取第 $t+1$ 步的数据，用时间掩盖空间上的无奈。
3. FlashAttention 的革命性创新：
   传统的 Attention 需要存一个巨大的 $N \times N$ 的 Score 矩阵（极易爆显存）。FlashAttention 天才般地利用了 Tiling + Online Softmax 技术，把 $Q, K, V$ 切块进入 SMEM，虽然牺牲了一次遍历（Two-pass），但硬生生把原本完全装不下的全局强依赖计算，变成了一个可以分块执行的完美算子，彻底改变了显存墙的瓶颈。

##### 算子执行中必须掌握的性能概念

1、occupancy

$$
\mathrm{Occupancy} = \frac{\text{active warps per SM}}{\text{maximum warps per SM}}
$$

由于SM中register file、shared memory容量恒定，且有最大驻留thread/warp/block数量的约束，warp用不满。

Occupancy 高不代表性能一定高。较多的寄存器可能提高数据复用能力，较大的 Shared Memory 可能减少显存访问。因此即使 Occupancy 降低，Kernel 的实际性能也可能提升。

2、wave

$$
\mathrm{Wave} = \frac{\text{total blocks}}{\text{maximum blocks per GPU}}
$$

比如 `dim3 grid(64, 64)`，那么 Total Blocks 就是 4096。假设 GPU 有 100 个 SM，每个 SM 根据资源算出来能装 4 个 Block。那么每个 GPU 最多可同时容纳 $100 \times 4 = 400$ 个 Block，所以 $\mathrm{Wave} = 4096 / 400 = 10.24$。这 0.24 个 Wave（96 个 Block）虽然只能填满四分之一的硬件，但它依然要花掉和第 11 波完整满载差不多的时间（如果它们执行时间一样的话）。这在性能优化里叫尾部效应（Tail Effect）或Wave Quantization（波次量化）。

3、Tile Quantization（分块量化）

假设 Tile 的大小为 $128 \times 128$。当输出矩阵尺寸为 $256 \times 256$ 时，正好需要 4 个 Tile，当输出矩阵尺寸变成 $257 \times 256$ 时，则需要 6 个 Tile。

逻辑计算量只增加了约 0.39%，但 Tile 数量增加了 50%。

如果 Kernel 对边界 Tile 仍然执行完整的矩阵计算，那么实际执行的计算量可能明显增加。因此，算子的 Shape 只发生一点变化，执行时间却可能发生较大的跳变。Tile Quantization 和 Wave Quantization 都是造成这种现象的重要因素。

4、Memory Coalescing（合并访存）

线程访问分散地址，可能需要更多内存事务，传输的数据也可能包含大量无效部分。CPU 和 GPU 在读内存时，都不是按“1个字节（Byte）”来读的，而是按一个固定大小的块（通常称为 Cache Line或 Memory Segment，一般是 32 Byte或 128 Byte）来读取的。

尽量让相邻的线程访问相邻的内存地址（合并访问）。

5、Bank Conflict（存储体冲突）

如果一个 Warp 中多个线程访问同一个 Bank 内的不同地址，就可能产生 Bank Conflict。Bank Conflict 会降低 Shared Memory 的有效访问吞吐。

6、Pipeline（流水线）和 Double Buffer（双缓冲）

如果通过异步搬运实现数据搬运与计算重叠，稳态下可以接近：

$$
T = \max(T_{\text{load}}, T_{\text{compute}})
$$

Double Buffer 的实现思想是准备两块缓冲区，当计算单元正在使用 Buffer 0 中的数据进行计算时，搬运单元可以将下一轮数据搬运到 Buffer 1 中，随后交换两块 Buffer 的角色。

#### 二、论文 TileSight

##### 1、资源向量

$$
\begin{aligned}
\mathbf{u}(o) = \bigl\langle &t_{\mathrm{TC}}, t_{\mathrm{CUDA}}, t_{\mathrm{SFU}}, t_{\mathrm{TMEM}},\\
                            &t_{\mathrm{SMEM}}, t_{\mathrm{L1.5}}, t_{\mathrm{L2}}, t_{\mathrm{DDR}}, t_{\mathrm{Net}} \bigr\rangle
\end{aligned}
$$

其中 $o$ 表示一个 Tile Action。向量中的每一个元素表示该操作对某种硬件资源产生的时间需求。

| 资源     | 含义                  | 典型操作                       |
| :------- | :-------------------- | :----------------------------- |
| **TC**   | Tensor Core           | 矩阵乘加                       |
| **CUDA** | CUDA Core             | 加减乘除、归约                 |
| **SFU**  | Special Function Unit | Exp 等特殊函数                 |
| **TMEM** | Tensor Memory         | Blackwell 架构中的专用片上存储 |
| **SMEM** | Shared Memory         | 片上数据搬运和共享             |
| **L1.5** | 中间缓存层/LRC        | 部分架构的局部缓存访问         |
| **L2**   | 二级缓存              | 跨 SM 数据复用                 |
| **DDR**  | 设备外部显存层        | HBM/GDDR 数据传输              |
| **Net**  | 网络互联              | GPU 间数据通信                 |

如果这两个操作能够充分重叠，可以向量加（可重叠执行），但如果它们之间有严格的数据依赖，就不能直接假设完全重叠。

##### 2、Pipeline Envelope

$$
T = T_{\mathrm{pro}} + \max(N-d, 0) \cdot T_{\mathrm{steady}} + T_{\mathrm{epi}}
$$

| 参数    | 含义               |
| :------ | :----------------- |
| $N$                  | 重复迭代次数       |
| $d$                  | 有效流水线深度参数 |
| $T_{\mathrm{pro}}$    | 流水线启动成本     |
| $T_{\mathrm{steady}}$ | 稳态下每轮迭代时间 |
| $T_{\mathrm{epi}}$    | 流水线排空成本     |

![TileSight 流水线的启动、稳态和排空阶段](20261129/figures/tilesight-pipeline-envelope.png)

Prologue 是启动阶段。最开始还没有数据可以计算，需要先进行数据搬运。

Steady State 是稳态阶段。计算第 $i$ 个 Tile 的同时，搬运后续 Tile 的数据。

Epilogue 是排空阶段。不再继续产生新的 Load，只完成剩余的计算、后处理和 Store。

$$
d = s \times p - 1 \qquad \text{(3)}
$$

- $s$：Software Pipeline Stages。（指由软件（编译器或程序员）显式构建的、将任务拆分成多个阶段，并让不同阶段在时间上重叠执行的技术）
- $p$：每个 SM 同时驻留的 Tile Block 数量。

##### 3、稳态资源累加

$$
T_{\mathrm{steady}}(\sigma) = \max_r \sum_{o \in \sigma} u_r(o) \qquad \text{(4)}
$$

##### 4、DAG（有向无环图）拓扑顺序搜索

$$
T_{\mathrm{steady}} = \min_{\sigma \in \mathrm{Topo}(D)} T_{\mathrm{steady}}(\sigma) \qquad \text{(5)}
$$

（未完待续，下一次从3.5节开始读）
