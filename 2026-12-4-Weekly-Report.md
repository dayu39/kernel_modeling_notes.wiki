##### TileSight



roofline模型：计算能力，内存带宽

swizzle 数据或地址重排



建立硬件资源向量

$$
\begin{aligned}
\mathbf{u}(o) = \bigl\langle &t_{\mathrm{TC}}, t_{\mathrm{CUDA}}, t_{\mathrm{SFU}}, t_{\mathrm{TMEM}},\\
                            &t_{\mathrm{SMEM}}, t_{\mathrm{L1.5}}, t_{\mathrm{L2}}, t_{\mathrm{DDR}}, t_{\mathrm{Net}} \bigr\rangle
\end{aligned}
\quad \text{(1)}
$$

$o$ 表示一个 Tile Action（也是最小建模单元）。

| 资源 | 含义                  | 典型操作                       |
| ---- | --------------------- | ------------------------------ |
| TC   | Tensor Core           | 矩阵乘加                       |
| CUDA | CUDA Core             | 加减乘除、归约                 |
| SFU  | Special Function Unit | Exp 等特殊函数                 |
| TMEM | Tensor Memory         | Blackwell 架构中的专用片上存储 |
| SMEM | Shared Memory         | 片上数据搬运和共享             |
| L1.5 | 中间缓存层/LRC        | 部分架构的局部缓存访问         |
| L2   | 二级缓存              | 跨 SM 数据复用                 |
| DDR  | 设备外部显存层        | HBM/GDDR 数据传输              |
| Net  | 网络互联              | GPU 间数据通信                 |



tile之间不可忽视的：

1、有向无环图DAG->合法执行顺序

2、两个action没有数据依赖且硬件资源允许，就可能重叠执行

3、tile excution order，比如cache能否复用也会改变性能



流水线建模

$$
\begin{aligned}
T &= T_{\mathrm{pro}} + \max(N-d, 0) \cdot T_{\mathrm{steady}} \\
  &\quad {}+ T_{\mathrm{epi}} \quad \text{(2)}
\end{aligned}
$$

rologue 是启动阶段。最开始还没有数据可以计算，需要先进行数据搬运

Steady State 是稳态阶段。计算第 $i$ 个 Tile 的同时，搬运后续 Tile 的数据

Epilogue 是排空阶段。不再继续产生新的 Load，只完成剩余的计算、后处理和 Store

其中 $d$ 为有效流水线深度，计算式为 $d = s \times p - 1$。

- $s$：Software Pipeline Stages。
- $p$：每个 SM 同时驻留的 Tile Block 数量。

$$
T_{\mathrm{steady}}(\sigma) = \max_r \sum_{o \in \sigma} u_r(o) \quad \text{(4)}
$$

$$
T_{\mathrm{steady}} = \min_{\sigma \in \mathrm{Topo}(D)} T_{\mathrm{steady}}(\sigma) \quad \text{(5)}
$$

其中：

- $D$：Tile Action DAG。
- $\mathrm{Topo}(D)$：所有满足 DAG 数据依赖的拓扑顺序。
- $\sigma$：其中一种合法执行顺序。

对于tail wave，重新计算流水线时间和带宽分配。因为在SM里可以给block提供更多L2和显存带宽份额。



Cache性能建模

要算 cache 命中率、有效带宽、延迟隐藏，模型至少需要知道：

1. 访问序列：谁先访问什么，后访问什么；
2. 复用关系：后一次访问的数据，是不是前一次已经搬进 cache 的那块；
3. 复用距离和工作集：隔了多远、中间压了多少数据；
4. cache 容量和替换策略。

TileSight 直接以整个 Tile 为单位跟踪复用关系，给每个数据块编个号，把它当成一个整体，放在一个哈希表里查它在不在。



多卡建模

对应 $t_{\mathrm{Net}}$ 维



##### Uni3Sim

不仅考虑 Tile 级执行，还进一步关注访存请求、有限硬件队列、访存延迟、异构芯片架构，以及性能模型的参数证据。

划分性能建模为work demand和hardware service

![Uni3Sim 的 Work Demand、Hardware Service 和求解流程](20261204/figures/uni3sim-work-demand-hardware-service.png)

将输入分为三类

| 建模输入           | 具体内容                                                     |
| ------------------ | ------------------------------------------------------------ |
| Operator Semantics | Shape、Dtype、Layout、实际序列长度、路由信息                 |
| Launch Semantics   | Algorithm、Tile、Grid、Block、Split-K、Workspace、Worker Mapping |
| Hardware Semantics | 计算单元、频率、吞吐、存储层次、请求容量、并发机制           |

TileSight 对存储系统的分析重点是 Tile Reuse Distance、Cache Hit Rate 和各级存储资源的带宽。

Uni³Sim 的 Kernel 文档进一步描述了：

- 逻辑访存与物理访存事务。
- 访存请求的生命周期。
- Source Slot 与局部队列容量。
- Memory Level Parallelism（MLP）。
- Bandwidth-Delay Product（BDP）。
- 请求到达率与排队延迟。
- 共享读写资源竞争。

这些机制使模型能够尝试解释：为什么实际算子即使没有达到显存峰值带宽，也可能已经遇到了访存瓶颈。





##### 周会

昇腾进展：

前端和后端

在cuda和寒武纪做算子实践

1、建立一个benchmark：

​	收集cuda和寒武纪的开源算子，在相应服务器跑起来算子并且记录算子的运行时间

从比较容易预测的算子到比较复杂的算子（涉及硬件感知等）

2、尝试复现建模，选简单的例子尝试时间建模。

抓住核心观点进行讲解：

指出了什么样的固有问题，哪些创新点解决了这些问题，对比。（要有读论文抓住的几个套路）

收集 归一化unrm，oftmax
