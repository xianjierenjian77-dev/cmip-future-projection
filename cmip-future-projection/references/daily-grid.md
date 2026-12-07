# v1.4：逐日全网格分块订正

`daily_grid` 是独立的逐日网格工作流。它在参考网格或显式指定的目标网格上，对每个格点拟合和应用现有订正方法，输出历史期和各情景的逐日 `time × latitude × longitude` NetCDF 场。任务按“模式 × 空间块”调度，因此只有几个模式时也能使用更多计算进程；完整时间样本只在当前空间块中驻留。

本节说明 v1.4.0 的实现边界、科学口径、资源估算和已实际执行的合成验证。它不改变原有月度/年度、区域逐日极值或事件频率工作流的默认行为。事件频率系数及其季节年自助法区间仍见 [事件频率方法](event-frequency.md) 和 [区间数值验证](event-ci-validation.md)。

## 1. 开始一次运行

在仓库根目录执行：

```bash
python cmip-future-projection/scripts/run.py init mydailygrid --template daily-grid
```

编辑生成的 `mydailygrid/config.yaml`，填写本地参考资料、模式文件、变量、单位变换及时间范围。然后依次检查配置、文件头和资源计划：

```bash
python cmip-future-projection/scripts/run.py validate mydailygrid/config.yaml --check-inputs
python cmip-future-projection/scripts/run.py run mydailygrid/config.yaml --dry-run
python cmip-future-projection/scripts/run.py run mydailygrid/config.yaml --stages daily_grid
```

启用该模式后，默认 `run` 执行 `daily_grid,report`。它不会为了订正逐日场而先执行旧流程的 `prepare`、年度聚合或区域平均。只运行 `--stages daily_grid` 时，可直接检查 `daily_grid/manifest.json` 和其中列出的产物。

输入要求为有一维经纬度坐标的逐日 NetCDF，可以由多个文件覆盖一个时间窗口。新模式拒绝 GRIB：某些 GRIB 后端按完整消息解码，无法据小空间切片保证读取内存；请先离线转换为合适分块的 NetCDF。旧流程的 GRIB 支持不受影响。二维曲线网格、旋转网格、保守重网格、站点输入、MPI 和 GPU 不在此版本范围内。

如果 `grid.lat/lon` 为 `null`，使用参考场的经纬网格；也可显式给出目标坐标。不要求 `index.region`。`grid.method` 支持 `linear` 或 `nearest`，目标中心超出源场插值域时不做外推。`quality.coverage: error` 会阻止不完整空间覆盖；选择 `warn` 时须检查范围外的缺测格点。经度统一和全球周期接缝由读取层处理。

同一模式的历史期与情景使用一个明确成员，要求成员、原网格、日历和可用标识一致；支持 `member_combine: first`，不在此处把多个成员平均成一条日序列。观察资料与模式可使用不同日历，也不需要逐日期配对；校准比较的是各组的边际分布。

## 2. 配置与时间样本

新配置块可与现有 `data`、`periods`、`grid`、`correction` 和 `runtime` 配置共用：

```yaml
daily_grid:
  enabled: true
  months: ANN
  grouping: month
  tile_shape: [16, 16]
  time_chunk: 366
  memory_budget_mb: 8192
  io_workers: 8
  resume: true
  output_dtype: float32
  compression: 4
  min_samples: 30
  min_valid_fraction: 0.8
runtime:
  workers: 160
  worker_threads: 1
correction:
  method: quantile_delta_mapping
  multiplicative: false
  n_quantiles: 100
  apply_to: [historical, future]
```

这里的 `workers: 160` 是请求上限；`memory_budget_mb: 8192` 是独立的显式内存预算，并不意味着 8 GiB 足够运行 160 个进程。程序依据计划自动降低有效进程数，甚至在无法容纳一个块时直接拒绝。实际部署应填入作业真正获配的内存，留出操作系统与同机任务的空间，不能从 CPU 核数推算可用 RAM。

| 设置 | 含义及边界 |
|---|---|
| `months` | `ANN`、既有季节标签或月份列表；输出只包含这些月份的原有日期。 |
| `grouping: month` | 对所选每个日历月份分别拟合；参数 `group` 是 1–12 中选定的月份。 |
| `grouping: all` | 将所有所选月份合为一个样本；参数 `group=0`。 |
| `tile_shape` | 每个任务目标网格的纬向、经向格点数；边缘块自动缩小。改变它会改变检查点布局并使其失效。 |
| `time_chunk` | 原始场读取及输出切片的最大时间跨度。它不切分拟合样本或 QDM 排序窗口。 |
| `memory_budget_mb` | 总执行内存的规划预算，单位 MiB；是估算和调度约束，不是操作系统强制 RSS 上限。 |
| `io_workers` | 同时进入文件读取、块写入及哈希环节的 worker 数上限；有效值不超过计算进程数。 |
| `min_samples` | 每个格点、每组、参考与历史模式分别至少需要的有限样本数，整数且不小于 5。 |
| `min_valid_fraction` | 有限样本数/请求校准期内该日历的预期日数，两源分别达标；范围 0–1，0 可关闭比例门槛。 |
| `output_dtype` | 订正场存储为 `float32` 或 `float64`；统计计算仍使用双精度。超出 float32 范围时显式失败。 |
| `compression` | NetCDF 压缩级别 0–9，0 不压缩；压缩率与数据有关。 |
| `resume` | 启用检查点及最终产物校验复用。关闭后重新计算。 |

校准窗口优先使用 `correction.params_period`，未指定时使用 `periods.reference_climate`。历史输出窗口为 `periods.historical`，各情景输出窗口为 `periods.future`。对 DJF 等跨年季节采用结束年：标记为 2000 的 DJF 包含 1999 年 12 月和 2000 年 1–2 月。`standard`、`noleap` 和 `360_day` 保留各自日期和年长，不把 360 天模式强制转换到公历。[CF 时间与日历规范](https://cfconventions.org/Data/cf-conventions/cf-conventions-1.12/cf-conventions.html#time-coordinate) 是日期编码的依据。

覆盖比例的分母来自**请求的完整校准日历**，不会因输入漏掉整天而缩短。例如公历 2000–2001 年的 1 月应有 62 天；只存在 47 个日期时，即使这 47 天全部有限，覆盖率仍是 47/62。另一来源的 `noleap` 或 `360_day` 分母独立计算。参数文件同时保存 `n_obs/n_mod`、`expected_n_obs/expected_n_mod`、`valid_fraction_obs/valid_fraction_mod`、`sample_eligible` 与最终 `valid`，可以区分样本不足和订正传递函数不可用。

`correction.method: none` 保留输入有效值，不因校准不足新增掩膜；若显式配置物理上下界，仍按工作流的界限裁剪。`apply_to` 中未选择的历史期或未来期仍输出经过单位变换和目标网格插值的原值，且不应用订正或其界限。原始输入文件始终只读。缺测值不会被填补；需要订正而校准不合格的格点/月份输出缺测。

## 3. 科学口径与块无关性

每个空间块调用既有 `correction.fit` 和 `correction.apply`，支持 `none`、`mean`、`mean_std`、`quantile_mapping` 和 `quantile_delta_mapping`。新增模块主要改变读取、调度和输出方式；具体订正公式见 [方法说明](methods.md)。

空间分块可以保持结果一致，是因为现有这些方法在目标网格的每个格点独立估计边际分布。读取层先选目标点需要的源网格邻点，再载入有界时间切片，插值后才做逐格点订正。因此块边界不应改变目标点的插值支持或统计样本。回归测试使用独立的完整网格读取和插值，再直接调用现有订正函数作为参照，验证这一性质。

QDM 必须保留完整应用样本。例如未来窗口为 2015–2100、按月分组时，某格点 7 月的未来 CDF 由整个窗口的全部有效 7 月日值计算。`time_chunk: 30` 或 `366` 只是读取/写入设置，不能让每 30 天或每年重新估计 CDF。每个情景和历史期分别应用；未来窗口范围改变会影响 QDM 的排序和结果，需要重新拟合/应用。这个版本没有滑动未来窗口方法。QDM 的分位数变化保护动机来自 [Cannon、Sobie 与 Murdock（2015）](https://doi.org/10.1175/JCLI-D-14-00754.1)，并不等同于保证所有均值趋势、日序相关或极值统计量不变。

`multiplicative` 最好显式指定。新工作流的 `auto` 在规划时根据变量标签作一次统一判定：降水、雨雪、径流等适合非负比值的标签采用乘法，其余采用加法。它不会为判断符号而扫描完整全球场，也不会在不同空间块按局部最小值改变方法。选择乘法后校准和应用数据中出现负值会失败；温度模板明确使用 `false`。这与旧路径中依赖数据值的自动选择不能直接混为一谈，迁移时应检查变量物理意义和单位。

以下科学限制仍然存在：

- 单变量、逐格点边际订正没有新的空间 copula 或多变量约束，不保证跨格点、跨变量的联合结构。更细网格插值也不产生新的受观测约束的细尺度过程。
- 既有 QM 用离散分位表线性插值，表外使用端点值；不新增尾部分布外推。均值方差订正及 QM 可能改变未来变化幅度，应根据研究目的选择方法。
- 乘法 QDM 中历史分位近零而观测分位非零的格点/组不可定义，会标记为无效；两者都近零时采用既有中性比值规则。这里没有新增湿日频率、干湿日随机化或连续干旱时段订正算法。
- 本流程不为每日订正场生成不确定性区间。历史拟合接近观测属于校准诊断，不能代替独立验证期、真实数据质量审查或下游影响模型验证。

## 4. 执行架构与资源预算

```mermaid
flowchart TD
  A["只读文件头与资源计划"] --> B{"检查点有效？"}
  B -->|否| C["模式 × 空间块任务池"]
  C --> D["worker 私有 NetCDF 与完成记录"]
  D --> E["检查尺寸和 SHA256"]
  B -->|是| E
  E --> F["单协调器有界切片合并"]
  F --> G["原子发布产物与完成清单"]
```

一个任务拟合一个模式的一个空间块，随后依次应用该模式历史期和各情景。worker 不共享已打开的 NetCDF 句柄，不向同一个输出文件并发写入。进程池采用 `spawn`，动态派发任务，按完成顺序回收和补充工作；产物最终仍按模式与空间索引合并。独立 I/O 信号量约束同时访问文件的 worker，不把 `runtime.workers` 等同于磁盘可承受的并发读取数。

在 `Process.start()` 之前临时设置子进程的 BLAS/OpenMP 线程环境，避免新解释器导入 NumPy 时已经建立过多线程；启动后恢复父进程原来的环境。worker 内也用 `threadpoolctl` 限制本地线程池。这样 `worker_threads: 1` 作用于进程启动与运算阶段，而不是在库初始化之后才尝试补救。Python 的 `spawn` 会创建新解释器，因此存在启动和上下文复制开销，见 [官方进程文档](https://docs.python.org/3.11/library/multiprocessing.html#contexts-and-start-methods) 与 [threadpoolctl 文档](https://github.com/joblib/threadpoolctl)。

### 4.1 当前规划公式

以下为实现采用的预算公式，所有 MiB 均按 $2^{20}$ 字节换算。设单块格点数为 $C$，所选参考日数为 $T_o$，该模式历史日数为 $T_h$，历史及各情景中最长应用窗口日数为 $T_a$，分位点数为 $Q$，分组数为 $G$，`time_chunk` 为 $D$，`runtime.max_input_values` 为 $V$，总任务数为 $J$。

首先估算复制到每个进程的时间/文件索引：

$$
I = \left\lceil\frac{256\sum_s T_s + 4096F}{2^{20}}\right\rceil\quad\text{MiB},
$$

其中 $s$ 遍历参考及所有模式历史/情景来源，$F$ 是实际文件数。单模式的数组与 I/O 缓冲估算为：

$$
A = 8C(2T_o+3T_h+6T_a+4QG),\qquad
H = 24\min(V,4CD)\quad\text{字节}.
$$

worker 估算和协调器预留分别为：

$$
W = \max_{\text{模式}}\left[I+\left\lceil\frac{1.5A+H+192\cdot2^{20}}{2^{20}}\right\rceil\right],
\qquad
R=256+I+\left\lceil\frac{16384J}{2^{20}}\right\rceil.
$$

1.5 系数、192 MiB worker 基础预留与 256 MiB 协调器基础预留用于覆盖数组重叠、解释器、库和常见缓冲；每任务 16 KiB 纳入计划与完成记录开销。分位数预算使用至少 10 个点，以保持估算保守。给定预算 $B$，有效计算进程数是：

$$
P=\min\left(P_{\rm request},J,P_{\rm platform},\left\lfloor\frac{B-R}{W}\right\rfloor\right).
$$

若 $P<1$，规划失败且不创建计算产物。另检查 $C\max(T_o,T_a)\le V$，避免把 `time_chunk` 错当作完整统计数组的内存上限。缩小 `tile_shape` 会降低完整时间数组规模；减小 `time_chunk` 主要降低 I/O 缓冲。`runtime.max_input_values` 是每块/数组规模保护，不是全部进程共享的内存池。

Windows 上 $P_{\rm platform}=63$，用于遵守受支持 Python 3.11/3.12 的管道等待句柄上限；其他平台不施加这一限制。Linux 的 160-worker 请求仍按任务数与内存预算计算。发生平台降并发时保留请求值并明确警告；不会因平台上限变化改变科学指纹。

`plan.json` 给出 `requested_workers`、`effective_workers`、`platform_worker_limit`、`estimated_worker_mb`、`coordinator_reserve_mb`、`coordinate_inventory_estimate_mb` 和 `estimated_total_mb`，应先用 `--dry-run` 检查。该计划不运行气候变量值扫描；时间坐标及必要元数据仍需读取。

### 4.2 估算的实际边界

这些估算不能替代 RSS 测量或调度器的内存限制。NetCDF/HDF5 可能为被触及的完整磁盘 chunk 解压，原始文件的 chunk 布局、库版本、临时内存和操作系统缓存会改变实耗；worker 的 NetCDF chunk cache 设置为 4 MiB 也不等于所有原生分配都受硬上限控制。适合空间切片的输入分块可减少重复解压和读取放大，相关后端与压缩行为见 [xarray I/O 文档](https://docs.xarray.dev/en/stable/user-guide/io.html)。

建议在服务器的真实存储上固定一个代表性时间范围与多个空间块，先测 1、4、8 个 worker 的墙钟时间、RSS 和 I/O，再逐级增加。将 `worker_threads` 保持 1 作为初始配置，分别调节 `workers` 与 `io_workers`。160 核只是计算资源上限；任务数、内存、文件系统吞吐、压缩与调度尾部都会影响实际利用率。此版本没有该用户服务器的速度或吞吐承诺。

## 5. 输出、恢复和故障语义

| 路径（相对运行目录） | 内容 |
|---|---|
| `daily_grid/plan.json` | 资源与科学设置的公开计划，包含版本和任务指纹。 |
| `daily_grid/manifest.json` | 本次状态、输入文件元数据、完成/复用任务数、有效并行信息及最终产物绝对路径、尺寸、SHA256。 |
| `daily_grid/tiles/<task>/complete.json` | 单块完成记录；只有该块全部 NetCDF 已成功写完并记录哈希后才发布。 |
| `daily_grid/tiles/<task>/*.nc` | worker 私有参数、历史及情景块文件，供恢复和最终组装。 |
| `daily_grid/corrected/<model>__<experiment>.nc` | 历史或情景的完整逐日订正场，数据变量名为 `variable.name`。实际安全文件名及路径以清单为准。 |
| `daily_grid/parameters/<model>.nc` | 分组与逐格点校准参数、样本数、覆盖率和有效性标记。 |
| `daily_grid/task_timings.jsonl` | 本次实际计算任务的 PID、耗时；恢复复用的任务无需再次计时。 |
| `daily_grid/tile_diagnostics.jsonl` | 块级样本、传递函数有效性和产品有限值数的诊断。 |

输入指纹使用规范化绝对路径、文件大小和纳秒修改时间；同时包含科学配置、模式成员、块布局、输出精度/压缩、包版本及 `cmipkit/*.py` 内容摘要。公开计划与清单中的 `numerical_environment` 记录 Python 版本/实现以及 NumPy、SciPy、pandas、xarray、netCDF4、cftime、PyYAML 和 threadpoolctl 包版本，这些字段也参与指纹；升级依赖后旧块不再复用，避免新旧数值环境混用。这个签名没有完整鉴别编译器、BLAS 或底层二进制构建，正式研究仍应保存自己的环境记录。

**原始输入不做全文件 SHA256 扫描**，以免每次恢复都读取完整气候归档。若外部工具改动字节却刻意保持路径、大小和修改时间，指纹无法识别；应使用不可变输入、保留独立归档校验或显式关闭 `resume` 后重算。

更改数据、时间窗口、方法、分组、样本门槛、目标网格、块布局、精度/压缩或实现代码会使检查点失效。只调整计算 worker、每进程线程、I/O 并发、内存预算或 `time_chunk` 可以复用已有科学结果；复用文件会保留创建时的物理 chunk 布局。如需重新编码已有输出，请关闭恢复或使用新目录。

恢复时重新验证每个块记录的路径、尺寸和 SHA256；坏块、缺文件、无完成记录的块会重算。最终 NetCDF 也验证 SHA256，最终文件损坏而块仍正确时只重新合并。严格校验本身会读检查点和最终文件，恢复不是零 I/O 操作。保留块和最终产物常使稳态磁盘占用接近最终输出的两份，重建时还需临时文件；计划按未压缩输出与参数的约三份估计工作空间，实际压缩率取决于数据。

每次运行持有输出目录独占锁，阻止两个协调器同时修改同一工作目录。worker 先写私有临时文件，再原子替换；完整块记录最后发布。协调器逐块、逐有界 hyperslab 合并到 `.partial` 文件，关闭并同步后才原子替换最终文件。一次失败可能留下以前成功发布的完整文件及可复用块，但没有 `status: completed` 的本次清单就不能视为整个运行成功。不要通过“目录存在几个 `.nc`”判定成功。

块文件和合并文件都用可写句柄执行同步，以兼容 Windows 的 `fsync/_commit` 要求。同步失败会直接报错并清理临时文件，保留以前的完整目标文件；不会跳过同步或把未成功同步的文件替换为最终产物。回归同时覆盖这两种写入路径。

输入文件或 Python 实现若在执行中变化，运行会失败并要求在稳定来源下重启。异常后再次运行相同命令即可校验恢复。`resume: false` 强制计算；`--overwrite` 是整个运行目录的旧有替换机制，使用前应确认确实希望另起一次运行。

## 6. 回归验证与可复现实验

新增三个独立脚本可从仓库根目录运行：

```bash
python cmip-future-projection/tests/test_grid_daily_io.py
python cmip-future-projection/tests/test_grid_daily.py
python cmip-future-projection/tests/test_daily_grid_integration.py
```

端到端测试覆盖五种现有订正方法与整网格参照一致、monthly/all 分组、完整未来窗口 QDM、不同块尺寸与 I/O 时间切片、真实多个 worker PID、浮点输出与压缩、CF 日历和结束年 DJF、单位与缺测保留、文件 SHA 不变、缺日期计入覆盖率、先选插值邻点、预算降并发、低预算拒绝、检查点及最终文件损坏恢复、输入/配置/数值依赖版本更改失效、自定义历史试验名称和名称冲突、Windows 并发上限，以及写出异常后无部分最终文件发布。读取层和集成脚本还检查有界原始读取、周期经度、全缺测格点、零分母规则、配置/CLI、仅文件头预检、空间覆盖和独立 Pipeline 路径。

2026-12-07 的最终源码冻结后，本地三个脚本分别通过 14、12、13 项测试；完整回归的 18 组任务也全部通过，显式 unittest 报告累计 254 项，另有按输出判定的脚本与 selftest。GitHub Actions 已把这三个脚本加入 Linux Python 3.11/3.12 与 Windows Python 3.12 门禁，并保留旧方法、数据合同、空间预检、月/年度流程、逐日极值、事件频率及其区间检查。当前本地证据来自 Linux Python 3.12；CI 配置存在不等于相应远端平台已经实际通过。

### 6.1 小型 1/2/4-worker 合成基准

基准生成有明确 SYNTHETIC 标记的 NetCDF，不使用或修改用户研究数据。每个配置在独立协调器进程和输出目录运行，比较全部最终订正场、参数及坐标，检查原始文件前后 SHA256，记录墙钟时间、真实 worker PID 和采样进程树 RSS。运行命令：

```bash
python cmip-future-projection/scripts/benchmark_daily_grid.py \
  --output /path/to/new/benchmark \
  --workers 1 2 4 --years 3 --nlat 24 --nlon 32 --models 2 \
  --tile-shape 8 8 --time-chunk 90 \
  --memory-budget-mb 4096 --io-workers 4 --seed 1701
```

该实验使用两个模式、每模式一个成员与一个 `ssp585` 合成情景，参考/历史 2000–2002 年、未来 2030–2032 年；输入还包含前一年 12 月以支持季节边界测试，但 ANN 本轮只使用请求年份。目标网格 24×32、空间块 8×8，因此共 12 个空间块、24 个模式/块任务。算法为加法 QDM、按月分组、31 个分位点、`min_samples=30`、`min_valid_fraction=0.8`；输出 float32、压缩级别 4。合成场具有季节变化、空间梯度、随机扰动和未来年际位移，以避免“常数场一致”掩盖排序错误。

正式运行在 2026-12-07 最终源码冻结和团队回归作业全部结束后单独执行。环境为 Linux x86_64，系统报告 9 个逻辑 CPU；Python 3.12.16、NumPy 2.3.5、xarray 2026.9.0、netCDF4 1.7.5.1.post1、SciPy 1.17.0、cftime 1.6.6.1、threadpoolctl 3.6.0。调试阶段有回归作业争抢资源的 pilot 保留作调试记录，未用于下表。

| 请求/实际 worker | 墙钟时间（秒） | 本次串行时间/本次时间 | 采样进程树 RSS 峰值（MiB） | 计划总内存（MiB） | 最大数值差 |
|---|---:|---:|---:|---:|---:|
| 1 / 1 | 14.716 | 1.00 | 100.47 | 464 | 0 |
| 2 / 2 | 8.915 | 1.65 | 286.30 | 669 | 0 |
| 4 / 4 | 7.300 | 2.02 | 473.64 | 1,079 | 0 |

每组均完成 24 个任务，复用数为 0；两个并行配置分别记录到 2 和 4 个实际执行任务的子进程 PID。全部 6 个最终产物中的 32 个数值数据变量及坐标与串行参照相同，最大绝对差为 0，20 个生成输入文件的前后 SHA256 全部一致。这里要求数值一致，文件中的运行元数据可不同。采样 CPU 时间下界分别为 15.41、15.27、19.00 秒，体现进程启动及调度成本，不应把墙钟改善理解为总 CPU 工作量同比减少。

完整运行证据为 `benchmark/benchmark.json`（发布附件 `CMIP_v1.4.0_validation_evidence.zip`）（交付验证目录），其中记录全部 `cmipkit/*.py` 与基准脚本 SHA256、输入前后校验、配置和运行清单。关键实际执行文件的 SHA256 如下：

| 文件（相对 `scripts/`） | SHA256 |
|---|---|
| `benchmark_daily_grid.py` | `00cbcd8044464c3b108bc59e4dcee0b659ee6591029dc1816993354d1a9d8093` |
| `cmipkit/grid_daily.py` | `e9870f1f4bf4a53a7461d8d7e412b36b4912fc7b4f59b466d6b268e111bd7efc` |
| `cmipkit/grid_daily_io.py` | `6b572b11c150e785d6dedceffcb2f076da5f3a290d9dcff1d583f0d359c20f27` |
| `cmipkit/grid_daily_worker.py` | `15cbc90a56ea539f02d08518b62864be06a6a88745a0a55cf15e457ed6c16401` |
| `cmipkit/parallel.py` | `8250213e1799da57dd633ca8e0c7693c48c2e4b36a45da7753a964c5d5501800` |

测量只覆盖本机的小型合成场，不是 160 核生产归档的性能外推。每个并发数运行一次，含 Python 启动、输入检查、读写、计算和合并；依次运行可能让后续试验受益于操作系统文件缓存。RSS 每约 50 ms 从 Linux `/proc` 采样并求进程树之和，共享页可能重复计数、瞬时峰值可能漏采；CPU 秒为观测进程的采样下界。这些值说明本次确实执行并行及其资源尺度，不提供统计稳定的加速比或内存硬保证。

## 7. 实现与来源

实现入口为 [`grid_daily.py`](../scripts/cmipkit/grid_daily.py)、[`grid_daily_io.py`](../scripts/cmipkit/grid_daily_io.py)、[`grid_daily_worker.py`](../scripts/cmipkit/grid_daily_worker.py) 与 [`parallel.py`](../scripts/cmipkit/parallel.py)；独立参照测试见 [`test_grid_daily.py`](../tests/test_grid_daily.py)，可复现实验见 [`benchmark_daily_grid.py`](../scripts/benchmark_daily_grid.py)。本页的资源公式、恢复口径和边界对应这些版本化源码，不应当作其他软件包的普遍保证。

- Cannon, A. J., Sobie, S. R., & Murdock, T. Q. (2015). *Bias Correction of GCM Precipitation by Quantile Mapping: How Well Do Methods Preserve Changes in Quantiles and Extremes?* [DOI](https://doi.org/10.1175/JCLI-D-14-00754.1)；[作者机构公开全文](https://dspace.library.uvic.ca/bitstreams/f26cd737-49bb-42d4-b28d-f44987f6d161/download)。用于 QDM 的方法动机，不能代替本实现的特定尾部和零值规则说明。
- [CF Conventions 1.12](https://cfconventions.org/Data/cf-conventions/cf-conventions-1.12/cf-conventions.html)：日历、时间和坐标元数据。
- [Python 3.11 multiprocessing](https://docs.python.org/3.11/library/multiprocessing.html)：进程与 `spawn` 行为。
- [threadpoolctl 官方仓库](https://github.com/joblib/threadpoolctl)：本地 BLAS/OpenMP 线程池控制。
- [xarray I/O](https://docs.xarray.dev/en/stable/user-guide/io.html) 与 [open_dataset](https://docs.xarray.dev/en/stable/generated/xarray.open_dataset.html)：惰性读取、后端、NetCDF 编解码及压缩设置。先建立切片后才载入值是本实现选择的执行策略。

## 8. 从早期独立候选包迁移

早期 `cmip-v1.4.0-grid-daily-delivery.zip` 中的 `grid-daily validate/run/assemble` 是独立实验入口，使用另一套 YAML 和自行实现的订正函数。正式 v1.4.0 采用本页所述的统一配置、既有订正核心及自动合并流程；不要把两份包内的同名模块混装，也不要直接把实验配置传入正式 CLI。

从 `init mydailygrid --template daily-grid` 创建新配置，再逐项迁移：

| 实验性候选设置 | 正式 v1.4.0 对应设置 |
|---|---|
| `output_dir` | `project.outdir`；使用新的输出目录 |
| 顶层 `units` | `variable.units`，并核对源变量与显式 scale/offset |
| 顶层 `reference` / 模式列表 | `data.reference` / `data.models` 的路径、变量、成员和情景配置 |
| `calibration_years` | `correction.params_period` 或 `periods.reference_climate` |
| 各应用窗口 | `periods.historical` / `periods.future`；不同未来窗口使用不同配置与输出目录 |
| `adjustment.method` / `multiplicative` | `correction.method` / `correction.multiplicative` |
| `adjustment.group_by` / 样本门槛 | `daily_grid.grouping` / `min_samples` / `min_valid_fraction` |
| `runtime.tile_lat` / `tile_lon` | `daily_grid.tile_shape: [纬向格点数, 经向格点数]` |
| `runtime.memory_budget_mib` | `daily_grid.memory_budget_mb`；两者都按 MiB 解释 |
| 手动 `assemble`、输出变量 `corrected` | 主流程自动组装，输出变量使用 `variable.name` |

正式版参数文件的 `valid` 表示当前规则下传递函数可用，不证明校准变率或未来分布已得到充分约束。`min_samples`、`min_valid_fraction` 检查参考与模式的**校准样本**，不对每个未来应用组另加同样门槛；若 QDM 应用组只有一个有限值，沿用原核心的秩 0.5。未来样本严重缺测时，应先通过数据质检与研究定义拒绝该输入，不能把一个有限输出解释为已可靠估计未来 CDF。

正式版还保留既有近零及零方差约定：乘法 QDM 两侧历史分位都近零时采用中性比值；`mean_std` 的不可计算比例沿用核心回退规则。它不移植实验版的 `zero_tolerance` 或按这些情形新增整组无效标记。QM/QDM 使用 `correction.n_quantiles` 分位表，实验版则使用完整经验样本，因此两份实现不保证逐点相同。对这类边界敏感的研究应明确记录方法、分位点数和质量规则；详情见 [`correction.py`](../scripts/cmipkit/correction.py) 及[方法说明](methods.md)。

旧块与检查点不复用。先执行 `validate --check-inputs` 和 `run --dry-run`，再用小范围代表性数据完成对照后开展全域任务。
