# CMIP Future Projection

用于 CMIP6/CMIP5 未来情景分析的可复用 skill 与 Python 工具。通过一份 YAML 配置，完成原始数据质量检查、季节或区域指数、可选偏差订正、多模式汇总、结果图表、日尺度极值分析，以及独立的事件频率订正。v1.4.0 新增按空间块调度的逐日全网格偏差订正，可控制内存与并发读取，并从已校验的块继续计算。

*A reusable skill and configuration-driven Python workflow for CMIP projections, regional indices, explicit bias adjustment, ensemble summaries, and optional daily extremes and generic daily event-frequency correction.*

默认不进行偏差订正，也不自动将年度均值送入 GEV 拟合。先明确输入与研究问题，再选择需要的计算分支。这里的“通用”指可配置、可检查、可扩展；不同变量和事件仍需要相应的科学定义。

## 内容

| 位置 | 用途 |
|---|---|
| [cmip-future-projection/SKILL.md](cmip-future-projection/SKILL.md) | AI 助手的任务入口、工作流程与能力边界 |
| [scripts/run.py](cmip-future-projection/scripts/run.py) | 命令行入口 |
| [scripts/cmipkit/](cmip-future-projection/scripts/cmipkit/) | 数据读取、指数、订正、集合、极值、绘图与流程代码 |
| [templates/](cmip-future-projection/templates/) | 七类可修改的分析配置 |
| [references/](cmip-future-projection/references/) | 方法、配置、变量配方、绘图及排错说明 |
| [tests/](cmip-future-projection/tests/) | 合成数据和数值回归检查 |
| [agents/openai.yaml](cmip-future-projection/agents/openai.yaml) | 支持该格式的助手界面元数据 |

整个 `cmip-future-projection/` 目录构成 skill；命令行工具也可以独立使用。接入支持本地 skill 的助手时，按该助手的配置方式加载这个完整目录，并保留相对资源路径。不要只复制 SKILL.md 而丢掉脚本与模板。

## 安装依赖

建议使用独立的 Python 3.11 或 3.12 环境。这两个版本也是仓库 CI 的目标环境。

~~~bash
python -m venv .venv
~~~

Linux/macOS 激活：

~~~bash
source .venv/bin/activate
~~~

Windows PowerShell 激活：

~~~powershell
.venv\Scripts\Activate.ps1
~~~

然后在仓库根目录执行：

~~~bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python cmip-future-projection/scripts/run.py doctor
~~~

核心依赖支持 NetCDF、非标准日历、CSV/NPZ、统计和普通绘图。仅在需要时安装可选依赖：

~~~bash
python -m pip install -r requirements-optional.txt
~~~

Cartopy 用于地图背景；GRIB 需要 cfgrib 和可用的 ecCodes；Dask 供适用的数据处理扩展使用。安装 Dask 不会自动把当前全部计算变成惰性或分布式计算。Cartopy 的海岸线数据也可能需要事先准备；离线环境应使用已缓存的数据或清楚标注的普通经纬度图。

requirements 文件给出兼容范围，并非精确锁定的环境。正式研究应另行记录实际安装版本、数据版本和运行配置。

## 快速开始

在仓库根目录创建一个独立分析目录：

~~~bash
python cmip-future-projection/scripts/run.py init myrun --template grid
~~~

修改生成的 `myrun/config.yaml`，至少核实路径、变量名、单位、频率、区域和时间段。模板中的示例数据并不随仓库提供；模板通过结构校验不代表这些文件存在。

~~~bash
python cmip-future-projection/scripts/run.py validate myrun/config.yaml
python cmip-future-projection/scripts/run.py validate myrun/config.yaml --check-inputs
python cmip-future-projection/scripts/run.py run myrun/config.yaml --dry-run
python cmip-future-projection/scripts/run.py run myrun/config.yaml
~~~

`validate` 先检查配置；`--check-inputs` 检查所有选中文件的元数据、时间轴和请求时段覆盖。`run --dry-run` 执行配置要求的质量预检，不计算正式预估。报告会区分元数据检查与完整数值扫描，列出缺段及其他警告。

**相对数据和输出路径以配置文件所在目录为基准。** 例如，`myrun/config.yaml` 内的 `data/models` 指向 `myrun/data/models`，与启动命令时的工作目录无关。路径支持 `~` 和环境变量，文件模式支持 `{model}`、`{experiment}`、`{member}` 等占位符。

## 选择模板

| `--template` | 适合的任务 | 关键定义 |
|---|---|---|
| `grid` | 月尺度区域温度、情景时间序列与空间变化 | 日历月长加权的季节平均；模板显式采用均值订正 |
| `series` | 已计算好的年度指数 CSV/NPZ | 保留上游指数定义，不重建格点；默认无订正和 GEV |
| `precip` | 月尺度降水与 QDM | 输出季节平均率 mm/day；不是把月平均率相加后当总量 |
| `regional-extremes` | 区域日序列的季节或年度块最大值 | 先每天做空间平均，再取季节最大值并拟合 GEV |
| `daily` | 日尺度 POT/GPD 极值 | 固定历史参考阈值、按真实日期去簇、按有效观测时长估计事件率 |
| `events` | 通用日尺度阈值事件频率订正 | 可配置阈值、持续时间、间隔与季节；订正未来期望事件数，不修改原始序列 |
| `daily-grid` | 逐日全网格 NetCDF 偏差订正 | 以模式×空间块并行；按月或全期拟合；QDM 保留各组完整未来样本 |

这些是起点，不是必须照用的区域、模式、情景和校正方法。默认配置的 `correction.method` 为 `none`，模板则可能为对应示例明确选择 `mean` 或 QDM。修改方法前，请阅读 [方法说明](cmip-future-projection/references/methods.md)。

已有结果只需要重绘时，可以使用明确的绘图适配脚本。CLI 的 `--stages` 会补齐所需上游计算，但不是从所有已保存结果恢复任意计算阶段的完整断点续跑系统。

## 原始 CMIP 数据质量检查（v1.2.0）

首次接入一批原始数据，先运行分块数值检查并保存报告：

~~~bash
python cmip-future-projection/scripts/run.py validate myrun/config.yaml --check-data --report-json myrun/input-quality.json
~~~

该命令检查配置选中的时间、层次与区域，不启动预估。报告列出问题文件、时间缺段、重叠记录、单位/日历/成员/网格冲突，以及 NaN、无穷值、全空时次和数值范围。普通 `--check-inputs` 只检查元数据和坐标，不声称已扫描全部数值。

正式运行可在 YAML 中设置：

~~~yaml
quality:
  scan: full
  coverage: error
  require_units: true
  max_missing_fraction: null
  valid_min: null
  valid_max: null
  chunk_size: 32
  max_chunk_values: 2000000
runtime:
  max_input_values: 30000000
~~~

默认 `scan: headers`、`coverage: warn`、`require_units: false`，以兼容已有资料；有明确的缺测率或值域阈值时，正式运行自动启用完整数值扫描。值域按配置转换后、时间聚合前的单位解释。缺测比例分母包含所选时空中的静态掩膜和重复文件记录，不能把适用于温度的阈值直接套给海洋变量。

读取器先裁剪再加载，并逐季节年处理年度分析；日尺度读取在加载前检查累计数组规模。`max_input_values` 是数组值数量保护，不是精确内存上限。损坏或失配的缓存会重建，NetCDF、NPZ 和运行状态采用临时文件完成后原子替换，避免把未写完的文件当作成品。

正常分析写入 `quality_report.json`；`manifest.json` 和 `report.md` 记录检查级别。若预检失败，需要留存报告时使用 `--report-json PATH`，命令以非零状态退出。原始数据不会被修改，缺测和异常不会被自动填补或裁剪。完整操作与边界见[原始数据质量检查](cmip-future-projection/references/quality-control.md)。

## 多模式多核并行（v1.3.0）

先更新依赖，再指定同时处理的模式数：

~~~bash
python -m pip install -r requirements.txt
python cmip-future-projection/scripts/run.py run myrun/config.yaml --workers 8 --worker-threads 1
~~~

也可以写入配置；命令行选项优先于配置中的相应值：

~~~yaml
runtime:
  workers: 8
  worker_threads: 1
~~~

`workers` 默认为 `1`，保持串行运行；实际并发进程数不超过发现的模式数。常规网格/年度序列订正、日尺度区域极值和事件频率分析都按模式分配独立进程，同一模式的历史资料、全部情景和 QDM 应用时间窗保持完整。质量检查、参考资料准备、集合汇总、绘图与最终报告仍由主进程完成。

子进程使用 `spawn` 启动，分别记录日志，主进程按原模式顺序汇总结果。`worker_threads` 限制子进程中受支持的 BLAS/OpenMP 数值库线程，需要 `threadpoolctl`；它不是整个进程所有线程的系统硬上限。运行清单记录请求/实际进程数、工作进程 PID 和任务耗时，方便确认执行方式。

先用代表性数据比较 1、4、8 个进程的总耗时与内存，再增加并发。每个进程持有自己的参考数据与计算数组；`runtime.max_input_values` 仍是单次数组规模保护，并非所有进程共享的总内存预算。多个进程读取同一块磁盘会竞争带宽，小任务也可能因启动开销变慢。该按模式分支使用 CPU；逐日全网格任务使用下一节的 `daily_grid` 分支和资源预算。

使用 Python API 时，启动代码需要放在 `if __name__ == "__main__":` 中；Notebook 中建议调用 CLI。详细范围、故障处理与验证方式见[多核并行说明](cmip-future-projection/references/parallel.md)。

本版同时修复了未安装 Cartopy 时普通经纬度地图可能显示为空白的问题，并增加实际渲染回归检查。

## 逐日全网格分块订正（v1.4.0）

~~~bash
python cmip-future-projection/scripts/run.py init mydailygrid --template daily-grid
python cmip-future-projection/scripts/run.py validate mydailygrid/config.yaml --check-inputs
python cmip-future-projection/scripts/run.py run mydailygrid/config.yaml --dry-run
python cmip-future-projection/scripts/run.py run mydailygrid/config.yaml --stages daily_grid
~~~

启用 `daily_grid` 后，专用流程读取一维经纬度坐标的逐日 NetCDF，直接输出每个模式、历史期与情景的 `time × latitude × longitude` 订正场。它不先进行年度聚合或区域平均。每个任务持有一个模式的一个空间块及该块的完整统计样本；进程数可超过模式数，并发读取由独立的 I/O 信号量限制。

~~~yaml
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
  workers: 16
  worker_threads: 1
~~~

上面是可修改的资源设置，不是对任意网格的速度或内存保证。`--dry-run` 给出块数、任务数、单 worker 估算、总内存预算限制后的进程数及磁盘需求。`time_chunk` 只控制读取、写入分块；QDM 始终使用整个配置未来时段中对应月份的样本估计分位位置，不按时间块重新拟合。`grouping: all` 则将所选月份合并为一个统计组。

数值方法沿用 `correction` 的 `none`、`mean`、`mean_std`、QM、QDM 及 `delta_change` 别名。每个 worker 写自己的块文件和校验记录，主进程逐块组装最终 NetCDF，再以原子替换发布；进程间不传递整个日场，也不并发修改同一个 NetCDF。重跑时核对输入路径、大小、修改时间、科学配置、代码、数值依赖版本与块文件哈希；改变输入、科学定义或数值环境会重算，损坏或缺少完成记录的块会重建。原始输入保持不变。

这是单变量边际分布订正；不会新建湿日发生率、空间相关结构、湿干持续性或多变量一致性算法。QM 尾部行为和 QDM 零分母策略沿用现有科学核心。新分块读取器只接受 NetCDF；GRIB 应先转换，避免后端解码完整消息破坏分块内存约束。曲线/旋转网格、守恒重网格、MPI 集群和 GPU 不在此版本的计算架构内。

输出位于 `daily_grid/`，包括 `corrected/`、`parameters/`、可复用的 `tiles/`、`plan.json` 和带状态及哈希的 `manifest.json`。完整配置、失效恢复、科学限制和可复现的小型 1/2/4 worker 基准见[逐日全网格方法与运行说明](cmip-future-projection/references/daily-grid.md)。160 核机器应先运行自己的代表性子集并测量存储吞吐与 RSS，不能用小型合成实验外推生产速度。

早期独立候选包的 `grid-daily validate/run/assemble` 命令与配置不是本版接口。使用过该候选包时，请从 `init --template daily-grid` 创建正式配置，并参照[候选版迁移说明](cmip-future-projection/references/daily-grid.md#8-从早期独立候选包迁移)迁移科学设置；最终 NetCDF 已由主流程自动组装。

## 通用事件频率订正（v1.3.1）

新模板可直接生成事件频率分析配置：

~~~bash
python cmip-future-projection/scripts/run.py init myevents --template events
python cmip-future-projection/scripts/run.py validate myevents/config.yaml --check-inputs
python cmip-future-projection/scripts/run.py run myevents/config.yaml --workers 4 --worker-threads 1
~~~

事件定义由用户显式给出：区域日序列、比较方向、绝对阈值或观测基准期分位数、季节、最短持续时间，以及允许连接的有限非事件日数。缺测值或缺失日期始终打断事件；跨年季节按结束年份归属。观测基准期的阈值固定应用于参考、模式历史期和未来期。

每个模式单独计算历史发生率，并拟合：

~~~text
lambda_obs   = N_obs / E_obs
lambda_model = N_model / E_model
R_model      = lambda_obs / lambda_model

future_expected_count =
    future_raw_count / future_exposure_fraction * R_model
~~~

其中 E 是有效季节暴露量（以完整季节为单位）。低于 events.min_coverage 的季节记为缺测，不当作零事件。历史观测或模式事件数不足 events.min_events 时，默认报错而不使用任意平滑值。可选 events.correction.max_factor 限制极端比值；报告同时保留未截断和实际应用的系数。

**这是一种只订正频率的统计输出：**未来结果是完整季节等效的频率订正期望事件数，可以是非整数；它不是新的整数事件清单。程序保留检测到的原始事件日期和强度，不会生成虚构事件、不改变每日值，也不把订正后的期望数量冒充实际发生的事件。默认仍使用 95% 条件 Poisson rate-ratio 区间，可显式改为按季节年重采样的分块自助法：

~~~yaml
events:
  correction:
    ci_method: season_block_bootstrap
    confidence: 0.95
    bootstrap:
      n_resamples: 2000
      block_length: 1
      seed: 20261207
      resampling: independent
      min_seasons: 5
~~~

`block_length: 1` 将整季的计数和有效暴露量一起抽取；大于 1 时使用连续多季节年的圆环块，要求有效年份连续并至少能容纳两个完整块。自由运行 CMIP 的默认选择是 `independent`；只有确有观测配对意义且有效年份完全匹配时才使用 `paired`。种子按模式名称稳定派生，串行与多核结果一致。

重采样不能凭空增加信息：所有季节计数相同可能产生零宽区间；稀疏模型计数可能产生无穷上界。两者都有显式诊断；增加 `n_resamples` 不能消除这些问题。区间对应未截断历史率比，保持阈值固定，不包含参考分位数阈值拟合误差，也不是未来事件数预测区间。方法假设、适用条件与实测覆盖率见[方法文档](cmip-future-projection/references/event-frequency.md)和[Monte Carlo 检验](cmip-future-projection/references/event-ci-validation.md)。

本版的通用接口首先支持**单变量、单个区域日序列的阈值事件**，例如高温日过程、强降水日过程或低温过程。多变量复合事件、空间格点逐格点事件目录、小时尺度事件、事件形态合成和向日序列插入/删除事件尚未实现，不能将本功能描述为这些能力。

主要产物位于 events/：

- frequency_factors.csv：逐模式历史观测/模式发生率、订正系数、所选区间、随机种子及诊断。
- future_event_counts.csv：逐模式、情景、季节年的原始事件数、暴露比例和频率订正期望数。
- observed_event_counts.csv：观测基准期逐季节年计数与覆盖率。
- event_catalog.csv：观测、模式历史及未来期的原始事件目录。
- summary.json：事件定义、阈值和运行摘要。

详细定义、适用范围与统计假设见[事件频率订正方法](cmip-future-projection/references/event-frequency.md)。

## 空间配置预检与经度约定（v1.3.2）

空间配置现在会在读取大数组和启动多模式计算前进行几何预检。程序将
`index.region` 与 `data.reference.bbox`、`data.models.bbox` 以及配置的目标
`grid.lat/grid.lon` 分开比较，避免“文件存在但目标区域根本不在数据覆盖范围内”
的配置继续运行。完全没有空间重叠始终是错误；只有部分重叠时，行为由
`quality.coverage` 决定：`warn` 报告并继续使用交集，`error` 直接停止。

经度比较会先统一到目标网格的约定。`grid.lon_360: true` 表示使用
`0--360`，`false` 表示使用 `-180--180`；区域和数据可以使用不同的等价表示，
例如 `-100` 与 `260` 会被识别为同一经度。跨日期变更线的区域用环状区间处理，
不会因为西界数值大于东界而被误判为空区域。经度范围不应只凭数值大小判断，必须
结合 `grid.lon_360` 和是否跨变更线来解释。

推荐在正式运行前显式设置数据范围、目标网格和区域，并执行：

~~~bash
python cmip-future-projection/scripts/run.py validate myrun/config.yaml --check-inputs
python cmip-future-projection/scripts/run.py run myrun/config.yaml --dry-run
~~~

例如东经 120--122 度的区域应在 `0--360` 约定下写成 `[120, 122]`；不能把
同一研究区写成与 `80--140` 数据范围完全不相交的 `[-100, -125]`。如果确实
研究跨越日期变更线，应按文档中的环状区间规则配置，而不是为了通过检查随意改成
一个不跨界的矩形。

这项预检只验证空间覆盖和坐标解释，不会进行守恒重网格、地形降尺度、缺测填补或
自动裁剪异常值。曲线/旋转网格、非结构网格和需要守恒面积权重的数据仍需经过单独
验证的适配器。

## 输入与能力范围

| 输入或需求 | 当前支持方式 |
|---|---|
| 一维经纬度坐标的规则格点 NetCDF | 原生格点流程；按配置选变量、层次、区域与季节 |
| 兼容的规则格点 GRIB | 使用 cfgrib/ecCodes；先确认消息分组、单位和时间语义 |
| 年度 CSV 或 NPZ | 原生 series 流程；CSV 每年一行，NPZ 含 years/values |
| 每日格点区域极值 | daily 分支；只支持单成员策略，并保持历史—情景成员一致 |
| 逐日全网格 NetCDF 订正 | daily_grid 专用分支；模式×空间块调度、资源预算、断点重算与逐日场输出 |
| 日尺度阈值事件频率 | events 分支；区域日序列、历史率比校准、未来期望事件数 |
| WorldClim GeoTIFF、曲线或旋转网格、非结构网格 | 需要经验证的输入适配或预处理 |
| 每日站点 CSV、热浪/寒潮持续时间的多变量定义、复合事件 | 需要额外的数据适配或事件算法 |
| ESGF 下载、守恒重网格、统计降尺度、非平稳极值 | 不作为当前 CLI 已实现的自动功能 |

十二个月的多年气候态不能被当作逐年或逐日样本。插值到更细网格也不会自动获得更细尺度的气候信息。日尺度 anomaly 尚未实现，配置会明确拒绝该选项；series 的异常、标准化和去趋势应在上游采用固定历史参数处理。

## 结果与复现

结果写入配置的 `project.outdir`，按启用的阶段产生：

- `config.resolved.yaml`：解析后的实际配置。
- `manifest.json`：输入、模型/成员、阶段状态、失败记录和产物信息。
- `quality_report.json`：本次输入的检查范围、逐文件发现和质量摘要。
- `report.md` 与 `tables/`：结果说明和数值表格。
- `corrected/`、`params/`、`series/`、`ensemble/`、`extremes/`：对应计算产物。
- `daily_grid/`：专用逐日全网格流程的计划、校验记录、块文件、参数与订正场。
- `figures/` 和 `logs/`：图件和日志。

manifest 区分预检发现的 `preflight_inputs` 与实际消费的 `actual_inputs`，也区分本次生成/更新的产物和本次没有生成的旧文件。不要仅凭目录中某张图片存在，就声称本次运行生成了它。

默认启用严格配置和处理检查，避免未知参数或模型错误被静默忽略。常规工作流更改科学配置后，建议使用新的输出目录；若明确使用 `--overwrite`，程序会把原运行目录移到带 `.previous-<时间戳>` 后缀的位置，再建立新的运行目录。`daily_grid` 有专用块指纹与恢复逻辑；同一目录重跑会重新验证并重算失效产物，只有完成状态的清单可作为本次成功结果。

可用 `periods.validation: [起年, 止年]` 指定年度历史诊断的评估窗口。它筛选参考与模式共同存在的年度样本，不自动下载额外数据，也不自动构成独立验证；若与校准窗口重叠，会给出提示。正式比较仍需判断样本独立性与科学问题是否匹配。

## 方法上的重要约定

- 月平均量按各自日历的月份长度加权；缺失时间与不完整季节受到显式检查。`sum` 不会自动把率积分为总量。
- 均值与方差订正会改变变化幅度；QDM 保留的是设计中的分位数变化，并不保证时间趋势完全不变。当前 QDM 使用整个配置未来窗口估计未来 CDF。
- 不自动将季节均温、季节总量或任意年度指数解释为块最大值。年度 GEV 需要显式启用并说明样本类型。
- SciPy 的 GEV 形状参数采用 `c = −ξ`；GPD 则采用 `c = ξ`。同样本拟合后的普通 KS p 值仅为未校准诊断，不作为“全部拟合必须通过”的验收门槛。
- 模型间分位区间表示模型离散度，不是置信区间或校准后的概率。成员平均会抑制变率，不能作为极值分析的默认处理。
- 所有当前极值拟合均为平稳模型。百年变化中的固定窗口拟合需要明确解释，不自动代表每一个未来年份的风险。

完整公式、边界条件和来源见 [方法说明](cmip-future-projection/references/methods.md) 与 [方法来源](cmip-future-projection/references/sources.md)。

## 本地检查与 CI

在仓库根目录执行：

~~~bash
python cmip-future-projection/tests/test_methods.py
python cmip-future-projection/tests/test_io_contracts.py
python cmip-future-projection/tests/test_raw_io.py
python cmip-future-projection/tests/test_quality.py
python cmip-future-projection/tests/test_quality_workflow.py
python cmip-future-projection/tests/test_spatial_preflight.py
python cmip-future-projection/tests/test_statistical_contracts.py
python cmip-future-projection/tests/test_workflow.py
python cmip-future-projection/tests/test_parallel.py
python cmip-future-projection/tests/test_daily.py
python cmip-future-projection/tests/test_grid_daily_io.py
python cmip-future-projection/tests/test_grid_daily.py
python cmip-future-projection/tests/test_daily_grid_integration.py
python cmip-future-projection/tests/test_events.py
python cmip-future-projection/tests/test_event_ci.py
python cmip-future-projection/tests/test_event_ci_pipeline.py
python cmip-future-projection/tests/test_event_ci_simulation.py
python cmip-future-projection/scripts/run.py selftest
~~~

GitHub Actions 配置对 Python 3.11 和 3.12 运行同样的检查，只使用合成数据，不需要用户服务器目录或研究数据。首次远端运行成功前，不将 CI 配置本身描述为“已通过 CI”。

这些检查覆盖已知的数据处理、统计计算和流程回归问题，**不替代真实数据验证、方法适用性判断、独立验证期评估或论文结论审查**。本仓库不附带无法复现其输入来源的旧项目结果图。

## 进一步阅读

- [操作流程](cmip-future-projection/references/workflow.md)
- [配置参考](cmip-future-projection/references/config-reference.md)
- [多核并行](cmip-future-projection/references/parallel.md)
- [逐日全网格订正](cmip-future-projection/references/daily-grid.md)
- [变量与数据配方](cmip-future-projection/references/variables.md)
- [绘图说明](cmip-future-projection/references/plotting.md)
- [故障排查](cmip-future-projection/references/troubleshooting.md)
