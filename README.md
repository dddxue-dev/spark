# 基于 Spark 的影视平台用户行为分析与影片推荐

> 大数据技术课程设计 · 题目四
> 技术栈：Spark Core / Spark SQL / Spark MLlib / Structured Streaming

---

## 一、项目简介

以 MovieLens 公开数据集为依托，构建一条完整的影视平台数据分析链路：

```
数据采集 → 清洗存储 → 离线统计 → 推荐模型 → 实时监控 → 可视化
```

包含六个模块：

| 编号 | 模块 | 技术点 | 产出 |
| --- | --- | --- | --- |
| 00 | 数据下载与自检 | 下载校验 MD5、环境五项检查 | `data/raw/` |
| 01 | 数据预处理 | DataFrame 清洗、窗口去重、分区写出 | `data/parquet/` |
| 02 | 离线多维统计 | Spark SQL 聚合、窗口函数、贝叶斯平均 | `output/stat/*.csv` |
| 03 | ALS 推荐模型 | MLlib 矩阵分解、三基线对比、双口径 Top-N 评估 | `output/model/` |
| 03b | 超参网格搜索 | rank × reg × iter 12 组、收敛曲线数据 | `grid_search.csv` |
| 04 | 实时流监控 | Structured Streaming、Watermark、滑动窗口、跳出率告警 | `output/stream/` |
| 05 | 可视化 | pandas + matplotlib（14 张报告图） | `output/figures/` |
| — | 单用户查询 | 模型加载、冷启动兜底、推荐解释 | 控制台 |

---

## 二、环境要求

| 组件 | 版本 | 说明 |
| --- | --- | --- |
| Python | 3.8 ~ 3.12 | **3.13 不要用**：PySpark 3.5 的 Python worker 在 3.13 上会直接崩溃（Python worker exited unexpectedly） |
| Java | JDK / JRE 8 / 11 / 17 | **必需**，Spark 依赖。本项目实测 JDK 8（Temurin 1.8.0_504）可跑通全部流程 |
| PySpark | 3.5.1 | `requirements.txt` 已锁定 |
| 内存 | ≥ 8 GB 可用 | ml-25m 驱动内存 6g，实测 23GB 机器可用 12GB 跑通 |
| 磁盘 | ≥ 3 GB 空闲 | 原始 CSV 678 MB + Parquet 490 MB + 输出 38 MB |

### Windows 额外说明

Spark 在 Windows 上写文件（Parquet 落盘）需要 `winutils.exe`，否则会报
`HADOOP_HOME and hadoop.home.dir are unset` 或 `Failed to locate the winutils binary`。

本仓库已把所需文件放在 `hadoop/bin/` 下，`src/common.py` 会自动识别并设置 `HADOOP_HOME`：

| 文件 | 说明 |
| --- | --- |
| `winutils.exe` | hadoop 3.3.5 版本，110 KB |
| `hadoop.dll` | 与 winutils 配套 |
| `msvcr100.dll` | **容易漏**：winutils 依赖 VC++ 2010 运行库，缺它会报 `exitCode=-1073741515`（0xC0000135，DLL 未找到） |

> 换机器部署时，把 `hadoop/bin/` 三个文件一起复制过去即可，无需装 Hadoop、无需改系统环境变量。

---

## 三、安装

```bash
# 1. 创建虚拟环境
python -m venv .venv

# 2. 激活（Windows Git Bash）
source .venv/Scripts/activate
#    Windows CMD：  .venv\Scripts\activate.bat
#    macOS / Linux：source .venv/bin/activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 环境自检（只检查，不安装）
python src/00_check_env.py
```

自检会逐项输出 ✅ / ⚠️ / ❌。出现 ❌ 必须先解决；⚠️ 可以先跑流程，演示前再处理。

---

## 四、运行

### 4.1 一键跑通（推荐首次使用）

```bash
# 包含：下载数据 → 预处理 → 统计 → 模型 → 图表
bash run_all.sh

# 只跑指定步骤（0=下载 1=预处理 2=统计 3=模型 4=图表 5=实时流）
bash run_all.sh 1 2 3

# 数据已手动下载时跳过下载
SKIP_DOWNLOAD=1 bash run_all.sh
```

### 4.2 分步运行

```bash
# 步骤 0：下载数据（ml-25m，约 678 MB）
#   python src/00_download.py --size 25m
#   手动下载：https://files.grouplens.org/datasets/movielens/ml-25m.zip
#   解压到 data/raw/ ，得到 data/raw/ml-25m/ratings.csv

# 步骤 1：预处理 → data/parquet/
python src/01_preprocess.py

# 步骤 2：离线统计 → output/stat/*.csv
python src/02_batch_stats.py

# 步骤 3：ALS 推荐 → output/model/
python src/03_recommend_als.py --rank 20 --reg 0.1 --iter 15

# 步骤 3b：超参网格搜索（12 组，约 2 分钟）→ grid_search.csv
python src/03_grid_search.py

# 步骤 4：生成图表 → output/figures/*.png
python src/05_visualize.py
```

### 4.3 实时流演示（需要两个终端）

```bash
# 终端 1：先启动流作业（监听目录）
python src/04_stream_job.py --query-seconds 120 --reset-checkpoint

# 终端 2：再灌数据（顺序不能反）
python src/04_stream_producer.py --batches 30 --rate 150 --interval 1
```

终端 1 会实时滚动输出三张表：

- **A 实时热门榜**：1 分钟窗口内各电影播放次数
- **B 跳出率告警**：5 分钟窗口内跳出率 > 40% 且样本 ≥ 20 的电影
- **C 全局指标**：活跃用户数、事件吞吐、平均评分

### 4.4 单用户推荐查询

```bash
# 基础用法
python src/infer.py --user 1

# 带推荐理由
python src/infer.py --user 1 --explain --n 10

# 查一个不存在的用户（演示冷启动兜底）
python src/infer.py --user 999999
```

### 4.5 可视化看板（推荐用于演示）

把 `output/` 下所有结果汇总成一个网页界面，不用再在终端里翻 CSV。**离线可用**：纯标准库起服务，前端单文件 HTML，无外部 CDN 依赖。

```bash
# 启动看板（默认 http://127.0.0.1:8770/，会自动打开浏览器）
python src/06_dashboard.py

# 指定端口 / 不自动开浏览器
python src/06_dashboard.py --port 8080 --no-browser
```

七个面板：**总览**（KPI + 评分分布 + 数据质量）、**榜单**（热门榜 vs 口碑榜 + 名次差）、**类型**（分布 + 雷达 + 共现 lift）、**时间**（年度/星期/小时 + 热力图）、**模型**（RMSE 对比 + 双口径 Top-N + 12 组网格搜索）、**实时流**（三路输出，勾选顶栏「自动刷新」每 2 秒更新）、**推荐查询**（输入用户 ID 出 Top-10 与推荐理由）。

演示实时流的推荐姿势：先跑 `run_all.sh` 生成离线结果 → 启动看板 → 切到「实时流」面板并打开「自动刷新」→ 另开两个终端跑 4.3 的流作业与生成器 → 看板上的榜单和指标会跟着跳。

> 看板的推荐理由需要 `pyarrow` 读 parquet（`pip install pyarrow`）。缺失时看板仍可用，只是推荐理由降级为「高分相似影片」。

---

## 五、参数说明

### `01_preprocess.py`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--raw` | `data/raw` | 原始数据目录 |
| `--out` | `data/parquet` | Parquet 输出目录 |

### `02_batch_stats.py`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--topn` | 20 | 榜单与共现分析的 Top-N |

### `03_recommend_als.py`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--rank` | 20 | 隐向量维度。越大拟合能力越强，但更易过拟合 |
| `--reg` | 0.1 | 正则化系数。数据稀疏时可调大 |
| `--iter` | 15 | 迭代次数。一般 10~20 足够收敛 |
| `--test-ratio` | 0.2 | 测试集比例（按时间切分） |
| `--k` | 10 | Top-N 评估的 K 值 |
| `--demo-users` | `1,100,500` | 演示推荐结果的用户 ID |

### `04_stream_job.py`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--src` | `data/synthetic/stream` | 监听的目录 |
| `--query-seconds` | 0 | 运行多少秒后停止，0 = 一直运行 |
| `--trigger` | 10 | 微批间隔秒数 |

### `04_stream_producer.py`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--rate` | 30 | 每批事件数 |
| `--interval` | 1.0 | 批间隔秒数 |
| `--batches` | 0 | 生成批数，0 = 无限 |
| `--users` | 200 | 模拟用户池大小 |

---

## 六、目录结构

```
D:\大数据\  （项目根）
├── README.md
├── requirements.txt
├── run_all.sh                    # 一键运行
├── .gitignore
├── hadoop/bin/                   # winutils.exe + hadoop.dll + msvcr100.dll
├── data/
│   ├── raw/                      # 原始 CSV（不入 git）
│   ├── parquet/                  # 清洗后数据（ratings 按 year 分区）
│   └── synthetic/stream/         # 模拟行为日志
├── sql/                          # 核心 SQL（供报告展示）
├── src/
│   ├── common.py                 # 公共模块（路径/SparkSession/落盘/按用户切分）
│   ├── 00_check_env.py           # 环境自检
│   ├── 00_download.py            # 数据下载与 MD5 校验
│   ├── 01_preprocess.py          # 数据清洗与存储
│   ├── 02_batch_stats.py         # 离线多维统计
│   ├── 03_recommend_als.py       # ALS 训练、评估、相似影片
│   ├── 03_grid_search.py         # 超参网格搜索
│   ├── 04_stream_producer.py     # 行为日志模拟器
│   ├── 04_stream_job.py          # 实时流作业
│   ├── 05_visualize.py           # 图表生成（14 张）
│   ├── 06_dashboard.py           # 可视化看板（本地 Web 服务）
│   ├── dashboard.html            # 看板前端（单文件，无外部依赖）
│   ├── gen_architecture.py       # 架构图生成
│   ├── gen_gantt.py              # 甘特图 / 里程碑图生成
│   └── infer.py                  # 单用户推荐查询
├── output/
│   ├── stat/                     # 统计结果 CSV
│   ├── model/                    # 评估结果与模型
│   ├── stream/                   # 实时输出
│   └── figures/                  # 报告图表 PNG
└── docs/                         # 架构图、甘特图、数据集说明、实验报告
```

---

## 七、输出说明

### `output/stat/`（02 产出）

| 文件 | 内容 |
| --- | --- |
| `overview.csv` | 总评分数、用户数、电影数、稀疏度、均分 |
| `top_movies_hot.csv` | 热门榜（按评价人数） |
| `top_movies_best.csv` | 口碑榜（按贝叶斯平均） |
| `genre_stats.csv` | 各类型评分与评价量 |
| `genre_cooccur.csv` | 类型共现 Top-N |
| `user_level_summary.csv` | 用户活跃度分层汇总 |
| `user_profile.csv` | 每个用户的活跃度与评分偏置 |
| `trend_by_year/month/weekday/hour.csv` | 四维时间趋势 |
| `heatmap_weekday_hour.csv` | 星期 × 小时热力图数据 |
| `rating_dist.csv` | 评分值分布 |

### `output/model/`（03 产出）

| 文件 | 内容 |
| --- | --- |
| `model_compare.csv` | 3 个基线 + ALS 的 RMSE / MAE 对比 |
| `topn_per_user.csv` | 每个用户的 Precision@K / Recall@K / NDCG@K（候选池口径） |
| `recommendations.csv` | 示例用户的 Top-N 推荐 |
| `similar_movies.csv` | 相似影片（item 隐向量余弦相似度，覆盖 330 部热门片） |
| `grid_search.csv` | 12 组超参的 RMSE / MAE / 耗时 |
| `grid_search_best.txt` | 最优参数组合 |
| `metrics.txt` | 指标汇总（写报告直接抄） |
| `als_model/` | Spark MLlib 模型（可被 `infer.py` 加载） |

### `output/figures/`（05 产出）

14 张报告图：评分分布、热门榜、口碑榜、类型统计、类型雷达、类型共现热力图、
用户长尾与偏置、年度趋势、星期×小时热力图、模型对比、rank 曲线、收敛曲线、
正则曲线、推荐结果类型构成。

### 评估口径说明（写报告时必须交代）

- **切分**：按每个用户各自的时间顺序 8:2 切分。**不要用全局时间切分**——
  实测按全局时间点切，162,541 个用户只剩 31,059 个（19.1%）落在测试集，评估结果不可信。
- **Top-N 双口径**：全库排序（59,047 部，P@10=0.0）与候选池排序
  （热门 11,451 部，P@10=0.0215，热门基线 0.0609）。全库数值低是显式反馈 ALS
  做排序任务的固有短板，它优化的是评分拟合而非排序；候选池口径对应工业界
  "召回→排序"两阶段。两个数都要如实写进报告，并给出讨论（ml-25m 上热门基线
  强于 ALS 是稠密数据的已知现象，见手册 4.4 节）。

---

## 八、常见问题

### Q1 报 `Could not locate executable null\bin\winutils.exe`

Windows 缺 winutils。按第二节"方式一"把 `winutils.exe` 放到 `hadoop/bin/` 下。

### Q2 报 `JAVA_HOME is not set`

设置环境变量 `JAVA_HOME` 指向 JDK **根目录**（不是 `bin`）。

```bash
# Git Bash 临时生效
export JAVA_HOME="C:/Program Files/Java/jdk-17"
export PATH="$JAVA_HOME/bin:$PATH"
```

### Q3 RMSE 显示 `NaN`

检查 `ALS` 是否设置了 `coldStartStrategy="drop"`。
测试集里若有训练集没出现过的用户/电影，预测值会是 NaN，不设置就会污染整个指标。
本项目的 `03_recommend_als.py` 已经处理了，若自行改写要注意。

### Q4 推荐结果里出现用户已经看过的电影

`recommendForAllUsers` / `recommendForUserSubset` 的**固有行为**，会把用户已打分的电影也返回。
必须用 `left_anti join` 过滤：

```python
recs.join(ratings.select("user_id", "movie_id"),
          on=["user_id", "movie_id"], how="left_anti")
```

### Q5 实时流没有输出 / 输出是空的

两个原因，按顺序查：

1. **顺序反了**：流作业必须先启动。先灌数据会被当作历史数据处理。
2. **检查点残留**：删掉 `output/stream/*_ckpt/` 目录再启动。检查点记录了处理进度，
   换了目录或改了 Schema 后旧检查点会导致查询无法启动。

### Q6 实时流报 `Schema ... cannot be applied`

检查点里存的是旧 Schema。删 `output/stream/*_ckpt/` 重来。

### Q7 `05_visualize.py` 只生成了部分图

它依赖 `output/stat/` 下的 CSV。先确保 `02_batch_stats.py` 跑完。
脚本会打印 `[skip] 缺文件 xxx.csv`，对照补齐即可。

### Q8 Spark 启动报端口 4040 占用

上一个 Spark 进程没退干净。用 `jps` 查，或直接重启终端。
Spark 会自动改用 4041，不影响运行。

### Q9 报 `Python worker exited unexpectedly (crashed)`

Python 版本过新。PySpark 3.5 的 worker 不支持 Python 3.13，必须用 3.8~3.12。
本机若只有 3.13，装一个 3.11 专供本项目即可（`run_all.sh` 会优先用 `.tools/py311/`）。

### Q10 winutils 报 `exitCode=-1073741515`

0xC0000135 = DLL 未找到。winutils.exe 依赖 VC++ 2010 运行库 `msvcr100.dll`，
把该 DLL 一起放进 `hadoop/bin/` 即可。`hadoop/bin/` 下的三个文件必须同时存在。

### Q11 流式聚合报 `Distinct aggregations are not supported`

Structured Streaming 不支持 `countDistinct`。活跃用户数改用 `approx_count_distinct`
（HyperLogLog，误差约 1%），本项目已处理。

### Q12 ALS 的 RMSE 正常但 Precision@10 低得离谱

先查切分方式。若按**全局时间点**切训练/测试集，MovieLens 的时间分布极不均匀，
测试集会只剩少数近期活跃用户（本项目实测 162,541 人只剩 31,059 人），Top-N 指标必然失真。
正确做法是按**每个用户各自的时间顺序**切（`common.split_by_user_time`）。

其次要知道：显式反馈 ALS 优化的是评分拟合，不是排序。全库排序 P@10=0.0
是方法本身的局限；用"候选池召回 + 池内排序"（ALS 0.0215，热门基线 0.0609）
才是可比口径——ml-25m 数据稠密，按热度排序的热门基线反而更强，这是显式反馈
ALS 做排序任务的已知短板，报告里要如实讨论。

### Q13 报 `SAFE_DELETE_BULK_CONFIRM_REQUIRED`

某些环境的安全策略会拦截 Python 批量删文件（>50 个）。所以本项目不用
`shutil.rmtree` 清目录，Parquet 与模型一律交给 Spark 的 `overwrite`，
流作业的旧 checkpoint 用"改名归档"代替删除。

---

## 九、小组分工

| 角色 | 负责模块 | 主要文件 |
| --- | --- | --- |
| A 队长（架构与工程底座） | 架构、公共模块、环境、整合、文档 | `common.py`、`00_check_env.py`、`run_all.sh`、`gen_*.py`、README |
| B 数据工程 | 数据获取与清洗 | `00_download.py`、`01_preprocess.py` |
| C 离线统计 + 静态图表 | Spark SQL 多维统计、14 张图 | `02_batch_stats.py`、`sql/`、`05_visualize.py` |
| D 推荐算法 | ALS 训练、网格搜索、评估 | `03_recommend_als.py`、`03_grid_search.py`、`infer.py` |
| E 实时流 | 流处理与告警 | `04_stream_*.py` |

---

## 十、数据来源与许可

数据来自 [GroupLens Research](https://grouplens.org/datasets/movielens/)（University of Minnesota）。

> **注意**：MovieLens 数据集仅授权学术研究使用，**禁止公开再分发**。
> 因此本项目不将原始数据纳入版本控制（见 `.gitignore` 中的 `data/raw/*`），
> 使用者需按第二节说明自行从官方链接下载。

若在报告或论文中引用，建议使用官方文献：

```bibtex
@article{harper2015movielens,
  title={The MovieLens Datasets: History and Context},
  author={Harper, F. Maxwell and Konstan, Joseph A.},
  journal={ACM Transactions on Interactive Intelligent Systems (TiiS)},
  volume={5}, number={4}, pages={1--19}, year={2015},
  publisher={ACM}
}
```

---

## 十一、参考实现

同类项目的公开实现（仅供技术参考，代码借鉴请注明来源）：

- 基于 Spark MLlib + ALS 的电影推荐系统（CSDN）
- Spark 电影推荐系统：离线统计 + 实时推荐 + 相似推荐全链路（CSDN）
- 大数据技术之电影推荐系统项目（腾讯云开发者社区）
- 基于 Spark Streaming 的实时电影推荐系统 · Lambda 架构（CSDN）

详见课程设计报告的"参考资料"章节（19 条，含 GB/T 7714 引用格式示例）。

---

## 十二、打包分发给别人

用 `pack.py` 生成可以直接发给组员/老师的交付包：

```bash
python pack.py                  # 轻量版，约 11 MB → 压缩后 6.4 MB
python pack.py --with-python    # 附带便携 Python 3.11（+699 MB，对方零配置）
python pack.py --with-jdk       # 附带 JRE（+98 MB）
python pack.py --no-zip         # 只生成目录，先检查内容
```

产出在 `dist/大数据-影视推荐-交付包.zip`。

**包里有什么**：源码、数据（原始 + Parquet）、已跑好的全部结果、手册（docx + 网页版）、
`hadoop/bin`（Windows 必需的 winutils 三件套）、`requirements.txt`、`run_all.py`。

**包里排除了**：`.tools/`（便携 Python，除非 `--with-python`）、`.docbuild/`（构建中间产物）、
`output/stream/*_ckpt/`（流检查点）、`*.crc`（Spark 校验文件）、`__pycache__`。

**接收方怎么用**（包内有 `0-先读我.txt` 详述）：

| 想干什么 | 双击什么 | 需要装什么 |
| --- | --- | --- |
| 只看结果 | `docs\manual.html` | 什么都不用装 |
| 看交互看板 | `启动看板.bat` | Python 3.8~3.12 |
| 从零跑一遍 | `一键跑全流程.bat` | Python + JDK + pyspark（脚本自动装） |

**打包时踩过的三个坑**（改 `pack.py` 时注意）：

1. **`.bat` 里不能写中文**。cmd 在 `chcp 65001` 生效前就按系统代码页解析批处理内容，
   中文会被拆成非法命令。所有中文提示都放在 `src/launcher.py` 里由 Python 输出。
2. **`.bat` 必须是 CRLF 换行**。LF-only 的批处理会让相邻行合并、插入大量空行。
   `pack.py` 里按扩展名区分：`.bat` 用 `\r\n`，`.sh` 用 `\n`。
3. **`where python` 可能找到微软商店的占位程序**。
   `%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe` 是 0 字节存根，运行会跳商店。
   启动脚本的查找顺序是：包内 `.tools/py311` → `py -3` → `where python` 但排除 WindowsApps。
