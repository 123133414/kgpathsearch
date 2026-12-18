# KGPathSearch · 面向知识图谱多跳问答的语义引导混合路径搜索

《人工智能》期末课程论文配套代码与实验仓库。

把多跳问答拆成**关系骨架搜索 → 路径实例化 → 对比式聚合**三段，用
**A\* 束搜索 + 蒙特卡洛树搜索（MCTS）+ 遗传算法（GA）+ 语义引导 + 小样本权重校准** 协同搜索解题路径，
证据不足时**主动拒答**。全流程零训练、纯 Python 标准库，加载即用。

数据集：MetaQA 电影领域知识图谱（134,741 三元组 / 43,234 实体 / 9 种关系）。

## 论文信息

| 项目 | 内容 |
| --- | --- |
| 题目 | 面向知识图谱多跳问答的语义引导混合路径搜索方法 |
| 作者 | 郑彦翔（学号 202425310726，24 计算机 7 班） |
| 学院 | 数学与信息学院（软件学院） |
| 课程 | 《人工智能》期末课程论文 |
| 指导教师 | 王美华 副教授 |
| 拟投期刊 | 《计算机应用研究》 |

## 主要结果

MetaQA test，每档随机抽 500 题，seed=42，零训练：

| 方法 | 1-hop | 2-hop | 3-hop | 平均 |
| --- | --- | --- | --- | --- |
| 完整框架（Ours） | **0.9520** | **0.9020** | **0.5840** | **0.8127** |
| 去掉语义引导 | 0.8880 | 0.4520 | 0.2800 | 0.5400 |
| 去掉 MCTS | 0.9520 | 0.8460 | 0.5780 | 0.7920 |
| 去掉 GA | 0.9520 | 0.6520 | 0.5520 | 0.7187 |
| 仅语义单跳基线 | 0.6620 | 0.0000 | 0.2200 | 0.2940 |

- 完整框架 H@3 = 0.9820 / 0.9260 / 0.7480，H@10 = 0.9880 / 0.9340 / 0.7840，MRR = 0.9670 / 0.9140 / 0.6662
- 小样本校准（dev 360 题、81 组网格）使平均 H@1 由 0.7987 提升到 0.8127
- 虚构实体问题拒答率 300/300 = 1.0000
- 单题平均耗时 6.61 ms（P50 5.60 ms，P95 11.05 ms），单核吞吐约 151 QPS

## 快速开始

1. 安装 Python 3.9+（本项目在 3.11 验证），**无需安装任何第三方库**。
2. 数据已随仓库放在 `03_数据/`（`kb.txt`、`*_qa_test.txt`、`*_qa_dev.txt`），无需额外下载。
3. 启动服务：

```bash
cd 02_代码
python backend/app.py
```

浏览器打开 <http://127.0.0.1:8000>，输入问题（主题实体用方括号标注）：

```
which person directed the movies starred by [John Krasinski]
the films that share directors with the film [Catch Me If You Can] were in which languages
what are the tags of the films written by [Charlie Kaufman]
```

Windows 下也可直接双击 `02_代码/run_demo.bat`。默认端口 8000，可用环境变量 `KGPORT` 改。

## 目录结构

```
.
├── 01_论文/                 课程论文成稿（.docx / .pdf）
├── 02_代码/
│   ├── kgreason/            算法内核（纯标准库）
│   │   ├── config.py        超参数与消融开关
│   │   ├── kg.py            知识图谱双向邻接索引
│   │   ├── semantic.py      关系语义打分（词面 + 可插拔大模型打分）
│   │   ├── search.py        骨架实例化（A*）与对比式聚合
│   │   ├── skeleton.py      骨架适应度、MCTS、遗传算法
│   │   └── pipeline.py      prepare/rank 两段式推理流水线
│   ├── backend/app.py       REST 服务（ThreadingHTTPServer，零依赖）
│   ├── frontend/            前端页面（原生 ES6，深色科技风）
│   ├── experiments/         全部实验脚本
│   │   └── results/         论文表格的数据源 JSON
│   ├── paper.md             论文正文源（轻量标记）
│   ├── build_paper.py       论文 docx 渲染器
│   ├── make_figures.py      框架图与消融图生成
│   ├── make_video.py        DEMO 视频合成
│   └── run_demo.bat         双击启动
├── 03_数据/                 MetaQA 知识库与问答集
└── 04_演示/                 DEMO 视频、论文插图、运行截图
```

## 实验复现

```bash
cd 02_代码/experiments
python run_eval.py --hop all --n 500 --out results/ours_test500.json   # 主实验
python run_ablation.py --n 500                                          # 消融实验
python calibrate.py                                                     # 小样本权重校准
python run_extra.py --n 500 --fake 300                                  # 校准对比 / 拒答率 / 效率
python dump_errors.py --hop 3 --n 500 --show 5                          # H@1 错例与 Top-5 覆盖率
```

随机种子固定为 42，骨架搜索内部再用问题文本的 CRC32 作为 MCTS/GA 随机源，因此同题重复运行结果完全一致。

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 服务状态与图谱统计 |
| GET | `/api/samples?hop=2` | 取一条示例问题 |
| POST | `/api/query` | 请求体 `{"question": "...", "top_k": 5}`，返回答案排序、候选骨架、证据链 |

## 提交到 GitHub

论文封面与 DEMO 视频中的仓库地址仍是占位符，正式提交前需替换为真实地址：

```bash
cd 人工智能期末课程论文_郑彦翔
git init
git add .
git commit -m "KGPathSearch: 面向知识图谱多跳问答的语义引导混合路径搜索"
git branch -M main
git remote add origin https://github.com/<你的用户名>/kgpathsearch.git
git push -u origin main
```

推送后，把 `01_论文/*.docx`、`*.pdf` 封面里的 `https://github.com/（待填写）/kgpathsearch`
改为真实地址并重新导出 PDF；DEMO 视频结尾卡同理（改 `02_代码/make_video.py` 中 `SEGS` 末段的 `footer` 后重新运行）。

## 说明与局限

- 语义打分默认是词面 + 关系同义词词典的轻量实现；`semantic.py` 的 `LLMSemanticScorer` 预留了 OpenAI 兼容接口，
  可在不改搜索逻辑的前提下换成大模型语义打分。
- 3-hop 是明显短板（H@1 = 0.5840）。错例分析显示，3-hop 的 208 个 H@1 错误中有 43.3% 的正确答案已进入 Top-5，
  主要受答案集过大与标注不全影响，论文第五章给出了改进方向。
- 系统为课程演示实现，未做鉴权、限流与持久化，不适合直接暴露在公网。
