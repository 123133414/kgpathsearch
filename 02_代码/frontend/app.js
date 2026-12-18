/**
 * KGPathSearch 前端交互逻辑
 * 纯原生 ES6，无构建步骤，无第三方依赖。
 */

const el = (id) => document.getElementById(id);
const state = { hop: "2", busy: false };

/* ---------------- 基础请求 ---------------- */

async function getJSON(url) {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return resp.json();
}

async function postJSON(url, body) {
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  return resp.json();
}

/* ---------------- 顶部统计 ---------------- */

async function loadStats() {
  try {
    const data = await getJSON("/api/health");
    const s = data.stats;
    el("stats").innerHTML = `
      <span class="stat"><b>${s.triples.toLocaleString()}</b> 三元组</span>
      <span class="stat"><b>${s.entities.toLocaleString()}</b> 实体</span>
      <span class="stat"><b>${s.relations.length}</b> 关系</span>`;
  } catch (e) {
    el("stats").innerHTML = `<span class="stat">后端未连接</span>`;
  }
}

/* ---------------- 示例问题 ---------------- */

async function loadSample() {
  try {
    const data = await getJSON(`/api/samples?hop=${state.hop}`);
    el("question").value = data.question;
  } catch (e) {
    el("question").value = "which person directed the movies starred by [John Krasinski]";
  }
}

/* ---------------- 渲染 ---------------- */

function renderMeta(data) {
  el("metaPanel").hidden = false;
  el("chipTopic").innerHTML = `主题实体：<b>${escapeHtml(data.topic)}</b>`;
  el("chipLatency").innerHTML = `推理耗时：<b>${data.latency_ms ?? data.server_ms} ms</b>`;
  el("chipSkeleton").innerHTML = `候选骨架：<b>${data.skeletons.length}</b> 条`;
}

function renderAnswers(answers) {
  const box = el("answers");
  box.innerHTML = "";
  if (!answers.length) {
    box.innerHTML = `<li class="empty">没有可排序的候选答案</li>`;
    return;
  }
  const max = Math.max(...answers.map((a) => a.score));
  answers.forEach((item, i) => {
    const li = document.createElement("li");
    li.className = "answer" + (i === 0 ? " top" : "");
    li.style.animationDelay = `${i * 40}ms`;
    li.innerHTML = `
      <span class="rank">${i + 1}</span>
      <span class="entity">${escapeHtml(item.entity)}</span>
      <span class="score">${item.score.toFixed(3)}</span>`;
    box.appendChild(li);
  });
  el("answerCount").textContent = `Top ${answers.length} · 最高分 ${max.toFixed(3)}`;
}

function renderSkeletons(skeletons) {
  const box = el("skeletons");
  box.innerHTML = "";
  if (!skeletons.length) {
    box.innerHTML = `<li class="empty">无候选骨架</li>`;
    return;
  }
  skeletons.forEach((sk, i) => {
    const li = document.createElement("li");
    li.className = "skeleton" + (i === 0 ? " first" : "");
    li.style.animationDelay = `${i * 40}ms`;
    const parts = sk.skeleton.map((s) => {
      const sign = s.direction > 0 ? "→" : "←";
      const cls = s.direction > 0 ? "step" : "step neg";
      return `<span class="${cls}">${sign} ${escapeHtml(s.relation)}</span>`;
    });
    li.innerHTML = `
      ${parts.join('<span class="arrow">·</span>')}
      <span class="sk-score">fitness ${sk.score.toFixed(3)}</span>`;
    box.appendChild(li);
  });
}

function renderPaths(paths) {
  const panel = el("pathsPanel");
  const box = el("paths");
  box.innerHTML = "";
  if (!paths.length) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  paths.forEach((p, i) => {
    const wrap = document.createElement("div");
    wrap.className = "path";
    wrap.style.animationDelay = `${i * 45}ms`;

    const chain = document.createElement("div");
    chain.className = "path-chain";

    p.nodes.forEach((node, idx) => {
      const isStart = idx === 0;
      const isEnd = idx === p.nodes.length - 1;
      const span = document.createElement("span");
      span.className = "node" + (isStart ? " start" : "") + (isEnd ? " answer" : "");
      span.textContent = node;
      chain.appendChild(span);

      if (idx < p.relations.length) {
        const r = p.relations[idx];
        const edge = document.createElement("div");
        edge.className = "edge" + (r.direction > 0 ? "" : " reverse");
        edge.innerHTML = `
          <span class="rel">${escapeHtml(r.relation)}</span>
          <span class="line"></span>`;
        chain.appendChild(edge);
      }
    });

    wrap.appendChild(chain);
    const foot = document.createElement("div");
    foot.className = "path-foot";
    foot.innerHTML = `
      <span>路径得分 ${p.score.toFixed(3)}</span>
      <span>跳数 ${p.nodes.length - 1}</span>
      <span>${p.relations.map((r) => (r.direction > 0 ? "+" : "-") + r.relation).join(" · ")}</span>`;
    wrap.appendChild(foot);
    box.appendChild(wrap);
  });
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* ---------------- 主流程 ---------------- */

async function run() {
  if (state.busy) return;
  const question = el("question").value.trim();
  if (!question) {
    el("question").focus();
    return;
  }
  state.busy = true;
  el("run").disabled = true;
  el("run").textContent = "推理中";

  try {
    const data = await postJSON("/api/query", { question, top_k: 5 });
    renderMeta(data);

    if (data.blocked) {
      el("refusePanel").hidden = false;
      el("refuseText").textContent = data.note || "缺乏知识图谱证据，系统拒绝作答。";
      el("resultArea").hidden = true;
      el("pathsPanel").hidden = true;
    } else {
      el("refusePanel").hidden = true;
      el("resultArea").hidden = false;
      renderAnswers(data.answers);
      renderSkeletons(data.skeletons);
      renderPaths(data.paths);
    }
  } catch (err) {
    el("refusePanel").hidden = false;
    el("refuseText").textContent = `请求失败：${err.message}。请确认后端已启动。`;
  } finally {
    state.busy = false;
    el("run").disabled = false;
    el("run").textContent = "推理";
  }
}

/* ---------------- 事件绑定 ---------------- */

el("run").addEventListener("click", run);
el("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter") run();
});
el("sample").addEventListener("click", loadSample);

el("hops").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-hop]");
  if (!btn) return;
  state.hop = btn.dataset.hop;
  [...el("hops").children].forEach((b) => b.classList.toggle("active", b === btn));
  loadSample();
});

/* ---------------- 演示模式（?demo=1，录屏专用） ---------------- */

function caption(text) {
  const box = el("demoCaption");
  if (!text) { box.hidden = true; return; }
  box.hidden = false;
  box.textContent = text;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function typeQuestion(text, speed = 24) {
  const box = el("question");
  box.value = "";
  for (const ch of text) {
    box.value += ch;
    await sleep(speed);
  }
}

function setHop(hop) {
  state.hop = hop;
  [...el("hops").children].forEach((b) =>
    b.classList.toggle("active", b.dataset.hop === hop));
}

/**
 * 一条按绝对时间轴推进的演示脚本。
 * 全程约 57 s，配合录屏即得到 1 分钟以内的项目 DEMO。
 */
function runDemo() {
  el("demoCaption").hidden = false;
  // 整体延后 1.8 s，给窗口启动与页面渲染留出时间，便于外部从进程启动时刻开始录屏
  const DELAY = 1800;
  const at = (ms, fn) => setTimeout(fn, ms + DELAY);
  const top = () => window.scrollTo({ top: 0, behavior: "smooth" });
  const toPaths = () =>
    el("pathsPanel").scrollIntoView({ behavior: "smooth", block: "start" });

  at(200, () => {
    el("question").value = "";
    setHop("2");
    caption("① 零依赖推理服务已就绪：134 741 条三元组、43 234 个实体");
  });

  at(4500, () => caption("② 输入一道两跳问题，实体用方括号标注"));
  at(4800, () => typeQuestion("which person directed the movies starred by [John Krasinski]"));
  at(7600, () => caption("③ 点击「推理」：先搜关系骨架，再在图上实例化路径"));
  at(7900, () => run());

  at(9400, () => caption("④ 答案排序：Luke Greenfield 首位，两跳路径为 演员→电影→导演"));
  at(13800, () => caption("⑤ 候选骨架由 MCTS + GA 协同搜索，末跳方向决定答案类型"));

  at(18000, () => {
    caption("⑥ 每条答案都能追溯到真实三元组构成的证据链");
    toPaths();
  });

  at(22500, () => {
    top();
    setHop("3");
    caption("⑦ 换一道三跳问题：共享导演的影片分别是什么语言");
  });
  at(23000, () =>
    typeQuestion("the films that share directors with the film [Catch Me If You Can] were in which languages"));
  at(26200, () => run());

  at(27800, () => caption("⑧ 三跳推理：电影→导演→其他电影→语言，候选骨架自动选到 3 跳"));
  at(32000, () => {
    caption("⑨ 语言类答案与人物类答案在聚合阶段被区分，分数一览无余");
    toPaths();
  });

  at(36000, () => {
    top();
    setHop("2");
    caption("⑩ 最后试一个图谱中并不存在的实体");
  });
  at(36300, () => typeQuestion("who directed the movie [Zorblax Rises From Neptune]"));
  at(38000, () => run());

  at(39600, () => caption("⑪ 证据不足时系统主动拒答，不生成任何无依据的答案"));

  at(44000, () => caption("⑫ MetaQA 每档 500 题：H@1 = 0.952 / 0.902 / 0.584，平均 0.813"));
  at(49000, () => caption("⑬ 单题 6.6 ms、单核约 150 QPS、零第三方依赖"));
  at(53500, () => caption("郑彦翔 · 202425310726 · 华南农业大学 数学与信息学院"));
  at(56500, () => caption(""));
}

(async function init() {
  const params = new URLSearchParams(location.search);
  if (params.get("noanim") === "1") document.body.classList.add("no-anim");
  await loadStats();
  if (params.get("demo") === "1") { runDemo(); return; }
  await loadSample();
  // 支持 ?q=问题 直接进入结果视图，便于演示与自动截图
  const preset = params.get("q");
  if (preset) {
    el("question").value = preset;
    run();
  }
})();
