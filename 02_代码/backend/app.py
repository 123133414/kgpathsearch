# -*- coding: utf-8 -*-
"""推理系统后端：基于 Python 标准库的轻量 REST 服务。

设计取舍：为保证"下载即跑、零依赖部署"，服务端只用标准库 http.server，
不引入 Flask/FastAPI；推理内核 kgreason 同样只依赖标准库。
并发模型采用 ThreadingHTTPServer，单进程即可支撑课堂演示与小型评测。

接口：
    GET  /api/health          健康检查与图规模
    GET  /api/samples?hop=2   取一条示例问题
    POST /api/query           推理主接口
    GET  /                    静态首页
"""

from __future__ import annotations

import json
import mimetypes
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from kgreason import KnowledgeGraph, ReasoningPipeline, SearchConfig, load_qa
from kgreason.kg import default_data_dir
from kgreason.pipeline import question_without_topic

DATA_DIR = default_data_dir()
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
START_TS = time.time()

SAMPLES: dict[str, list] = {}
KG: KnowledgeGraph | None = None
PIPE: ReasoningPipeline | None = None
LOCK = threading.Lock()


def bootstrap() -> None:
    """加载知识图谱与推理引擎（进程内单例）。"""
    global KG, PIPE
    t0 = time.perf_counter()
    KG = KnowledgeGraph.load(os.path.join(DATA_DIR, "kb.txt"))
    PIPE = ReasoningPipeline(KG, SearchConfig())
    for hop in ("1", "2", "3"):
        path = os.path.join(DATA_DIR, "%shop_qa_test.txt" % hop)
        if os.path.exists(path):
            items = load_qa(path)
            SAMPLES[hop] = [[q, topic] for q, topic, _ in items]
    print("[boot] kg=%d triples, %d entities, %.2fs"
          % (KG.triple_count, len(KG.entities), time.perf_counter() - t0))


def graph_stats() -> dict:
    return {
        "triples": KG.triple_count,
        "entities": len(KG.entities),
        "relations": sorted(KG.relations),
        "uptime_sec": round(time.time() - START_TS, 1),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "KGPathSearch/1.0"

    # ---------------- 基础工具 ----------------

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: str) -> None:
        if not os.path.isfile(path):
            self._send_json({"error": "not found"}, 404)
            return
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as fp:
            body = fp.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8"
                         if ctype.startswith("text/") else ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):  # 保持控制台干净
        return

    # ---------------- 路由 ----------------

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/api/health":
            self._send_json({"ok": True, "stats": graph_stats()})
            return
        if path == "/api/samples":
            hop = (query.get("hop") or ["2"])[0]
            pool = SAMPLES.get(hop) or SAMPLES.get("2") or []
            if not pool:
                self._send_json({"error": "no samples"}, 404)
                return
            q, topic = random.choice(pool)
            self._send_json({"hop": hop, "question": q, "topic": topic,
                             "plain": question_without_topic(q)})
            return
        if path in ("/", "/index.html"):
            self._send_file(os.path.join(FRONTEND_DIR, "index.html"))
            return
        # 静态资源
        safe = os.path.normpath(path.lstrip("/"))
        target = os.path.join(FRONTEND_DIR, safe)
        if target.startswith(FRONTEND_DIR) and os.path.isfile(target):
            self._send_file(target)
            return
        self._send_json({"error": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        if urlparse(self.path).path != "/api/query":
            self._send_json({"error": "not found"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json({"error": "invalid json"}, 400)
            return

        question = (payload.get("question") or "").strip()
        top_k = int(payload.get("top_k") or 5)
        if not question:
            self._send_json({"error": "question is required"}, 400)
            return

        t0 = time.perf_counter()
        with LOCK:
            pred = PIPE.answer(question, top_k=top_k)
        payload = pred.to_dict()
        payload["server_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        payload["stats"] = graph_stats()
        self._send_json(payload)


def main():
    port = int(os.environ.get("KGPORT", "8000"))
    bootstrap()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("[boot] serving on http://127.0.0.1:%d  (Ctrl+C 停止)" % port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[exit] bye")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
