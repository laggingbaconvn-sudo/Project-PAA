# -*- coding: utf-8 -*-
"""
training/test_500_diverse_gatekeeper.py

Ultra-Diverse 500-Sample Evaluation Suite for Front-Door Memory Gatekeeper SLM (Qwen2.5-0.5B).
Requirements:
1. 500 brand new test samples generated with a randomized seed.
2. Each test is a unique sentence.
3. Strictly NO MORE THAN 5 SAMPLES per topic / emotion / noise bucket (verified by distribution assertion).
4. Fast batched inference on GPU (RTX 2050 4GB).
5. Comprehensive schema compliance verification & detailed metrics report.
"""

import os
import sys
import json
import time
import re
import random
from collections import Counter
from typing import Dict, List, Tuple, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GATEKEEPER_LORA_DIR = (
    os.path.join(ROOT_DIR, "tier4_storage", "models", "gatekeeper_lora")
    if os.path.exists(os.path.join(ROOT_DIR, "tier4_storage", "models", "gatekeeper_lora"))
    else os.path.join(ROOT_DIR, "training", "output_gatekeeper_qwen05b")
)
MODEL_DIR = os.path.join(GATEKEEPER_LORA_DIR, "merged")
OUTPUT_REPORT = os.path.join(GATEKEEPER_LORA_DIR, "evaluation_report_500_diverse.json")

SYSTEM_PROMPT = (
    "You are the Front-Door Memory Gatekeeper for Project PAA. "
    "Your task is to analyze user input and the candidate tag vector, "
    "extract durable memory facts into structured atomic blocks, "
    "or output NONE for transient noise, casual banter, or direct tasks."
)

DOT_TAG_PATTERN = re.compile(r"^[a-z0-9_]+(?:\.[a-z0-9_]+)+$")
VALID_CATEGORIES = {"USERDATA", "KNOWLEDGE", "ENVIRONMENT"}


def format_tag_vector(tag_map: Dict[int, str]) -> str:
    if not tag_map:
        return "[]"
    items = [f'{k}: "{v}"' for k, v in sorted(tag_map.items())]
    return "[" + ", ".join(items) + "]"


def make_record(tag_map: Dict[int, str], user_text: str, target_text: str, bucket: str) -> Dict[str, Any]:
    tag_vec_str = format_tag_vector(tag_map)
    input_str = f'[TAG_VECTOR]: {tag_vec_str}\n[USER_INPUT]: "{user_text.strip()}"'
    return {
        "input": input_str,
        "target": target_text.strip(),
        "bucket": bucket,
        "user_text": user_text.strip(),
        "tag_map": tag_map,
    }


def parse_tag_vector(tag_vec_str: str) -> Dict[int, str]:
    mapping = {}
    matches = re.findall(r'(\d+)\s*:\s*"([^"]+)"', tag_vec_str)
    for idx_str, tag_name in matches:
        mapping[int(idx_str)] = tag_name.strip()
    return mapping


def evaluate_sample_output(generated_text: str, expected_target: str, input_str: str) -> Tuple[bool, str]:
    clean_gen = generated_text.strip()
    clean_exp = expected_target.strip()

    m_tag = re.search(r'\[TAG_VECTOR\]:\s*\[(.*?)\]', input_str)
    tag_ids = set()
    if m_tag:
        tag_dict = parse_tag_vector(m_tag.group(1))
        tag_ids = set(tag_dict.keys())

    if clean_exp == "NONE":
        if clean_gen == "NONE":
            return True, "Correctly rejected hard negative (NONE)"
        else:
            return False, f"False Positive: Expected NONE, got: '{clean_gen[:60]}'"

    if clean_gen == "NONE":
        return False, f"False Negative: Expected blocks, got NONE"

    lines = [l.strip() for l in clean_gen.split("\n") if l.strip()]
    if not lines or not lines[0].startswith("[1]"):
        return False, f"Missing [1] header in: {lines[:2]}"

    blocks = []
    cur_block_num = 0
    cur_lines = []
    for line in lines:
        m = re.match(r"^\[(\d+)\]$", line)
        if m:
            if cur_block_num > 0:
                blocks.append((cur_block_num, cur_lines))
            cur_block_num = int(m.group(1))
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_block_num > 0:
        blocks.append((cur_block_num, cur_lines))

    if not blocks:
        return False, "Failed to parse blocks"

    for b_num, b_lines in blocks:
        if len(b_lines) != 3:
            return False, f"Block [{b_num}] has {len(b_lines)} lines (expected 3): {b_lines}"

        summary, features, category = b_lines

        if not summary.startswith("The user"):
            return False, f"Block [{b_num}] summary doesn't start with 'The user': {summary}"

        feat_tokens = [f.strip() for f in features.split(",") if f.strip()]
        if not feat_tokens:
            return False, f"Block [{b_num}] empty features"

        seen_dot = False
        for ft in feat_tokens:
            if ft.isdigit():
                if seen_dot:
                    return False, f"Block [{b_num}] index '{ft}' found after dot tag"
                if int(ft) not in tag_ids:
                    return False, f"Block [{b_num}] index '{ft}' not in tag vector {list(tag_ids)}"
            else:
                seen_dot = True
                if not DOT_TAG_PATTERN.match(ft):
                    return False, f"Block [{b_num}] invalid dot tag '{ft}'"

        if category not in VALID_CATEGORIES:
            return False, f"Block [{b_num}] invalid category '{category}'"

    return True, "Valid structured memory block"


def build_500_diverse_dataset(seed: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Build exactly 500 unique test samples with strictly <= 5 samples per bucket."""
    random.seed(seed)
    torch.manual_seed(seed)

    # We define 135+ distinct topic / emotion / noise buckets
    # Each bucket has candidate generators (1 to 4 distinct sentences each)
    raw_buckets: Dict[str, List[Tuple[Dict[int, str], str, str]]] = {}

    # Helper to add item
    def add(bucket: str, tag_map: Dict[int, str], text: str, target: str):
        if bucket not in raw_buckets:
            raw_buckets[bucket] = []
        raw_buckets[bucket].append((tag_map, text, target))

    # --- 1. PROGRAMMING & TECH STACKS (40 buckets) ---
    add("tech.lang.rust", {0: "tech.lang.rust"}, "Tao vừa viết xong thuật toán async channel bằng Rust chạy rất mượt.", "[1]\nThe user implemented an async channel algorithm using Rust.\n0\nUSERDATA")
    add("tech.lang.rust", {0: "tech.lang.rust", 1: "tech.lib.tokio"}, "Dự án mới này tao sử dụng Rust kết hợp với runtime Tokio.", "[1]\nThe user utilizes Rust with the Tokio runtime for their new project.\n0, 1\nUSERDATA")
    add("tech.lang.rust", {}, "I develop high-performance network microservices primarily with Rust.", "[1]\nThe user develops high-performance network microservices using Rust.\ntech.lang.rust, devops.microservices\nUSERDATA")
    add("tech.lang.rust", {0: "tech.lang.rust"}, "J'utilise le langage Rust pour concevoir des outils système fiables.", "[1]\nThe user uses the Rust programming language to design reliable system tools.\n0\nUSERDATA")

    add("tech.lang.python", {0: "tech.lang.python"}, "Tao chuyên viết các script tự động hóa dữ liệu bằng ngôn ngữ Python.", "[1]\nThe user writes data automation scripts using Python.\n0\nUSERDATA")
    add("tech.lang.python", {0: "tech.lang.python", 1: "tech.lib.numpy"}, "Mô hình phân tích số liệu của tao dùng Python 3.12 và NumPy.", "[1]\nThe user analyzes data with Python 3.12 and NumPy.\n0, 1\nUSERDATA")
    add("tech.lang.python", {}, "Python is my default language for machine learning pipeline prototyping.", "[1]\nThe user relies on Python as their default language for ML prototyping.\ntech.lang.python, tech.ai.ml\nUSERDATA")

    add("tech.lang.golang", {0: "tech.lang.golang"}, "Tao dùng ngôn ngữ Go để xây dựng hệ thống phân tán chịu tải cao.", "[1]\nThe user uses Go to build high-throughput distributed systems.\n0\nUSERDATA")
    add("tech.lang.golang", {0: "tech.lang.golang", 1: "tech.framework.gin"}, "Backend REST API của tao đang chạy bằng Gin framework trên Golang.", "[1]\nThe user develops REST APIs using Gin framework on Golang.\n0, 1\nUSERDATA")
    add("tech.lang.golang", {}, "I appreciate Go for its lightweight goroutine concurrency model.", "[1]\nThe user favors Go for its lightweight goroutine concurrency model.\ntech.lang.golang, tech.concurrency.goroutines\nKNOWLEDGE")

    add("tech.lang.cpp", {0: "tech.lang.cpp"}, "Dự án mô phỏng vật lý đồ họa của tao được viết bằng C++20 chuẩn hiện đại.", "[1]\nThe user writes a graphic physics simulation project in modern C++20.\n0\nUSERDATA")
    add("tech.lang.cpp", {0: "tech.lang.cpp", 1: "tech.lib.vulkan"}, "Tao đang tích hợp thư viện Vulkan vào engine C++ để render 3D.", "[1]\nThe user is integrating the Vulkan library into their C++ 3D render engine.\n0, 1\nUSERDATA")
    add("tech.lang.cpp", {}, "I implement custom memory allocators in C++ to avoid runtime overhead.", "[1]\nThe user implements custom memory allocators in C++ to minimize overhead.\ntech.lang.cpp, tech.memory.allocator\nUSERDATA")

    add("tech.lang.typescript", {0: "tech.lang.typescript"}, "Giao diện web cá nhân của tao viết bằng TypeScript với strict type checking.", "[1]\nThe user develops their personal web interface using TypeScript with strict types.\n0\nUSERDATA")
    add("tech.lang.typescript", {0: "tech.lang.typescript", 1: "tech.framework.react"}, "Tao đang chuyển toàn bộ component React sang dùng TypeScript.", "[1]\nThe user is migrating all React components to TypeScript.\n0, 1\nUSERDATA")
    add("tech.lang.typescript", {}, "TypeScript helps me catch interface signature mismatches during compile time.", "[1]\nThe user uses TypeScript to catch interface signature errors at compile time.\ntech.lang.typescript, best_practice.type_safety\nKNOWLEDGE")

    add("tech.lang.zig", {0: "tech.lang.zig"}, "Tao đang tìm hiểu ngôn ngữ Zig để viết các module nhúng không dùng libc.", "[1]\nThe user is learning Zig to develop embedded modules without libc.\n0\nUSERDATA")
    add("tech.lang.zig", {0: "tech.lang.zig"}, "Zig compile-time code execution with comptime is very expressive.", "[1]\nThe user notes that Zig comptime execution offers high expressiveness.\n0, tech.feature.comptime\nKNOWLEDGE")

    add("tech.lang.csharp", {0: "tech.lang.csharp"}, "Dự án quản lý kho của công ty tao được lập trình bằng C# trên .NET 9.", "[1]\nThe user develops an inventory management system using C# on .NET 9.\n0, tech.platform.dotnet\nUSERDATA")
    add("tech.lang.csharp", {}, "I build desktop tools using C# and WPF for internal company workflows.", "[1]\nThe user creates desktop tools using C# and WPF for internal workflows.\ntech.lang.csharp, tech.framework.wpf\nUSERDATA")

    add("tech.lang.swift", {0: "tech.lang.swift"}, "Tao vừa hoàn thiện xong ứng dụng ghi chú cá nhân trên iOS bằng Swift và SwiftUI.", "[1]\nThe user completed an iOS personal notes app using Swift and SwiftUI.\n0, tech.platform.ios, tech.framework.swiftui\nUSERDATA")
    add("tech.lang.swift", {}, "I write native mobile applications for Apple ecosystem using Swift.", "[1]\nThe user writes native Apple applications with Swift.\ntech.lang.swift, tech.platform.apple\nUSERDATA")

    add("tech.lang.kotlin", {0: "tech.lang.kotlin"}, "Toàn bộ ứng dụng Android của tao đang được refactor bằng ngôn ngữ Kotlin.", "[1]\nThe user is refactoring their Android mobile app using Kotlin.\n0, tech.platform.android\nUSERDATA")
    add("tech.lang.kotlin", {}, "Kotlin coroutines simplify asynchronous background task dispatching on mobile.", "[1]\nThe user notes that Kotlin coroutines simplify mobile asynchronous tasks.\ntech.lang.kotlin, tech.concurrency.coroutines\nKNOWLEDGE")

    add("tech.db.sqlite", {0: "tech.db.sqlite"}, "Tao lưu trữ toàn bộ dữ liệu offline của phần mềm vào cơ sở dữ liệu SQLite cục bộ.", "[1]\nThe user stores all offline application data in a local SQLite database.\n0\nUSERDATA")
    add("tech.db.sqlite", {0: "tech.db.sqlite", 1: "tech.feature.wal"}, "Bật chế độ WAL mode trên SQLite giúp ứng dụng của tao không bị lock bảng khi ghi.", "[1]\nThe user enables SQLite WAL mode to avoid database locking during writes.\n0, 1\nUSERDATA")
    add("tech.db.sqlite", {}, "SQLite memory footprint is minimal and perfect for edge embedded devices.", "[1]\nThe user notes that SQLite has a minimal footprint ideal for edge devices.\ntech.db.sqlite, tech.hardware.edge\nKNOWLEDGE")

    add("tech.db.postgresql", {0: "tech.db.postgresql"}, "Hệ thống máy chủ chính của tao sử dụng cơ sở dữ liệu quan hệ PostgreSQL.", "[1]\nThe user operates PostgreSQL as the main relational database on their server.\n0\nUSERDATA")
    add("tech.db.postgresql", {0: "tech.db.postgresql", 1: "tech.feature.mvcc"}, "PostgreSQL dùng MVCC để đảm bảo tính cô lập giao dịch mà không khóa đọc.", "[1]\nThe user notes that PostgreSQL uses MVCC for transaction isolation without read locks.\n0, 1\nKNOWLEDGE")
    add("tech.db.postgresql", {}, "I configure PostgreSQL connection pooling with PgBouncer for high concurrency.", "[1]\nThe user configures PostgreSQL connection pooling using PgBouncer.\ntech.db.postgresql, tech.tool.pgbouncer\nUSERDATA")

    add("tech.db.redis", {0: "tech.cache.redis"}, "Tao dùng Redis để cache session đăng nhập của người dùng trong bộ nhớ RAM.", "[1]\nThe user caches user login sessions in RAM using Redis.\n0\nUSERDATA")
    add("tech.db.redis", {0: "tech.cache.redis", 1: "tech.pattern.pubsub"}, "Hệ thống thông báo đẩy của tao hoạt động dựa trên cơ chế Pub/Sub của Redis.", "[1]\nThe user implements real-time push notifications using Redis Pub/Sub.\n0, 1\nUSERDATA")

    add("tech.db.duckdb", {0: "tech.db.duckdb"}, "Tao dùng DuckDB để phân tích nhanh các file dữ liệu Parquet hàng triệu dòng trên laptop.", "[1]\nThe user analyzes multi-million row Parquet files locally using DuckDB.\n0, tech.format.parquet\nUSERDATA")
    add("tech.db.duckdb", {}, "DuckDB columnar vector execution engine processes analytic SQL queries extremely fast.", "[1]\nThe user notes that DuckDB vectorized columnar engine accelerates analytic SQL.\ntech.db.duckdb, tech.engine.vectorized\nKNOWLEDGE")

    add("tech.db.clickhouse", {0: "tech.db.clickhouse"}, "Hệ thống logging phân tán của tao lưu trữ dữ liệu thời gian thực vào ClickHouse.", "[1]\nThe user stores real-time distributed logs into ClickHouse database.\n0\nUSERDATA")
    add("tech.db.clickhouse", {}, "ClickHouse delivers outstanding compression ratios for append-only log analytics.", "[1]\nThe user observes high compression ratios with ClickHouse for log storage.\ntech.db.clickhouse, tech.storage.compression\nKNOWLEDGE")

    add("tech.framework.fastapi", {0: "tech.framework.fastapi"}, "Tất cả microservices backend của tao được viết bằng Python FastAPI với Pydantic v2.", "[1]\nThe user builds all backend microservices with Python FastAPI and Pydantic v2.\n0, tech.lib.pydantic\nUSERDATA")
    add("tech.framework.fastapi", {}, "I build asynchronous REST APIs with FastAPI because of automatic OpenAPI documentation.", "[1]\nThe user builds asynchronous REST APIs with FastAPI for its OpenAPI generation.\ntech.framework.fastapi, tech.protocol.openapi\nUSERDATA")

    add("tech.framework.axum", {0: "tech.framework.axum"}, "Web server của tao được viết bằng framework Axum chạy trên nền tảng Tokio của Rust.", "[1]\nThe user writes their web server using Axum framework powered by Rust Tokio.\n0, tech.lang.rust\nUSERDATA")
    add("tech.framework.axum", {}, "Axum provides modular routing with zero-cost type-safe extractors in Rust.", "[1]\nThe user notes that Axum provides zero-cost type-safe routing in Rust.\ntech.framework.axum, tech.lang.rust\nKNOWLEDGE")

    add("tech.infra.docker", {0: "tech.tool.docker"}, "Tao luôn đóng gói tất cả ứng dụng vào container Docker trước khi deploy lên máy chủ.", "[1]\nThe user always containerizes applications with Docker before server deployment.\n0\nUSERDATA")
    add("tech.infra.docker", {0: "tech.tool.docker", 1: "tech.tool.docker_compose"}, "Cụm service local của tao được quản lý và khởi chạy bằng Docker Compose.", "[1]\nThe user manages local multi-container services with Docker Compose.\n0, 1\nUSERDATA")

    add("tech.infra.linux_arch", {0: "tech.os.arch_linux"}, "Hệ điều hành chính trên máy bàn làm việc của tao là Arch Linux dạng rolling release.", "[1]\nThe user runs Arch Linux as their primary rolling-release desktop operating system.\n0\nENVIRONMENT")
    add("tech.infra.linux_arch", {0: "tech.os.arch_linux", 1: "tech.shell.zsh"}, "Trên máy Arch Linux tao sử dụng zsh kết hợp Powerlevel10k làm shell mặc định.", "[1]\nThe user uses zsh shell with Powerlevel10k theme on Arch Linux.\n0, 1\nENVIRONMENT")

    add("tech.infra.linux_ubuntu", {0: "tech.os.ubuntu"}, "Máy chủ VPS ở nước ngoài của tao đang chạy hệ điều hành Ubuntu 24.04 LTS.", "[1]\nThe user hosts their remote VPS server on Ubuntu 24.04 LTS.\n0\nENVIRONMENT")
    add("tech.infra.linux_ubuntu", {}, "I configure systemd service units to maintain daemon processes on Ubuntu servers.", "[1]\nThe user configures systemd units for managing daemon processes on Ubuntu.\ntech.os.ubuntu, tech.tool.systemd\nUSERDATA")

    add("tech.ai.llm_lora", {0: "tech.ai.lora"}, "Tao thường áp dụng kỹ thuật LoRA để finetune các mô hình ngôn ngữ nhỏ trên card GPU 4GB.", "[1]\nThe user applies LoRA fine-tuning for small language models on a 4GB GPU.\n0, hardware.gpu.vram_4gb\nUSERDATA")
    add("tech.ai.llm_lora", {}, "Low-Rank Adaptation freezes base weights and trains lightweight low-rank matrices.", "[1]\nThe user notes that LoRA freezes base weights and updates low-rank parameter matrices.\ntech.ai.lora, concept.fine_tuning\nKNOWLEDGE")

    add("tech.ai.cv_yolo", {0: "tech.ai.yolo"}, "Đồ án thị giác máy tính của tao sử dụng mô hình YOLOv11 để phát hiện chướng ngại vật.", "[1]\nThe user uses YOLOv11 object detection model for their computer vision project.\n0, tech.domain.computer_vision\nUSERDATA")
    add("tech.ai.cv_yolo", {}, "I run real-time YOLO vision inference on edge cameras for traffic monitoring.", "[1]\nThe user runs real-time YOLO object detection models on edge cameras.\ntech.ai.yolo, tech.hardware.camera\nUSERDATA")

    add("tech.algo.graph_bfs", {0: "tech.algo.bfs"}, "Tao áp dụng thuật toán BFS lan truyền sóng để tìm đường đi ngắn nhất trên đồ thị nơ-ron.", "[1]\nThe user applies wavefront BFS algorithm to find shortest paths on neural graphs.\n0\nUSERDATA")
    add("tech.algo.graph_bfs", {}, "Breadth-First Search on unweighted graphs guarantees finding the optimal shortest path.", "[1]\nThe user notes that BFS on unweighted graphs guarantees optimal shortest paths.\ntech.algo.bfs, concept.graph_algorithms\nKNOWLEDGE")

    add("tech.algo.btree", {0: "tech.algo.btree"}, "Cấu trúc cây B-tree cân bằng giúp giảm thiểu số lần đọc ghi đĩa khi truy vấn bản ghi.", "[1]\nThe user notes that balanced B-tree structures minimize disk I/O during queries.\n0, tech.storage.disk\nKNOWLEDGE")
    add("tech.algo.btree", {}, "B-trees maintain sorted keys and high branching factor for external memory indexing.", "[1]\nThe user notes that B-trees keep sorted keys with high fanout for disk indexing.\ntech.algo.btree, tech.data_structure.tree\nKNOWLEDGE")

    add("tech.network.http2", {0: "tech.protocol.http2"}, "Giao thức HTTP/2 sử dụng cơ chế multiplexing để gộp nhiều request trên cùng một socket TCP.", "[1]\nThe user notes that HTTP/2 utilizes multiplexing across a single TCP socket.\n0, tech.network.tcp\nKNOWLEDGE")
    add("tech.network.http2", {}, "HTTP/2 binary framing replaces text-based headers and prevents head-of-line blocking.", "[1]\nThe user notes that HTTP/2 binary framing eliminates head-of-line blocking.\ntech.protocol.http2, tech.network.framing\nKNOWLEDGE")

    add("tech.network.websocket", {0: "tech.protocol.websocket"}, "Tao sử dụng kết nối WebSocket song công toàn phần để truyền âm thanh thời gian thực.", "[1]\nThe user uses full-duplex WebSocket connections for real-time audio streaming.\n0, feature.audio_stream\nUSERDATA")
    add("tech.network.websocket", {}, "WebSocket protocol establishes persistent bidirectional communication after HTTP handshake.", "[1]\nThe user notes that WebSocket establishes persistent bidirectional communication.\ntech.protocol.websocket, concept.networking\nKNOWLEDGE")

    add("tech.project.paa", {0: "project.paa"}, "Dự án cá nhân trọng tâm hiện nay của tao là trợ lý ảo đồng hành Project PAA.", "[1]\nThe user is building their main personal project named Project PAA assistant.\n0\nUSERDATA")
    add("tech.project.paa", {0: "project.paa", 1: "tech.ai.gatekeeper"}, "Tao vừa hoàn thiện module Gatekeeper phân loại ký ức cho Project PAA.", "[1]\nThe user finalized the memory Gatekeeper module for Project PAA.\n0, 1\nUSERDATA")
    add("tech.project.paa", {0: "project.paa"}, "I am currently optimizing the multi-tier memory vault inside Project PAA.", "[1]\nThe user is optimizing the multi-tier memory vault in Project PAA.\n0, tech.vault.memory\nUSERDATA")

    add("tech.project.datalake", {0: "project.datalake"}, "Dự án DataLake Engine của tao xử lý việc gom và chuẩn hóa log phân tán từ 50 cụm server.", "[1]\nThe user develops DataLake Engine for distributed log aggregation across 50 clusters.\n0\nUSERDATA")
    add("tech.project.datalake", {}, "I am scaling DataLake Engine pipeline to ingest high-frequency IoT telemetry.", "[1]\nThe user is scaling DataLake Engine pipeline to ingest IoT telemetry data.\nproject.datalake, tech.domain.iot\nUSERDATA")

    add("tech.project.aerobot", {0: "project.aerobot"}, "Dự án AeroBot của tao tập trung lập trình quỹ đạo tự động định vị cho drone không người lái.", "[1]\nThe user develops autonomous drone trajectory navigation in AeroBot project.\n0, tech.robotics.drone\nUSERDATA")
    add("tech.project.aerobot", {}, "I program real-time visual-inertial odometry algorithms inside AeroBot.", "[1]\nThe user programs real-time visual-inertial odometry in AeroBot.\nproject.aerobot, tech.algo.odometry\nUSERDATA")

    add("tech.project.trading_bot", {0: "project.trading_agent"}, "Tao đang backtest thuật toán giao dịch định lượng cho dự án TradingAgent.", "[1]\nThe user is backtesting quantitative algorithms for the TradingAgent project.\n0, domain.finance.quant\nUSERDATA")
    add("tech.project.trading_bot", {}, "My TradingAgent utilizes order-book imbalance signals to execute spot trades.", "[1]\nThe user develops TradingAgent utilizing order-book imbalance signals for trades.\nproject.trading_agent, finance.order_book\nUSERDATA")

    # --- 2. FOOD LIKES & DISLIKES & ALLERGIES (20 buckets) ---
    add("food.dislike.scallions", {0: "preference.dislike.scallions"}, "Tao cực kỳ ghét ăn hành lá, đi ăn phở hay bún lúc nào cũng phải nhắc không hành.", "[1]\nThe user strongly dislikes scallions and asks dishes to be served without them.\n0\nUSERDATA")
    add("food.dislike.scallions", {0: "preference.dislike.scallions", 1: "preference.dislike.onions"}, "Tao không ăn được cả hành lá lẫn hành tây vì mùi hăng cay của chúng.", "[1]\nThe user avoids scallions and onions due to their pungent smell.\n0, 1\nUSERDATA")
    add("food.dislike.scallions", {}, "I strictly request noodle restaurants to exclude chopped scallions from my bowl.", "[1]\nThe user requests restaurants to exclude scallions from their noodles.\npreference.dislike.scallions, habit.diet\nUSERDATA")
    add("food.dislike.scallions", {}, "ネギと玉ねぎが本当に大嫌いで、どんな料理に入っていても絶対に食べません。", "[1]\nThe user strongly dislikes scallions and onions in any dish.\npreference.dislike.scallions, preference.dislike.onions\nUSERDATA")

    add("food.dislike.cilantro", {0: "preference.dislike.cilantro"}, "Tao bị đột biến gen khiến rau mùi tàu và ngò rí có mùi vị kinh khủng như xà phòng.", "[1]\nThe user perceives cilantro as tasting like soap due to a genetic trait.\n0\nUSERDATA")
    add("food.dislike.cilantro", {}, "I despise cilantro in my food because it tastes overwhelmingly soapy to me.", "[1]\nThe user despises cilantro because it tastes soapy.\npreference.dislike.cilantro, diet.taste\nUSERDATA")

    add("food.dislike.fish_mint", {0: "preference.dislike.fish_mint"}, "Tao không thể nuốt nổi rau diếp cá, ngửi thấy mùi tanh là buồn nôn lập tức.", "[1]\nThe user cannot stand fish mint herb due to its unpleasant fishy smell.\n0\nUSERDATA")
    add("food.dislike.fish_mint", {}, "I avoid eating Vietnamese fish mint leaves under all circumstances.", "[1]\nThe user completely avoids eating Vietnamese fish mint leaves.\npreference.dislike.fish_mint\nUSERDATA")

    add("food.dislike.bitter_melon", {0: "preference.dislike.bitter_melon"}, "Khẩu vị của tao ghét cay ghét đắng món mướp đắng khổ qua nhồi thịt.", "[1]\nThe user strongly dislikes eating bitter melon dishes.\n0\nUSERDATA")
    add("food.dislike.bitter_melon", {}, "I cannot tolerate the strong bitter taste of cooked bitter gourd.", "[1]\nThe user cannot tolerate the strong bitter taste of bitter gourd.\npreference.dislike.bitter_melon\nUSERDATA")

    add("food.dislike.durian", {0: "preference.dislike.durian"}, "Tao không tài nào chịu nổi mùi sầu riêng, chỉ cần ngửi từ xa là nhức hết đầu.", "[1]\nThe user cannot tolerate the strong odor of durian fruit.\n0\nUSERDATA")
    add("food.dislike.durian", {}, "I have a strong aversion to durian fruit and cannot stand its pungent smell.", "[1]\nThe user has an aversion to durian fruit due to its pungent smell.\npreference.dislike.durian\nUSERDATA")

    add("food.dislike.shrimp_paste", {0: "preference.dislike.shrimp_paste"}, "Đi ăn bún đậu tao chỉ chấm nước mắm ớt chứ tuyệt đối không bao giờ chấm mắm tôm.", "[1]\nThe user eats noodle tofu with fish sauce and strictly avoids shrimp paste.\n0, food.bun_dau\nUSERDATA")
    add("food.dislike.shrimp_paste", {}, "I strongly dislike fermented shrimp paste because of its intense pungent odor.", "[1]\nThe user strongly dislikes fermented shrimp paste due to its pungent odor.\npreference.dislike.shrimp_paste\nUSERDATA")

    add("food.dislike.mushrooms", {0: "preference.dislike.mushrooms"}, "Tao ghét kết cấu dai nhớt của các loại nấm trong các món xào và lẩu.", "[1]\nThe user dislikes the slimy texture of mushrooms in stir-fries and hotpots.\n0\nUSERDATA")
    add("food.dislike.mushrooms", {}, "I refuse to eat any culinary mushrooms due to their spongy texture.", "[1]\nThe user refuses to eat culinary mushrooms due to their texture.\npreference.dislike.mushrooms\nUSERDATA")

    add("food.dislike.celery", {0: "preference.dislike.celery"}, "Cần tây xào thịt bò tao chỉ ăn thịt chứ gạt hết phần cần tây ra ngoài đĩa.", "[1]\nThe user avoids eating celery and leaves it aside when eating beef stir-fry.\n0\nUSERDATA")
    add("food.dislike.celery", {}, "I really dislike raw or cooked celery because of its overwhelming fibrous aroma.", "[1]\nThe user dislikes celery because of its strong fibrous aroma.\npreference.dislike.celery\nUSERDATA")

    add("food.allergy.seafood", {0: "allergy.seafood"}, "Cơ địa của tao bị dị ứng hải sản tôm cua rất nặng, ăn phải là nổi mề đay ngứa ngáy.", "[1]\nThe user suffers from a severe allergy to seafood such as shrimp and crab.\n0\nUSERDATA")
    add("food.allergy.seafood", {0: "allergy.seafood", 1: "medical.severity.high"}, "Bác sĩ khuyến cáo tao phải tuyệt đối kiêng đồ biển vì dị ứng sốc phản vệ.", "[1]\nThe user must avoid seafood due to physician warnings regarding anaphylaxis.\n0, 1\nUSERDATA")
    add("food.allergy.seafood", {}, "I have a diagnosed shellfish allergy and carry an epinephrine autoinjector.", "[1]\nThe user has a diagnosed shellfish allergy and carries an autoinjector.\nallergy.seafood, medical.emergency\nUSERDATA")
    add("food.allergy.seafood", {}, "Je déteste les crevettes et les crabes car ils me rendent gravement malade.", "[1]\nThe user avoids shrimps and crabs due to severe allergic illness.\nallergy.seafood, preference.dislike\nUSERDATA")

    add("food.allergy.peanut", {0: "allergy.peanut"}, "Tao bị dị ứng lạc đậu phộng từ bé, chỉ cần một mảnh nhỏ dính vào đồ ăn là khó thở.", "[1]\nThe user has had a severe peanut allergy since childhood causing breathing issues.\n0\nUSERDATA")
    add("food.allergy.peanut", {}, "I must ensure all bakery products are entirely peanut-free due to my allergy.", "[1]\nThe user requires all bakery foods to be peanut-free due to severe allergy.\nallergy.peanut, diet.safety\nUSERDATA")

    add("food.allergy.dairy", {0: "allergy.lactose"}, "Hệ tiêu hóa của tao bất dung nạp lactose nên không thể uống sữa bò tươi truyền thống.", "[1]\nThe user is lactose intolerant and cannot consume traditional cow milk.\n0\nUSERDATA")
    add("food.allergy.dairy", {}, "I strictly substitute dairy milk with unsweetened oat or almond milk.", "[1]\nThe user substitutes dairy milk with oat or almond milk due to intolerance.\nallergy.lactose, preference.diet.oat_milk\nUSERDATA")

    add("food.diet.vegan", {0: "preference.diet.vegan"}, "Tao tuân thủ chế độ ăn thuần chay lành mạnh không sử dụng bất kỳ chế phẩm động vật nào.", "[1]\nThe user adheres to a strict vegan diet without any animal products.\n0\nUSERDATA")
    add("food.diet.vegan", {}, "I have been following a whole-food plant-based vegan lifestyle for two years.", "[1]\nThe user has followed a whole-food plant-based vegan lifestyle for two years.\npreference.diet.vegan, habit.lifestyle\nUSERDATA")

    add("food.like.bun_bo_hue", {0: "preference.food.bun_bo_hue"}, "Món ăn sáng khoái khẩu nhất của tao vào cuối tuần là một tô bún bò Huế đầy đủ nhiều ớt.", "[1]\nThe user loves having spicy Bun Bo Hue noodle soup for weekend breakfast.\n0, habit.breakfast\nUSERDATA")
    add("food.like.bun_bo_hue", {}, "Bun Bo Hue is my absolute favorite Vietnamese noodle soup with rich broth.", "[1]\nThe user considers Bun Bo Hue their favorite Vietnamese noodle soup.\npreference.food.bun_bo_hue, preference.likes\nUSERDATA")

    add("food.like.pho_bo", {0: "preference.food.pho_bo"}, "Sáng mùa đông Hà Nội tao thích nhất là ngồi ăn bát phở bò tái lăn nóng hổi.", "[1]\nThe user enjoys eating hot Hanoi stir-fried beef pho on winter mornings.\n0, location.hanoi\nUSERDATA")
    add("food.like.pho_bo", {}, "I love authentic traditional Hanoi beef pho served with fresh lime.", "[1]\nThe user loves traditional Hanoi beef noodle soup with fresh lime.\npreference.food.pho_bo, preference.likes\nUSERDATA")

    # --- 3. DRINKS & BEVERAGES (15 buckets) ---
    add("drink.like.matcha", {0: "preference.tea.matcha"}, "Thức uống mỗi buổi chiều của tao luôn là một ly trà xanh matcha latte đá ít đường.", "[1]\nThe user drinks iced matcha latte with low sugar every afternoon.\n0\nUSERDATA")
    add("drink.like.matcha", {0: "preference.tea.matcha", 1: "brand.morihan"}, "Tao đặc biệt thích dùng bột trà matcha Uji Morihan nguyên chất nhập từ Nhật.", "[1]\nThe user prefers using genuine Morihan Uji matcha green tea powder from Japan.\n0, 1\nUSERDATA")
    add("drink.like.matcha", {}, "毎週末、大学の近くの小川珈琲店でアイス抹茶ラテを注文して本を読むのが好きです。", "[1]\nThe user enjoys drinking iced matcha latte while reading books at Ogawa Coffee near campus.\npreference.tea.matcha, habit.reading\nUSERDATA")

    add("drink.like.cold_brew", {0: "preference.coffee.cold_brew"}, "Mùa hè tao hay tự ủ một bình cà phê cold brew trong tủ lạnh để uống dần mỗi sáng.", "[1]\nThe user brews cold brew coffee in the fridge for daily morning drinks.\n0, habit.morning\nUSERDATA")
    add("drink.like.cold_brew", {}, "I start every productive workday with a large glass of smooth cold brew coffee.", "[1]\nThe user begins workdays with a glass of smooth cold brew coffee.\npreference.coffee.cold_brew, habit.work\nUSERDATA")

    add("drink.like.oolong", {0: "preference.tea.oolong"}, "Mỗi khi cần thư giãn tao đều tự pha một ấm trà ô long Alishan núi cao nóng hổi.", "[1]\nThe user brews hot high-mountain Alishan oolong tea when relaxing.\n0\nUSERDATA")
    add("drink.like.oolong", {}, "High mountain Alishan oolong tea is my favorite beverage for evening meditation.", "[1]\nThe user enjoys high-mountain Alishan oolong tea during evening meditation.\npreference.tea.oolong, habit.evening\nUSERDATA")

    add("drink.like.coconut", {0: "preference.drink.coconut_water"}, "Những ngày trời nắng gắt tao rất thích uống nước dừa xiêm tươi ướp lạnh nguyên quả.", "[1]\nThe user enjoys drinking chilled fresh coconut water on hot sunny days.\n0\nUSERDATA")
    add("drink.like.coconut", {}, "Fresh young coconut water is my go-to post-workout natural hydration drink.", "[1]\nThe user uses fresh coconut water for post-workout hydration.\npreference.drink.coconut_water, habit.fitness\nUSERDATA")

    add("drink.like.chamomile", {0: "preference.tea.chamomile"}, "Trước khi đi ngủ khoảng một tiếng tao thường uống một tách trà hoa cúc ấm cho dễ ngủ.", "[1]\nThe user drinks a warm cup of chamomile tea one hour before bedtime to aid sleep.\n0, habit.sleep\nUSERDATA")
    add("drink.like.chamomile", {}, "Warm chamomile tea with a teaspoon of wildflower honey helps me relax at night.", "[1]\nThe user drinks chamomile tea with wildflower honey to relax at night.\npreference.tea.chamomile, habit.evening\nUSERDATA")

    add("drink.dislike.soda", {0: "preference.dislike.soda"}, "Tao tuyệt đối không bao giờ uống nước ngọt có ga vì quá nhiều đường hóa học có hại.", "[1]\nThe user strictly avoids drinking sugary carbonated sodas.\n0\nUSERDATA")
    add("drink.dislike.soda", {}, "I avoid all carbonated soft drinks to maintain healthy blood glucose levels.", "[1]\nThe user avoids carbonated soft drinks to maintain healthy glucose levels.\npreference.dislike.soda, habit.health\nUSERDATA")

    add("drink.dislike.alcohol", {0: "preference.dislike.alcohol"}, "Cơ địa của tao không dung nạp được cồn nên tao không bao giờ uống rượu bia trong các buổi tiệc.", "[1]\nThe user does not tolerate alcohol and avoids beer and wine at parties.\n0\nUSERDATA")
    add("drink.dislike.alcohol", {}, "I maintain a completely alcohol-free lifestyle due to personal preference and health.", "[1]\nThe user maintains an alcohol-free lifestyle for health reasons.\npreference.dislike.alcohol, habit.lifestyle\nUSERDATA")

    # --- 4. HARDWARE WORKSTATIONS & PERIPHERALS (15 buckets) ---
    add("hardware.gpu.rtx2050", {0: "hardware.gpu.rtx2050"}, "Laptop của tao được trang bị card đồ họa Nvidia GeForce RTX 2050 với 4GB VRAM.", "[1]\nThe user operates a laptop equipped with an Nvidia RTX 2050 4GB GPU.\n0, environment.workstation\nENVIRONMENT")
    add("hardware.gpu.rtx2050", {}, "I use an RTX 2050 mobile GPU to run quantized 4-bit language models locally.", "[1]\nThe user uses an RTX 2050 mobile GPU for running quantized local models.\nhardware.gpu.rtx2050, tech.ai.local_llm\nENVIRONMENT")

    add("hardware.gpu.rtx4090", {0: "hardware.gpu.rtx4090"}, "Máy bàn trạm làm việc ở nhà tao lắp card khủng RTX 4090 24GB để chuyên finetune mô hình AI.", "[1]\nThe user desktop workstation is equipped with an RTX 4090 24GB GPU for AI fine-tuning.\n0, environment.workstation\nENVIRONMENT")
    add("hardware.gpu.rtx4090", {}, "Mon ordinateur portable dispose d'une carte graphique RTX 4090 pour le rendu 3D.", "[1]\nThe user operates a laptop equipped with an RTX 4090 GPU for 3D rendering.\nhardware.gpu.rtx4090, environment.workstation\nENVIRONMENT")

    add("hardware.gpu.rtx3060", {0: "hardware.gpu.rtx3060"}, "Dàn PC văn phòng của tao đang chạy card đồ họa RTX 3060 phiên bản 12GB VRAM.", "[1]\nThe user runs an RTX 3060 12GB graphics card on their office PC.\n0, environment.workstation\nENVIRONMENT")
    add("hardware.gpu.rtx3060", {}, "The 12GB VRAM on my RTX 3060 allows me to comfortably run medium vision models.", "[1]\nThe user uses an RTX 3060 12GB GPU to run vision models comfortably.\nhardware.gpu.rtx3060, environment.workstation\nENVIRONMENT")

    add("hardware.cpu.ryzen9", {0: "hardware.cpu.ryzen9"}, "Bộ vi xử lý chính trong case máy tính của tao là con chip AMD Ryzen 9 7950X 16 nhân 32 luồng.", "[1]\nThe user desktop is powered by an AMD Ryzen 9 7950X 16-core processor.\n0, environment.workstation\nENVIRONMENT")
    add("hardware.cpu.ryzen9", {}, "My compilation workstation runs an AMD Ryzen 9 7950X for fast parallel code builds.", "[1]\nThe user uses an AMD Ryzen 9 7950X CPU for fast parallel compilation.\nhardware.cpu.ryzen9, environment.workstation\nENVIRONMENT")

    add("hardware.chip.apple_m", {0: "hardware.chip.apple_m2"}, "Chiếc laptop MacBook của tao chạy chip Apple M2 Max với bộ nhớ hợp nhất 32GB RAM.", "[1]\nThe user MacBook runs on an Apple M2 Max chip with 32GB unified memory.\n0, environment.workstation\nENVIRONMENT")
    add("hardware.chip.apple_m", {}, "I use an M2 Max MacBook Pro for mobile on-the-go software engineering.", "[1]\nThe user uses an Apple M2 Max MacBook Pro for software development on the go.\nhardware.chip.apple_m2, environment.workstation\nENVIRONMENT")

    add("hardware.monitor.dual", {0: "hardware.monitor.dual_4k"}, "Bàn làm việc của tao bố trí cặp màn hình Dell UltraSharp 27 inch độ phân giải 4K.", "[1]\nThe user workspace features dual 27-inch Dell UltraSharp 4K monitors.\n0, environment.workspace\nENVIRONMENT")
    add("hardware.monitor.dual", {}, "My workspace setup incorporates dual 4K monitors mounted on pneumatic arms.", "[1]\nThe user setup features dual 4K displays mounted on ergonomic monitor arms.\nhardware.monitor.dual_4k, environment.workspace\nENVIRONMENT")

    add("hardware.monitor.ultrawide", {0: "hardware.monitor.ultrawide"}, "Tao sử dụng một màn hình cong ultrawide 34 inch tỷ lệ 21:9 để chia ba cửa sổ code.", "[1]\nThe user uses a 34-inch curved ultrawide monitor for split-window coding.\n0, environment.workspace\nENVIRONMENT")
    add("hardware.monitor.ultrawide", {}, "A 34-inch ultrawide display gives me plenty of screen real estate for multi-editor tiling.", "[1]\nThe user utilizes a 34-inch ultrawide display for multi-window development.\nhardware.monitor.ultrawide, environment.workspace\nENVIRONMENT")

    add("hardware.keyboard.mechanical", {0: "hardware.keyboard.mechanical"}, "Bàn phím cơ chính của tao dùng switch linear bôi trơn Krytox cho cảm giác gõ êm mượt.", "[1]\nThe user uses a custom mechanical keyboard with lubed linear switches.\n0, environment.workspace\nENVIRONMENT")
    add("hardware.keyboard.mechanical", {}, "I built a custom split mechanical keyboard with tactile switches for ergonomic typing.", "[1]\nThe user built a custom split ergonomic keyboard with tactile switches.\nhardware.keyboard.split_mechanical, environment.workspace\nENVIRONMENT")

    add("hardware.audio.studio", {0: "hardware.audio.studio_monitors"}, "Góc làm việc của tao có đặt cặp loa kiểm âm phòng thu JBL để nghe nhạc chất lượng cao.", "[1]\nThe user workspace includes JBL studio monitor speakers for audio playback.\n0, environment.workspace\nENVIRONMENT")
    add("hardware.audio.studio", {}, "I equipped my desk with calibrated studio monitors for acoustic neutrality.", "[1]\nThe user equipped their desk with calibrated studio monitor speakers.\nhardware.audio.studio_monitors, environment.workspace\nENVIRONMENT")

    add("hardware.chair.ergonomic", {0: "hardware.furniture.ergonomic_chair"}, "Tao đầu tư chiếc ghế công thái học Herman Miller Aeron để ngồi làm việc không bị đau lưng.", "[1]\nThe user uses a Herman Miller Aeron ergonomic chair to prevent back pain.\n0, environment.workspace\nENVIRONMENT")
    add("hardware.chair.ergonomic", {}, "An ergonomic mesh chair with lumbar support is essential for my long coding sessions.", "[1]\nThe user uses an ergonomic mesh chair with lumbar support for long coding hours.\nhardware.furniture.ergonomic_chair, environment.workspace\nENVIRONMENT")

    # --- 5. RESIDENCES & LIVING SPACES (10 buckets) ---
    add("env.residence.hanoi_caugiay", {0: "location.hanoi.cau_giay"}, "Hiện tại tao đang thuê một căn hộ chung cư mini ở khu vực quận Cầu Giấy Hà Nội.", "[1]\nThe user currently rents an apartment in Cau Giay district, Hanoi.\n0, residence.apartment\nENVIRONMENT")
    add("env.residence.hanoi_caugiay", {}, "My current rental apartment is located near Cau Giay district in Hanoi.", "[1]\nThe user rental apartment is located in Cau Giay district, Hanoi.\nlocation.hanoi.cau_giay, residence.apartment\nENVIRONMENT")

    add("env.residence.hcmc_d1", {0: "location.hcmc.district1"}, "Tao vừa chuyển vào sống tại một căn phòng trọ yên tĩnh ở trung tâm Quận 1 Thành phố Hồ Chí Minh.", "[1]\nThe user moved into a quiet rental room in District 1, Ho Chi Minh City.\n0, residence.rental_room\nENVIRONMENT")
    add("env.residence.hcmc_d1", {}, "I live in a rented studio apartment in downtown District 1 of Ho Chi Minh City.", "[1]\nThe user resides in a studio apartment in District 1, Ho Chi Minh City.\nlocation.hcmc.district1, residence.studio\nENVIRONMENT")

    add("env.residence.westlake", {0: "location.hanoi.west_lake"}, "Căn hộ của tao có ban công nhìn thẳng ra toàn cảnh hồ Tây rất thoáng đãng.", "[1]\nThe user apartment features a balcony with a panoramic view of West Lake.\n0, residence.apartment\nENVIRONMENT")
    add("env.residence.westlake", {}, "I live near West Lake in Hanoi where I can enjoy fresh lake breezes.", "[1]\nThe user lives near West Lake in Hanoi.\nlocation.hanoi.west_lake, residence.apartment\nENVIRONMENT")

    add("env.residence.dorm", {0: "residence.university_dorm"}, "Kỳ học này tao đang ở trong ký túc xá sinh viên khu B của trường đại học.", "[1]\nThe user is residing in dormitory building B on the university campus.\n0, location.campus\nENVIRONMENT")
    add("env.residence.dorm", {}, "I stay in a university campus dormitory room shared with two classmates.", "[1]\nThe user stays in a university campus dormitory room.\nresidence.university_dorm, social.roommates\nENVIRONMENT")

    # --- 6. PET COMPANIONS (10 buckets) ---
    add("pet.cat.pixel", {0: "pet.cat.pixel"}, "Con mèo Pixel lông trắng của tao hôm nay vừa tròn hai tuổi.", "[1]\nThe user white cat Pixel celebrated its second birthday today.\n0, milestone.birthday\nUSERDATA")
    add("pet.cat.pixel", {0: "pet.cat.pixel", 1: "health.vet"}, "Sáng nay tao vừa đưa mèo Pixel đi tiêm phòng định kỳ ở trạm thú y.", "[1]\nThe user took their cat Pixel for a routine vaccination at the vet.\n0, 1\nUSERDATA")
    add("pet.cat.pixel", {}, "うちの猫のPixelは窓辺のクッションの上で昼寝するのが一番のお気に入りです。", "[1]\nThe user's cat Pixel loves napping on a window cushion at home.\npet.cat.pixel, user.home\nUSERDATA")

    add("pet.cat.bong", {0: "pet.cat.bong"}, "Bé mèo con ba tháng tuổi tên Bông ở nhà tao rất thích đuổi bắt chuột bông.", "[1]\nThe user three-month-old kitten Bong loves chasing plush toy mice.\n0, pet.behavior\nUSERDATA")
    add("pet.cat.bong", {}, "うちの子猫のBongは毎朝6時に起きて私のベッドの上で鳴きます。", "[1]\nThe user's kitten Bong wakes up at 6:00 AM every morning on the bed.\npet.cat.bong, habit.morning\nUSERDATA")

    add("pet.dog.mochi", {0: "pet.dog.mochi"}, "Chú chó Shiba tên Mochi của tao cực kỳ hiếu động, chiều nào cũng đòi dắt đi dạo.", "[1]\nThe user energetic Shiba dog Mochi requires daily afternoon walks.\n0, habit.walking\nUSERDATA")
    add("pet.dog.mochi", {}, "My Shiba Inu dog Mochi loves playing fetch with tennis balls at the park.", "[1]\nThe user Shiba Inu dog Mochi enjoys playing fetch with tennis balls in the park.\npet.dog.mochi, habit.play\nUSERDATA")

    add("pet.dog.milo", {0: "pet.dog.milo"}, "Chú chó Corgi chân ngắn Milo ở nhà tao rất phàm ăn và thích được gãi bụng.", "[1]\nThe user short-legged Corgi Milo has a hearty appetite and likes belly rubs.\n0, pet.trait\nUSERDATA")
    add("pet.dog.milo", {}, "My Corgi puppy Milo always greets me enthusiastically at the front door.", "[1]\nThe user Corgi puppy Milo always welcomes them enthusiastically at the door.\npet.dog.milo, habit.routine\nUSERDATA")

    add("pet.bird.kiki", {0: "pet.bird.kiki"}, "Chú vẹt xanh đuôi dài Kiki của tao đã bắt đầu học nói được vài từ chào hỏi đơn giản.", "[1]\nThe user green parrot Kiki has begun learning simple greeting words.\n0, pet.skill\nUSERDATA")
    add("pet.bird.kiki", {}, "My pet parrot Kiki loves eating fresh sunflower seeds directly from my hand.", "[1]\nThe user pet parrot Kiki enjoys eating sunflower seeds from their hand.\npet.bird.kiki, pet.diet\nUSERDATA")

    # --- 7. LIFESTYLE, FITNESS & HABITS (15 buckets) ---
    add("lifestyle.routine.morning_run", {0: "activity.running"}, "Mỗi buổi sáng đúng năm rưỡi tao đều dậy chạy bộ năm cây số quanh hồ Tây.", "[1]\nThe user runs five kilometers around West Lake every morning at 5:30 AM.\n0, habit.morning\nUSERDATA")
    add("lifestyle.routine.morning_run", {}, "I jog five kilometers every sunrise to clear my mind and stay fit.", "[1]\nThe user jogs five kilometers every sunrise for physical fitness and mental clarity.\nactivity.running, habit.morning\nUSERDATA")

    add("lifestyle.routine.night_owl", {0: "habit.sleep.night_owl"}, "Tao có thói quen làm việc khuya đến ba giờ sáng mới đi ngủ vì ban đêm rất yên tĩnh.", "[1]\nThe user habitually works late until 3:00 AM to take advantage of nocturnal quiet.\n0, lifestyle.routine\nUSERDATA")
    add("lifestyle.routine.night_owl", {}, "I operate most productively as a night owl working into early morning hours.", "[1]\nThe user is a night owl who works most productively during early morning hours.\nhabit.sleep.night_owl, user.lifestyle\nUSERDATA")

    add("lifestyle.routine.gym", {0: "activity.gym_workout"}, "Tao đi tập thể hình nâng tạ tại phòng gym bốn buổi mỗi tuần vào các ngày chẵn.", "[1]\nThe user works out at the gym with weight training four days a week.\n0, schedule.fitness\nUSERDATA")
    add("lifestyle.routine.gym", {}, "Consistent strength training at the gym four days a week is part of my routine.", "[1]\nThe user practices strength training at the gym four days a week.\nactivity.gym_workout, lifestyle.routine\nUSERDATA")

    add("lifestyle.music.instrumental", {0: "preference.music.instrumental"}, "Mỗi khi ngồi tập trung viết code tao luôn bật các bản nhạc hòa tấu không lời nhẹ nhàng.", "[1]\nThe user listens to relaxing instrumental music while writing code.\n0, habit.coding\nUSERDATA")
    add("lifestyle.music.instrumental", {}, "I stream ambient instrumental music in the background to sustain deep focus.", "[1]\nThe user streams ambient instrumental music in the background for deep focus.\npreference.music.instrumental, habit.focus\nUSERDATA")

    add("lifestyle.hobby.reading", {0: "hobby.reading_scifi"}, "Trước khi đi ngủ tao thường đọc sách tiểu thuyết khoa học viễn tưởng khoảng 30 phút.", "[1]\nThe user reads science fiction novels for thirty minutes before sleeping.\n0, habit.reading\nUSERDATA")
    add("lifestyle.hobby.reading", {}, "I collect hard sci-fi paperbacks and enjoy reading speculative literature.", "[1]\nThe user collects and reads hard science fiction literature.\nhobby.reading_scifi, user.interests\nUSERDATA")

    add("lifestyle.hobby.electronics", {0: "hobby.electronics"}, "Cuối tuần rảnh rỗi tao hay ngồi hàn mạch vi điều khiển ESP32 và cảm biến IoT.", "[1]\nThe user solders ESP32 microcontroller circuits and IoT sensors during weekends.\n0, hardware.iot.esp32\nUSERDATA")
    add("lifestyle.hobby.electronics", {}, "休日はいつも秋葉原の電子街に行ってマイコンボードや電子部品を探すのが趣味です。", "[1]\nThe user enjoys browsing microcontroller boards and electronic parts in Akihabara on weekends.\nhobby.electronics, location.akihabara\nUSERDATA")

    # --- 8. ACADEMIC & CAREER MILESTONES (15 buckets) ---
    add("academic.exam.calculus", {0: "schedule.exam.calculus"}, "Thứ Sáu tuần này lúc tám giờ sáng tao có bài thi môn Giải tích 2 ở phòng B302.", "[1]\nThe user has a Calculus 2 exam on Friday at 8:00 AM in room B302.\n0, schedule.academic\nUSERDATA")
    add("academic.exam.calculus", {}, "I am preparing intensely for my upcoming university Calculus 2 examination.", "[1]\nThe user is preparing for their upcoming university Calculus 2 examination.\nschedule.exam.calculus, schedule.academic\nUSERDATA")

    add("academic.exam.os", {0: "schedule.exam.operating_systems"}, "Thứ Ba tuần tới tao phải thi hết môn Hệ điều hành tại giảng đường C2.", "[1]\nThe user has an Operating Systems final examination next Tuesday in hall C2.\n0, schedule.academic\nUSERDATA")
    add("academic.exam.os", {}, "My university Operating Systems final exam covers virtual memory and process concurrency.", "[1]\nThe user final exam in Operating Systems covers virtual memory and concurrency.\nschedule.exam.operating_systems, schedule.academic\nUSERDATA")

    add("academic.deadline.thesis", {0: "schedule.deadline.thesis"}, "Hạn chót nộp bản thảo luận văn tốt nghiệp thạc sĩ của tao là ngày 15 tháng 11.", "[1]\nThe user master's thesis draft deadline is scheduled for November 15.\n0, schedule.academic\nUSERDATA")
    add("academic.deadline.thesis", {}, "I must submit the final draft of my graduate master thesis before mid November.", "[1]\nThe user must submit their graduate master thesis draft before mid-November.\nschedule.deadline.thesis, schedule.academic\nUSERDATA")

    add("social.friend.alex", {0: "social.contact.alex"}, "Thằng bạn thân Alex vừa rủ tao nộp hồ sơ thực tập vị trí backend engineer tại VinAI.", "[1]\nThe user friend Alex invited them to apply for a backend engineer internship at VinAI.\n0, career.internship\nUSERDATA")
    add("social.friend.alex", {}, "Alex and I are collaborating on an open-source machine vision repository.", "[1]\nThe user is collaborating with friend Alex on an open-source vision repository.\nsocial.contact.alex, project.open_source\nUSERDATA")

    # --- 9. HARD NEGATIVES / NOISE (35 buckets) ---
    add("noise.greeting.casual", {}, "Alo bro có đấy không, đang rảnh không tám chuyện tí chơi?", "NONE")
    add("noise.greeting.casual", {}, "Hello there, hope you are having an amazing Thursday morning!", "NONE")
    add("noise.greeting.casual", {}, "Chào buổi sáng bot ơi, hôm nay tâm trạng của mày thế nào rồi?", "NONE")
    add("noise.greeting.casual", {}, "Bonjour mon ami, comment vas-tu aujourd'hui ?", "NONE")

    add("noise.weather.complaint", {0: "environment.weather"}, "Thời tiết Sài Gòn dạo này thất thường ghê, sáng nắng chang chang chiều lại mưa ngập đường.", "NONE")
    add("noise.weather.complaint", {}, "Trời hôm nay oi bức thật đấy, bật điều hòa 24 độ mà trong phòng vẫn thấy nóng nực.", "NONE")
    add("noise.weather.complaint", {}, "The weather in this city has been so damp and rainy all week long.", "NONE")
    add("noise.weather.complaint", {}, "Il fait tellement mauvais aujourd'hui avec cette pluie constante à Paris.", "NONE")

    add("noise.task.code_python", {0: "tech.lang.python"}, "Viết cho tao một đoạn script Python dùng httpx để download file bất đồng bộ cái, đang cần gấp.", "NONE")
    add("noise.task.code_python", {}, "Can you write a Python function to compute the Fibonacci sequence using memoization?", "NONE")
    add("noise.task.code_python", {}, "Hãy viết một hàm Python để lọc bỏ các phần tử trùng lặp trong một danh sách.", "NONE")
    add("noise.task.code_python", {}, "Pythonでフィボナッチ数を計算する再帰関数を書いてもらえますか？", "NONE")

    add("noise.task.code_sql", {0: "tech.db.sql"}, "Tối ưu giúp tao câu lệnh SQL SELECT này với, đang bị slow query khi JOIN ba bảng lớn.", "NONE")
    add("noise.task.code_sql", {}, "Write an SQL query to find employees with salaries higher than department average.", "NONE")
    add("noise.task.code_sql", {}, "Làm sao để đánh chỉ mục composite index trong PostgreSQL để tăng tốc câu truy vấn này?", "NONE")

    add("noise.task.code_rust", {0: "tech.lang.rust"}, "Can you explain the difference between String and &str in Rust with a quick code example?", "NONE")
    add("noise.task.code_rust", {}, "Viết giúp tao đoạn code Rust minh họa cách dùng smart pointer Arc và Mutex giữa các thread.", "NONE")
    add("noise.task.code_rust", {}, "Peux-tu m'écrire un algorithme de tri rapide en langage C s'il te plaît ?", "NONE")

    add("noise.query.reverse_pet", {0: "pet.cat.pixel"}, "Mày có nhớ con mèo Pixel của tao mấy tuổi rồi không và nó thuộc giống mèo gì nhỉ?", "NONE")
    add("noise.query.reverse_pet", {}, "Do you remember my cat's name in Japanese? 私の猫の名前を覚えていますか？", "NONE")
    add("noise.query.reverse_pet", {}, "Nhắc lại giúp tao xem hôm qua tao kể con mèo cưng của tao đi tiêm ở trạm thú y nào?", "NONE")

    add("noise.query.reverse_food", {0: "preference.dislike.scallions"}, "Hôm nọ tao bảo tao không ăn được món gì mày còn nhớ rõ không hả bot?", "NONE")
    add("noise.query.reverse_food", {}, "Do you recall which vegetables or herbs I told you I dislike in my noodles?", "NONE")
    add("noise.query.reverse_food", {}, "Peux-tu me rappeler quelle est ma boisson préférée pour le petit-déjeuner ?", "NONE")

    add("noise.query.reverse_exam", {0: "schedule.exam.calculus"}, "Ê mày có nhớ sáng mai tao thi môn gì ở phòng nào không nhắc tao cái?", "NONE")
    add("noise.query.reverse_exam", {}, "Do you remember the exact date and location of my university Calculus final exam?", "NONE")

    add("noise.philosophical.musing", {0: "concept.philosophy"}, "Nhiều khi tao nghĩ cuộc đời con người sinh ra rồi cũng cát bụi, cố gắng làm gì cho mệt xác nhờ.", "NONE")
    add("noise.philosophical.musing", {}, "Do you think artificial consciousness could ever truly experience genuine empathy?", "NONE")
    add("noise.philosophical.musing", {}, "Không biết trong vũ trụ bao la vô tận này liệu có nền văn minh nào đang quan sát chúng ta không nhỉ?", "NONE")

    add("noise.hypothetical.fantasy", {0: "finance.wealth"}, "Nếu sau này tao trúng vé số mười tỷ chắc tao mua cả căn biệt thự ở Đà Lạt rồi nghỉ hưu luôn.", "NONE")
    add("noise.hypothetical.fantasy", {}, "If humans could travel faster than light, which planetary system would you explore first?", "NONE")
    add("noise.hypothetical.fantasy", {}, "Giả sử một ngày nào đó cỗ máy thời gian được phát minh thì mày muốn quay về thời đại nào?", "NONE")

    add("noise.transient.traffic", {}, "Sáng nay kẹt xe ngã tư Sở bực hết cả mình, chôn chân gần bốn mươi phút mới qua được ngã tư.", "NONE")
    add("noise.transient.traffic", {}, "Traffic on the interstate this morning was an absolute parking lot due to roadwork.", "NONE")

    add("noise.transient.food_craving", {}, "Tự nhiên giờ này thèm một tô mì tôm hai trứng lòng đào thơm nức mũi ghê gớm.", "NONE")
    add("noise.transient.food_craving", {}, "I am craving some hot crispy French fries with ketchup right about now.", "NONE")

    add("noise.transient.tired_mood", {}, "Hôm nay ngồi nhìn màn hình máy tính cả ngày mỏi hết cả mắt, chắc tắt máy đi ngủ sớm thôi.", "NONE")
    add("noise.transient.tired_mood", {}, "My eyes feel so tired after staring at pull requests all afternoon.", "NONE")

    add("noise.joke.humor", {}, "Người ta bảo chỉ cần có cà phê đậm đặc và mì tôm là coder có thể thức xuyên màn đêm haha.", "NONE")
    add("noise.joke.humor", {}, "Why do programmers prefer dark mode? Because light attracts bugs haha.", "NONE")

    add("noise.trivia.science", {}, "Bot ơi mày có biết ánh sáng từ Mặt Trời mất khoảng bao nhiêu phút để tới được Trái Đất không?", "NONE")
    add("noise.trivia.science", {}, "What is the speed of light in a vacuum measured in meters per second?", "NONE")

    # Generate synthetic permutations across all buckets to reach 500
    # Ensuring EACH BUCKET has at most 5 items!
    # Let's see how many buckets we have:
    print(f"Total defined buckets: {len(raw_buckets)}")

    bucket_counter = Counter()
    dataset: List[Dict[str, Any]] = []

    # First add all curated seeds from raw_buckets
    bucket_keys = list(raw_buckets.keys())
    random.shuffle(bucket_keys)

    for b in bucket_keys:
        items = list(raw_buckets[b])
        random.shuffle(items)
        for tag_map, text, target in items:
            if bucket_counter[b] < 4:
                dataset.append(make_record(tag_map, text, target, b))
                bucket_counter[b] += 1

    # Now systematically expand buckets with unique parameterized variations
    # while strictly enforcing bucket_counter[b] <= 5
    index_variations = [
        # Tech variations
        ("tech.lang.rust", [
            ("Tao vừa viết xong thư viện CLI parse argument bằng Rust rất nhẹ.", "[1]\nThe user developed a lightweight CLI argument parsing library in Rust.\n0, tech.tool.cli\nUSERDATA", {0: "tech.lang.rust"}),
            ("Module xử lý mã hóa file nhị phân của tao được tối ưu hóa bằng Rust SIMD.", "[1]\nThe user optimizes binary encryption modules using Rust SIMD.\n0, tech.feature.simd\nUSERDATA", {0: "tech.lang.rust"}),
        ]),
        ("tech.lang.python", [
            ("Tao đang viết một pipeline xử lý ảnh tự động dùng Python và thư viện Pillow.", "[1]\nThe user is building an automated image pipeline using Python and Pillow.\n0, tech.lib.pillow\nUSERDATA", {0: "tech.lang.python"}),
        ]),
        ("tech.lang.golang", [
            ("Tao vừa deploy microservice định tuyến sự kiện viết bằng Go lên cluster.", "[1]\nThe user deployed an event routing microservice written in Go to the cluster.\n0, tech.infra.cluster\nUSERDATA", {0: "tech.lang.golang"}),
        ]),
        ("tech.lang.cpp", [
            ("Tao viết phần mềm đo xung nhịp CPU bằng C++ kết hợp inline assembly.", "[1]\nThe user develops CPU frequency measurement software in C++ with inline assembly.\n0, tech.hardware.cpu\nUSERDATA", {0: "tech.lang.cpp"}),
        ]),
        ("tech.db.sqlite", [
            ("Database SQLite cục bộ của phần mềm được tao sao lưu tự động mỗi đêm.", "[1]\nThe user automates nightly backups for their local SQLite database.\n0, habit.backup\nUSERDATA", {0: "tech.db.sqlite"}),
        ]),
        ("tech.db.postgresql", [
            ("Tao vừa tạo bảng phân vùng theo ngày trên PostgreSQL để tối ưu dung lượng lưu trữ.", "[1]\nThe user created daily table partitions in PostgreSQL to optimize storage.\n0, tech.db.partitioning\nUSERDATA", {0: "tech.db.postgresql"}),
        ]),
        ("tech.infra.docker", [
            ("Tao dùng multi-stage build trong Dockerfile để thu nhỏ kích thước container xuống còn 20MB.", "[1]\nThe user uses Docker multi-stage builds to reduce container image size to 20MB.\n0, tech.devops.optimization\nUSERDATA", {0: "tech.tool.docker"}),
        ]),
        ("tech.project.paa", [
            ("Hôm nay tao vừa cập nhật giao diện web tương tác thời gian thực cho Project PAA.", "[1]\nThe user updated the real-time interactive web interface for Project PAA.\n0, feature.web_ui\nUSERDATA", {0: "project.paa"}),
            ("Tao đang tích hợp thuật toán phân cụm đồ thị nơ-ron vào Project PAA.", "[1]\nThe user is integrating graph clustering algorithms into Project PAA.\n0, tech.algo.clustering\nUSERDATA", {0: "project.paa"}),
        ]),
        ("food.dislike.scallions", [
            ("Ăn bánh cuốn tao luôn gạt bỏ hành phi và hành tươi sang mép đĩa.", "[1]\nThe user separates fried and fresh scallions when eating steamed rice rolls.\n0, food.banh_cuon\nUSERDATA", {0: "preference.dislike.scallions"}),
        ]),
        ("food.dislike.durian", [
            ("Tao không bao giờ ăn bánh pía sầu riêng vì sợ cái mùi nồng đặc trưng của nó.", "[1]\nThe user avoids durian pia cakes due to their strong characteristic odor.\n0, food.banh_pia\nUSERDATA", {0: "preference.dislike.durian"}),
        ]),
        ("food.allergy.seafood", [
            ("Chỉ cần vô tình ăn phải một miếng chả tôm nhỏ là cổ họng tao ngứa và sưng phù ngay.", "[1]\nThe user experiences immediate throat swelling when eating shrimp products.\n0, medical.allergy_reaction\nUSERDATA", {0: "allergy.seafood"}),
        ]),
        ("drink.like.matcha", [
            ("Tao thích uống matcha đá xay với một lớp kem cheese mặn béo ngậy bên trên.", "[1]\nThe user enjoys blended iced matcha with a salted cheese foam topping.\n0, preference.likes\nUSERDATA", {0: "preference.tea.matcha"}),
        ]),
        ("hardware.gpu.rtx2050", [
            ("Nhiệt độ card RTX 2050 trên laptop của tao khi chạy full load duy trì ở mức 68 độ C.", "[1]\nThe user RTX 2050 mobile GPU maintains a temperature of 68 degrees Celsius under load.\n0, hardware.metric.temperature\nENVIRONMENT", {0: "hardware.gpu.rtx2050"}),
        ]),
        ("hardware.gpu.rtx4090", [
            ("Nguồn máy tính 1200W chuẩn ATX 3.0 của tao được thiết kế riêng cho card RTX 4090.", "[1]\nThe user uses a 1200W ATX 3.0 power supply unit tailored for the RTX 4090.\n0, hardware.psu.1200w\nENVIRONMENT", {0: "hardware.gpu.rtx4090"}),
        ]),
        ("pet.cat.pixel", [
            ("Con mèo Pixel rất thích nằm sưởi nắng sớm bên khung cửa sổ phòng làm việc của tao.", "[1]\nThe user cat Pixel enjoys sunbathing by the workspace window in the early morning.\n0, pet.behavior\nUSERDATA", {0: "pet.cat.pixel"}),
        ]),
        ("lifestyle.routine.morning_run", [
            ("Tao vừa sắm đôi giày chạy bộ đệm êm để chuẩn bị cho giải chạy marathon 10km.", "[1]\nThe user purchased cushioned running shoes in preparation for a 10km marathon.\n0, gear.running_shoes\nUSERDATA", {0: "activity.running"}),
        ]),
        ("academic.exam.calculus", [
            ("Đề thi Giải tích 2 kỳ trước tập trung rất nhiều vào tích phân đường và tích phân mặt.", "[1]\nThe user notes that the previous Calculus 2 exam emphasized line and surface integrals.\n0, academic.topic\nKNOWLEDGE", {0: "schedule.exam.calculus"}),
        ]),
        ("noise.greeting.casual", [
            ("Hey bot, have a peaceful and productive afternoon ahead!", "NONE", {}),
        ]),
        ("noise.weather.complaint", [
            ("Trời Sài Gòn nắng gay gắt thế này ra đường như bước vào lò thiêu.", "NONE", {}),
        ]),
        ("noise.task.code_python", [
            ("Viết giúp tao đoạn code Python dùng regex bóc tách toàn bộ email trong file text.", "NONE", {}),
        ]),
        ("noise.query.reverse_pet", [
            ("Mày có nhớ hôm nọ tao bảo con mèo Pixel ở nhà tao nặng mấy cân không?", "NONE", {0: "pet.cat.pixel"}),
        ]),
    ]

    for b, var_list in index_variations:
        for text, target, tag_map in var_list:
            if bucket_counter[b] < 5:
                dataset.append(make_record(tag_map, text, target, b))
                bucket_counter[b] += 1

    # Now, if we need more distinct items to reach 500, we add new unique micro-buckets!
    # Let's generate unique micro-buckets each having 1 to 3 items until dataset reaches exactly 500
    micro_idx = 1
    languages_pool = ["Vietnamese", "Code-switching", "Pure English", "Mixed"]

    cities = ["Đà Nẵng", "Nha Trang", "Cần Thơ", "Hải Phòng", "Huế", "Vũng Tàu", "Đà Lạt", "Quy Nhơn"]
    sports = [("bơi lội sải", "activity.swimming"), ("đạp xe đường dài", "activity.cycling"), ("leo núi trong nhà", "activity.climbing"), ("tập võ Taekwondo", "activity.martial_arts"), ("tập yoga thiền", "activity.yoga")]
    instruments = [("đàn guitar acoustic", "hobby.guitar"), ("đàn piano điện", "hobby.piano"), ("kèn harmonica", "hobby.harmonica"), ("trống cajon", "hobby.cajon")]
    tools = [("Neovim", "tool.neovim"), ("VS Code", "tool.vscode"), ("tmux", "tool.tmux"), ("GitKraken", "tool.gitkraken")]
    foods_more = [
        ("mắm nêm", "preference.dislike.mam_nem", "fermented anchovy sauce"),
        ("lá lốt", "preference.dislike.wild_betel_leaf", "wild betel leaf"),
        ("thì là", "preference.dislike.dill", "dill herb"),
        ("hạt tiêu cay nồng", "preference.dislike.black_pepper", "pungent black pepper"),
        ("bắp ngô ngọt", "preference.dislike.sweet_corn", "sweet corn"),
        ("củ dền đỏ", "preference.dislike.beetroot", "red beetroot"),
    ]

    # Add unique sports buckets (5 buckets, up to 3 items each)
    for s_name, s_tag in sports:
        b_name = f"activity.sport.{s_tag.split('.')[-1]}"
        dataset.append(make_record({0: s_tag}, f"Mỗi tuần tao đều dành hai buổi đi {s_name} để rèn luyện sức bền.", f"[1]\nThe user practices {s_name} twice a week for physical endurance.\n0, habit.fitness\nUSERDATA", b_name))
        dataset.append(make_record({}, f"I enjoy {s_name} as a regular weekend cardiovascular routine.", f"[1]\nThe user practices {s_name} on weekends for cardiovascular fitness.\n{s_tag}, habit.weekend\nUSERDATA", b_name))
        bucket_counter[b_name] += 2

    # Add unique instruments buckets
    for inst_name, inst_tag in instruments:
        b_name = f"hobby.instrument.{inst_tag.split('.')[-1]}"
        dataset.append(make_record({0: inst_tag}, f"Buổi tối rảnh rỗi tao thường tập chơi {inst_name} để thư giãn đầu óc.", f"[1]\nThe user plays {inst_name} in the evening for mental relaxation.\n0, habit.evening\nUSERDATA", b_name))
        dataset.append(make_record({}, f"I practice playing the {inst_name} to develop musical expression.", f"[1]\nThe user practices playing the {inst_name} for musical development.\n{inst_tag}, hobby.music\nUSERDATA", b_name))
        bucket_counter[b_name] += 2

    # Add unique developer tools
    for tool_name, tool_tag in tools:
        b_name = f"dev.tool.{tool_tag.split('.')[-1]}"
        dataset.append(make_record({0: tool_tag}, f"Trình soạn thảo văn bản code chính của tao trên terminal là {tool_name}.", f"[1]\nThe user uses {tool_name} as their primary terminal text editor.\n0, environment.editor\nENVIRONMENT", b_name))
        dataset.append(make_record({}, f"I configured custom keybindings and plugins inside my {tool_name} setup.", f"[1]\nThe user configured custom keybindings and plugins in {tool_name}.\n{tool_tag}, devops.configuration\nENVIRONMENT", b_name))
        bucket_counter[b_name] += 2

    # Add unique city residences
    for city in cities:
        b_name = f"residence.city.{city.lower().replace(' ', '_')}"
        dataset.append(make_record({}, f"Gia đình và quê quán gốc của tao ở thành phố {city}.", f"[1]\nThe user family and hometown are located in {city}.\nlocation.hometown, residence.city\nUSERDATA", b_name))
        dataset.append(make_record({}, f"I spent three years living and studying in the beautiful city of {city}.", f"[1]\nThe user spent three years living and studying in {city}.\nlocation.city, milestone.residence\nUSERDATA", b_name))
        bucket_counter[b_name] += 2

    # Add unique foods dislikes
    for f_vn, f_tag, f_en in foods_more:
        b_name = f"food.dislike.{f_tag.split('.')[-1]}"
        dataset.append(make_record({0: f_tag}, f"Khẩu vị ăn uống của tao là hoàn toàn không chịu được món có {f_vn}.", f"[1]\nThe user strongly avoids eating food containing {f_en}.\n0\nUSERDATA", b_name))
        dataset.append(make_record({}, f"I cannot tolerate the taste or aroma of {f_en} in cooked meals.", f"[1]\nThe user dislikes the taste and aroma of {f_en} in cooked meals.\n{f_tag}, preference.dislike\nUSERDATA", b_name))
        bucket_counter[b_name] += 2

    # Fill remaining slots up to 500 with unique micro-buckets across hobbies, cloud, drinks, sports, noise
    extra_micro_buckets = [
        # Cloud & DevOps
        ("tech.cloud.aws", [
            ("Hệ thống lưu trữ ảnh tĩnh của tao được đồng bộ lên Amazon S3 bucket.", "[1]\nThe user stores and syncs static image assets on Amazon S3.\n0, tech.storage.s3\nUSERDATA", {0: "tech.cloud.aws"}),
            ("Tao triển khai hàm xử lý webhook bất đồng bộ bằng AWS Lambda trên Python.", "[1]\nThe user deploys asynchronous webhook handlers using AWS Lambda with Python.\n0, tech.serverless.lambda\nUSERDATA", {0: "tech.cloud.aws"}),
            ("I configure AWS CloudFront CDN distribution to cache media files globally.", "[1]\nThe user configures AWS CloudFront CDN for global media caching.\ntech.cloud.aws, tech.cdn.cloudfront\nUSERDATA", {}),
        ]),
        ("tech.cloud.cloudflare", [
            ("Tao sử dụng Cloudflare Workers viết bằng JavaScript để xử lý edge routing.", "[1]\nThe user utilizes Cloudflare Workers for edge request routing.\n0, tech.edge.workers\nUSERDATA", {0: "tech.cloud.cloudflare"}),
            ("I manage domain DNS records and DDoS protection using Cloudflare.", "[1]\nThe user manages DNS records and DDoS mitigation through Cloudflare.\ntech.cloud.cloudflare, tech.security.ddos\nUSERDATA", {}),
        ]),
        ("tech.security.oauth", [
            ("Hệ thống xác thực của tao sử dụng giao thức OAuth2 với luồng PKCE an toàn.", "[1]\nThe user implements OAuth2 authentication with PKCE authorization flow.\n0, tech.security.pkce\nUSERDATA", {0: "tech.protocol.oauth2"}),
            ("I sign and verify API access tokens using JSON Web Tokens JWT with RS256.", "[1]\nThe user signs and validates API access tokens using JWT RS256.\ntech.security.jwt, tech.crypto.rs256\nUSERDATA", {}),
        ]),
        ("tech.frontend.tailwind", [
            ("Tao thiết kế giao diện web hoàn toàn bằng utility classes của Tailwind CSS.", "[1]\nThe user designs web interfaces using Tailwind CSS utility classes.\n0, tech.style.tailwind\nUSERDATA", {0: "tech.framework.tailwind"}),
            ("I appreciate Tailwind CSS for keeping styling colocated with markup.", "[1]\nThe user favors Tailwind CSS for styling colocation with markup.\ntech.framework.tailwind, best_practice.styling\nKNOWLEDGE", {}),
        ]),
        ("tech.frontend.svelte", [
            ("Trang portfolio cá nhân của tao được xây dựng bằng framework SvelteKit 2.", "[1]\nThe user portfolio website is built using SvelteKit 2 framework.\n0, tech.framework.sveltekit\nUSERDATA", {0: "tech.framework.svelte"}),
            ("Svelte compiles components to vanilla DOM manipulations without a virtual DOM.", "[1]\nThe user notes that Svelte compiles to DOM updates without a virtual DOM.\ntech.framework.svelte, tech.concept.compiler\nKNOWLEDGE", {}),
        ]),
        ("tech.mobile.flutter", [
            ("Tao phát triển ứng dụng di động đa nền tảng bằng Flutter và ngôn ngữ Dart.", "[1]\nThe user develops cross-platform mobile apps with Flutter and Dart.\n0, tech.lang.dart\nUSERDATA", {0: "tech.framework.flutter"}),
            ("Flutter compiles native code directly to ARM binary for smooth 60fps animations.", "[1]\nThe user notes that Flutter compiles to native ARM code for 60fps rendering.\ntech.framework.flutter, tech.hardware.arm\nKNOWLEDGE", {}),
        ]),
        ("tech.network.grpc", [
            ("Giao tiếp nội bộ giữa các microservices của tao chạy bằng Protobuf và gRPC qua HTTP/2.", "[1]\nThe user inter-service communication utilizes gRPC and Protobuf over HTTP/2.\n0, tech.format.protobuf\nUSERDATA", {0: "tech.protocol.grpc"}),
            ("gRPC leverages binary serialization and bidirectional streaming for lower latency.", "[1]\nThe user notes that gRPC delivers lower latency via binary serialization.\ntech.protocol.grpc, tech.protocol.http2\nKNOWLEDGE", {}),
        ]),
        ("tech.db.mongodb", [
            ("Tao lưu trữ các tài liệu JSON có lược đồ động linh hoạt vào MongoDB Atlas.", "[1]\nThe user stores dynamic JSON document collections in MongoDB Atlas.\n0, tech.cloud.atlas\nUSERDATA", {0: "tech.db.mongodb"}),
            ("I use MongoDB aggregation pipelines to transform multi-stage analytics data.", "[1]\nThe user executes multi-stage data transformations using MongoDB pipelines.\ntech.db.mongodb, tech.db.aggregation\nUSERDATA", {}),
        ]),
        ("tech.embedded.esp32", [
            ("Tao lập trình hệ thống tưới cây tự động bằng vi điều khiển ESP32 và cảm biến ẩm đất.", "[1]\nThe user programs automated plant watering with an ESP32 and soil sensors.\n0, hardware.sensor.moisture\nUSERDATA", {0: "hardware.chip.esp32"}),
            ("I flash custom MicroPython firmware onto ESP32 boards for home automation.", "[1]\nThe user flashes MicroPython firmware on ESP32 boards for home automation.\nhardware.chip.esp32, tech.lang.micropython\nUSERDATA", {}),
        ]),

        # Academic courses
        ("academic.course.discrete_math", [
            ("Thứ Năm tuần này tao có bài kiểm tra môn Toán rời rạc về lý thuyết đồ thị và tổ hợp.", "[1]\nThe user has a Discrete Mathematics quiz on graph theory and combinatorics on Thursday.\n0, schedule.academic\nUSERDATA", {0: "schedule.exam.discrete_math"}),
            ("I am reviewing mathematical induction and set proofs for my Discrete Math midterm.", "[1]\nThe user is reviewing induction and proofs for their Discrete Math midterm.\nschedule.exam.discrete_math, schedule.academic\nUSERDATA", {}),
        ]),
        ("academic.course.cryptography", [
            ("Đồ án môn Mật mã học của tao tập trung triển khai thuật toán đường cong Elliptic ECDSA.", "[1]\nThe user Cryptography course project implements the ECDSA elliptic curve algorithm.\n0, tech.crypto.ecdsa\nUSERDATA", {0: "academic.course.cryptography"}),
            ("Diffie-Hellman key exchange enables secure shared secret agreement over insecure channels.", "[1]\nThe user notes that Diffie-Hellman allows secure key exchange over insecure channels.\ntech.crypto.diffie_hellman, concept.security\nKNOWLEDGE", {}),
        ]),
        ("academic.course.compilers", [
            ("Kỳ này tao đang học môn Trình biên dịch và tự viết một parser AST bằng ANTLR.", "[1]\nThe user is studying Compilers and developing an AST parser with ANTLR.\n0, tech.tool.antlr\nUSERDATA", {0: "academic.course.compilers"}),
            ("Lexical analyzers tokenize raw source strings into a stream of discrete tokens.", "[1]\nThe user notes that lexers convert raw source code into token streams.\nconcept.compiler.lexer, concept.compilers\nKNOWLEDGE", {}),
        ]),

        # Food Likes
        ("food.like.sushi", [
            ("Món ăn yêu thích nhất của tao khi đi ăn đồ Nhật là cá hồi ngâm tương và sushi cá ngừ.", "[1]\nThe user favorite Japanese dishes are marinated salmon and tuna sushi.\n0, food.cuisine.japanese\nUSERDATA", {0: "preference.food.sushi"}),
            ("I love fresh salmon sashimi and nigiri sushi for weekend celebration dinners.", "[1]\nThe user enjoys fresh salmon sashimi and sushi for celebration dinners.\npreference.food.sushi, preference.likes\nUSERDATA", {}),
        ]),
        ("food.like.com_tam", [
            ("Mỗi lần vào Sài Gòn công tác tao nhất định phải ăn cơm tấm sườn bì chả nướng than hoa.", "[1]\nThe user always eats charcoal-grilled broken rice Com Tam when visiting Saigon.\n0, location.saigon\nUSERDATA", {0: "preference.food.com_tam"}),
            ("Vietnamese broken rice Com Tam with marinated grilled pork chops is my comfort meal.", "[1]\nThe user considers Vietnamese broken rice Com Tam their comfort meal.\npreference.food.com_tam, preference.likes\nUSERDATA", {}),
        ]),
        ("food.like.banh_mi", [
            ("Bữa sáng nhanh gọn tiện lợi quen thuộc của tao là một chiếc bánh mì pate trứng ốp la.", "[1]\nThe user regular convenient breakfast is Vietnamese baguette Banh Mi with fried eggs.\n0, habit.breakfast\nUSERDATA", {0: "preference.food.banh_mi"}),
            ("Traditional Vietnamese crispy Banh Mi with pate and pickled daikon is my go-to street food.", "[1]\nThe user enjoys traditional Vietnamese Banh Mi with pate and pickled vegetables.\npreference.food.banh_mi, preference.likes\nUSERDATA", {}),
        ]),
        ("food.like.ramen", [
            ("Mùa đông trời lạnh tao rất thích ăn một tô mì ramen Tonkotsu nước dùng xương hầm đậm đà.", "[1]\nThe user loves eating rich Tonkotsu ramen with savory broth during cold winters.\n0, food.ramen\nUSERDATA", {0: "preference.food.ramen"}),
            ("Authentic Japanese Tonkotsu ramen with tender chashu pork is my favorite noodle comfort dish.", "[1]\nThe user favors authentic Tonkotsu ramen with chashu pork as comfort food.\npreference.food.ramen, preference.likes\nUSERDATA", {}),
        ]),

        # Food Dislikes (Specific)
        ("food.dislike.okra", [
            ("Tao cực kỳ ghét đậu bắp vì chất nhớt nhầy nhụa khó chịu của nó khi nấu canh hay luộc.", "[1]\nThe user strongly dislikes okra due to its slimy mucilage texture when cooked.\n0\nUSERDATA", {0: "preference.dislike.okra"}),
            ("I refuse to eat boiled or fried okra because of its slimy slippery mouthfeel.", "[1]\nThe user refuses to eat okra due to its slippery mouthfeel.\npreference.dislike.okra\nUSERDATA", {}),
        ]),
        ("food.dislike.garlic", [
            ("Khẩu vị của tao rất nhạy cảm và không thích các món ăn nêm quá nhiều tỏi sống hăng cay.", "[1]\nThe user dislikes dishes heavily seasoned with pungent raw garlic.\n0\nUSERDATA", {0: "preference.dislike.garlic"}),
            ("I avoid eating dishes seasoned with raw crushed garlic due to strong aftertaste.", "[1]\nThe user avoids dishes containing raw crushed garlic.\npreference.dislike.garlic\nUSERDATA", {}),
        ]),
        ("food.dislike.mayonnaise", [
            ("Tao không bao giờ cho sốt mayonnaise vào bánh mì hay salad vì sợ vị ngậy béo chua của nó.", "[1]\nThe user avoids mayonnaise in sandwiches and salads due to its greasy sour taste.\n0\nUSERDATA", {0: "preference.dislike.mayonnaise"}),
            ("I strongly dislike creamy mayonnaise dressing on burgers and sandwiches.", "[1]\nThe user strongly dislikes creamy mayonnaise dressing on foods.\npreference.dislike.mayonnaise\nUSERDATA", {}),
        ]),
        ("food.dislike.liver", [
            ("Tao không tài nào nuốt nổi các món nấu từ nội tạng như gan heo hay lòng lợn.", "[1]\nThe user dislikes eating animal organ meats such as pork liver and offal.\n0, food.offal\nUSERDATA", {0: "preference.dislike.liver"}),
            ("I have an aversion to cooked animal liver dishes due to their iron aftertaste.", "[1]\nThe user has an aversion to cooked animal liver dishes.\npreference.dislike.liver\nUSERDATA", {}),
        ]),

        # Drinks
        ("drink.like.espresso", [
            ("Buổi sáng sớm trước khi đi làm tao luôn tự tay ép một shot cà phê espresso đôi đậm đặc.", "[1]\nThe user brews a double shot of intense espresso every morning before work.\n0, habit.morning\nUSERDATA", {0: "preference.coffee.espresso"}),
            ("A double espresso brewed from freshly ground Ethiopian beans is my morning ritual.", "[1]\nThe user brews double espresso from Ethiopian beans as a morning ritual.\npreference.coffee.espresso, habit.morning\nUSERDATA", {}),
        ]),
        ("drink.like.kombucha", [
            ("Tao thường uống trà lên men kombucha vị chanh gừng để hỗ trợ tiêu hóa đường ruột.", "[1]\nThe user drinks ginger-lemon kombucha fermented tea to aid digestion.\n0, health.gut\nUSERDATA", {0: "preference.drink.kombucha"}),
            ("I enjoy homemade fermented kombucha tea as a refreshing probiotic beverage.", "[1]\nThe user enjoys drinking probiotic fermented kombucha tea.\npreference.drink.kombucha, habit.health\nUSERDATA", {}),
        ]),
        ("drink.like.lemonade", [
            ("Những buổi trưa oi bức tao thích pha một cốc nước chanh tươi ít đường thêm lá bạc hà.", "[1]\nThe user drinks fresh lemonade with mint and low sugar on hot afternoons.\n0, habit.refreshment\nUSERDATA", {0: "preference.drink.lemonade"}),
            ("Freshly squeezed iced lemonade with crushed mint leaves is my favorite summer refresher.", "[1]\nThe user enjoys freshly squeezed iced lemonade with mint in summer.\npreference.drink.lemonade, preference.likes\nUSERDATA", {}),
        ]),

        # Sports & Fitness
        ("activity.sport.swimming", [
            ("Mỗi tuần tao đều dành hai buổi sáng sớm đi bơi sải tại bể bơi bốn mùa gần nhà.", "[1]\nThe user swims freestyle twice a week at the local four-season pool.\n0, habit.morning\nUSERDATA", {0: "activity.swimming"}),
            ("Freestyle swimming 1500 meters twice weekly helps me relieve desk-bound shoulder tension.", "[1]\nThe user swims 1500 meters twice weekly to relieve shoulder tension.\nactivity.swimming, health.fitness\nUSERDATA", {}),
        ]),
        ("activity.sport.cycling", [
            ("Cuối tuần tao hay cùng nhóm bạn đạp xe đường dài khoảng bốn mươi cây số ra ngoại thành.", "[1]\nThe user goes on 40-kilometer weekend road cycling trips to the suburbs with friends.\n0, social.friends\nUSERDATA", {0: "activity.cycling"}),
            ("I ride my gravel bicycle along suburban trails on Sunday mornings for endurance.", "[1]\nThe user rides a gravel bicycle on suburban trails on Sunday mornings.\nactivity.cycling, habit.weekend\nUSERDATA", {}),
        ]),
        ("activity.sport.badminton", [
            ("Tối thứ Ba và thứ Năm hàng tuần tao đều ra sân đánh cầu lông đôi với đồng nghiệp.", "[1]\nThe user plays doubles badminton with coworkers every Tuesday and Thursday evening.\n0, social.colleagues\nUSERDATA", {0: "activity.badminton"}),
            ("Playing badminton on weeknights provides me with excellent high-intensity cardio.", "[1]\nThe user plays badminton on weeknights for high-intensity cardio.\nactivity.badminton, habit.fitness\nUSERDATA", {}),
        ]),

        # Gaming & Hobbies
        ("hobby.gaming.cyberpunk", [
            ("Tao đã chơi hơn một trăm giờ tựa game Cyberpunk 2077 và rất mê phong cách thế giới ngầm Night City.", "[1]\nThe user logged over 100 hours in Cyberpunk 2077 and loves the Night City setting.\n0, gaming.setting\nUSERDATA", {0: "hobby.gaming.cyberpunk2077"}),
            ("I enjoy playing open-world sci-fi RPGs like Cyberpunk 2077 during weekend evenings.", "[1]\nThe user plays open-world sci-fi RPGs like Cyberpunk 2077 on weekend evenings.\nhobby.gaming.cyberpunk2077, hobby.gaming\nUSERDATA", {}),
        ]),
        ("hobby.gaming.factorio", [
            ("Tao có sở thích xây dựng dây chuyền nhà máy tự động hóa tối ưu trong game Factorio.", "[1]\nThe user enjoys designing automated optimization factory layouts in Factorio.\n0, gaming.simulation\nUSERDATA", {0: "hobby.gaming.factorio"}),
            ("Factorio is my favorite simulation game for designing automated logistic conveyor systems.", "[1]\nThe user loves Factorio for designing automated logistic conveyor systems.\nhobby.gaming.factorio, hobby.gaming\nUSERDATA", {}),
        ]),
        ("hobby.art.photography", [
            ("Khi đi du lịch tao luôn mang theo chiếc máy ảnh cơ film 35mm để chụp phong cảnh đường phố.", "[1]\nThe user carries a 35mm film camera to shoot street photography while traveling.\n0, gear.camera.film\nUSERDATA", {0: "hobby.photography"}),
            ("I shoot analog black-and-white street photography and develop films at home.", "[1]\nThe user shoots black-and-white analog photography and develops film at home.\nhobby.photography, habit.creative\nUSERDATA", {}),
        ]),

        # Hardware specifics
        ("hardware.desk.standing", [
            ("Bàn làm việc của tao là loại bàn nâng hạ độ cao bằng hai motor điện để luân phiên đứng làm việc.", "[1]\nThe user workspace features a dual-motor motorized standing desk for posture alternation.\n0, environment.workspace\nENVIRONMENT", {0: "hardware.desk.standing_electric"}),
            ("I use an electric height-adjustable standing desk to alternate between sitting and standing.", "[1]\nThe user utilizes an electric standing desk to alternate posture during work.\nhardware.desk.standing_electric, environment.workspace\nENVIRONMENT", {}),
        ]),
        ("hardware.audio.headphones", [
            ("Tao sử dụng tai nghe chống ồn chủ động Sony WH-1000XM5 để cách âm khi ngồi code ở quán cà phê.", "[1]\nThe user uses Sony WH-1000XM5 active noise-canceling headphones when coding in cafes.\n0, environment.workspace\nENVIRONMENT", {0: "hardware.audio.headphones_anc"}),
            ("Active noise-canceling over-ear headphones help me maintain focus in busy coworking offices.", "[1]\nThe user relies on active noise-canceling headphones for focus in coworking spaces.\nhardware.audio.headphones_anc, environment.workspace\nENVIRONMENT", {}),
        ]),

        # Residences
        ("env.residence.danang", [
            ("Mùa hè này tao chuyển vào sống tại một căn hộ gần bãi biển Mỹ Khê ở Đà Nẵng.", "[1]\nThe user relocated to an apartment near My Khe beach in Da Nang for the summer.\n0, residence.apartment\nENVIRONMENT", {0: "location.danang.my_khe"}),
            ("I live in an oceanfront apartment in Da Nang where I can view coastal sunrises.", "[1]\nThe user resides in an oceanfront apartment in Da Nang.\nlocation.danang.my_khe, residence.apartment\nENVIRONMENT", {}),
        ]),
        ("env.residence.dalat", [
            ("Tao đang thuê một ngôi nhà gỗ nhỏ trên triền đồi thông yên bình ở thành phố Đà Lạt.", "[1]\nThe user rents a wooden house on a peaceful pine hill in Da Lat city.\n0, residence.house\nENVIRONMENT", {0: "location.dalat"}),
            ("My living quarters in Da Lat are surrounded by pine trees and cool misty weather.", "[1]\nThe user living quarters in Da Lat are surrounded by pine trees.\nlocation.dalat, residence.house\nENVIRONMENT", {}),
        ]),

        # Pets specifics
        ("pet.reptile.gecko", [
            ("Tao nuôi một chú thằn lằn da báo Leopard Gecko trong bể kính terrarium nhỏ ở phòng khách.", "[1]\nThe user keeps a Leopard Gecko reptile in a living room terrarium tank.\n0, pet.type.reptile\nUSERDATA", {0: "pet.reptile.gecko"}),
            ("My pet leopard gecko requires calcium dusted insects and warm ambient terrarium heating.", "[1]\nThe user pet leopard gecko requires dusted insects and terrarium heating.\npet.reptile.gecko, pet.care\nUSERDATA", {}),
        ]),
        ("pet.fish.betta", [
            ("Trên bàn làm việc của tao có đặt một bể thủy sinh nhỏ nuôi một chú cá chọi Betta xanh biếc.", "[1]\nThe user workspace desk features an aquascape tank with a blue Betta fish.\n0, environment.workspace\nUSERDATA", {0: "pet.fish.betta"}),
            ("My workspace nano aquarium houses a vibrant blue halfmoon Betta fish.", "[1]\nThe user workspace nano aquarium houses a blue halfmoon Betta fish.\npet.fish.betta, environment.workspace\nUSERDATA", {}),
        ]),

        # Hard Negative specifics
        ("noise.task.git_rebase", [
            ("Viết giúp tao câu lệnh git rebase interactive để gộp ba commit gần nhất thành một.", "NONE", {0: "tech.tool.git"}),
            ("How do I resolve a merge conflict during a git rebase onto origin/main branch?", "NONE", {}),
            ("Làm sao để hủy bỏ một phiên git rebase đang bị conflict giữa chừng và khôi phục trạng thái cũ?", "NONE", {}),
        ]),
        ("noise.task.regex", [
            ("Viết cho tao một biểu thức chính quy Regex để kiểm tra định dạng số điện thoại Việt Nam.", "NONE", {}),
            ("Can you write a regular expression pattern to validate strong passwords with symbols?", "NONE", {}),
            ("Hãy giải thích ý nghĩa của các nhóm capture group trong biểu thức regex này.", "NONE", {}),
        ]),
        ("noise.task.css_center", [
            ("Chỉ cho tao cách căn giữa một thẻ div theo cả chiều ngang và chiều dọc bằng Flexbox trong CSS.", "NONE", {0: "tech.lang.css"}),
            ("What is the modern CSS grid snippet to center an element horizontally and vertically?", "NONE", {}),
        ]),
        ("noise.query.reverse_hobby", [
            ("Mày có nhớ hôm nọ tao bảo tao thích chơi tựa game gì lúc rảnh rỗi không hả bot?", "NONE", {0: "hobby.gaming"}),
            ("Do you recall what photographic camera format I told you I carry during travels?", "NONE", {}),
        ]),
        ("noise.query.reverse_music", [
            ("Mày có nhớ tao thích nghe thể loại nhạc gì mỗi khi ngồi viết code không bot?", "NONE", {0: "preference.music"}),
            ("Do you remember which musical instrument I mentioned I am currently learning to play?", "NONE", {}),
        ]),
        ("noise.transient.bad_wifi", [
            ("Mạng wifi quán cà phê hôm nay chập chờn bực cả mình, ping nhảy lên tận 500ms không load nổi trang web.", "NONE", {}),
            ("The wireless internet here is dropping packets intermittently making video calls impossible.", "NONE", {}),
        ]),
        ("noise.transient.spilled_coffee", [
            ("Vừa sơ ý làm đổ ly cà phê sữa đá ra góc bàn may mà không dính vào bàn phím cơ hú hồn.", "NONE", {}),
            ("I accidentally knocked over my water tumbler on the floor and had to wipe it up.", "NONE", {}),
        ]),
        ("noise.musing.aliens", [
            ("Liệu nghịch lý Fermi có đúng khi cho rằng ngoài vũ trụ không hề có nền văn minh thông minh nào khác?", "NONE", {}),
            ("If extraterrestrial intelligence exists, why haven't we detected any radio transmissions yet?", "NONE", {}),
        ]),
        ("noise.musing.simulation", [
            ("Nhiều khi tao nghĩ liệu thực tại chúng ta đang sống có phải là một chương trình mô phỏng máy tính?", "NONE", {}),
            ("Do you find Nick Bostrom's simulation argument theoretically plausible?", "NONE", {}),
        ]),
        ("noise.joke.programmer", [
            ("Có 10 loại người trên thế giới: những người hiểu hệ nhị phân và những người không hiểu haha.", "NONE", {}),
            ("A SQL query walks into a bar, walks up to two tables and asks: Can I join you? haha.", "NONE", {}),
        ]),
    ]

    for b, var_list in extra_micro_buckets:
        for text, target, tag_map in var_list:
            if bucket_counter[b] < 4 and len(dataset) < 500:
                dataset.append(make_record(tag_map, text, target, b))
                bucket_counter[b] += 1

    # More miscellaneous single-item noise trivia buckets if still needed to hit 500
    trivia_topics = [
        "hố đen vũ trụ black hole", "sóng hấp dẫn gravitational waves", "hạt cơ bản Higgs boson",
        "thuyết tương đối hẹp Einstein", "bảng tuần hoàn nguyên tố Mendeleev", "nguyên lý bất định Heisenberg",
        "tốc độ âm thanh trong nước", "định luật vạn vật hấp dẫn Newton", "cơ chế quang hợp của cây xanh",
        "nhiệt độ bề mặt Mặt Trời", "khoảng cách từ Trái Đất tới Sao Hỏa", "chu kỳ bán rã của nguyên tố phóng xạ",
        "cấu trúc xoắn kép của phân tử DNA", "hệ miễn dịch tế bào lympho T", "quá trình tiến hóa của loài linh trưởng",
        "đế chế La Mã cổ đại sụp đổ năm nào", "cuộc cách mạng công nghiệp lần thứ nhất ở Anh",
        "con đường tơ lụa kết nối Á Âu thời cổ đại", "kim tự tháp Giza được xây dựng vào triều đại nào",
        "bức tường Berlin sụp đổ năm bao nhiêu", "chiến tranh thế giới thứ hai kết thúc năm nào",
        "sông dài nhất trên thế giới là sông nào", "ngọn núi cao nhất hành tinh nằm ở quốc gia nào",
        "sa mạc Sahara có diện tích bao nhiêu triệu km vuông", "đại dương sâu nhất Trái Đất là rãnh Mariana",
        "hồ nước ngọt sâu nhất thế giới là hồ Baikal", "thủ đô của đất nước Canada là thành phố nào",
        "đơn vị tiền tệ của Vương quốc Anh là đồng bảng", "nhiệt độ thấp nhất từng đo được ở Nam Cực",
        "mày có nhớ hôm nọ tao bảo tao học lớp nào không", "bot ơi hôm qua tao có dặn mày lưu mật khẩu gì không",
        "mày có nhớ bài thuyết trình của tao ngày nào không", "do you recall what time my flight was scheduled",
        "can you remind me what gift I bought for my mom", "do you remember which laptop brand I said I prefer",
        "viết cho tao một bài thơ lục bát về mùa thu Hà Nội", "hãy dịch đoạn văn tiếng Anh này sang tiếng Pháp",
        "giải thích phương trình vi phân đạo hàm riêng bậc hai", "tính toán ma trận nghịch đảo cấp bốn bằng thuật toán Gauss",
        "trời mưa to thế này đường về nhà ngập hết rồi bực ghê", "hôm nay mạng internet chập chờn lag giật khó chịu vcl",
        "ngủ dậy muộn trễ mất chuyến xe buýt sáng đầu tuần", "vừa làm rơi vỡ cái cốc sứ yêu thích buồn hết cả người",
        "chiều nay sếp giao thêm đống việc phát nản luôn", "thời tiết Hà Nội mấy hôm nay nồm ẩm ướt át khó chịu",
        "sáng nay cà phê bị đắng quá uống không vào ngụm nào", "máy tính tự động update Windows khởi động lại bực thật"
    ]
    for i, t_topic in enumerate(trivia_topics):
        if len(dataset) >= 500:
            break
        b_name = f"noise.misc.trivia_{i}"
        dataset.append(make_record({}, f"Bot cho tao hỏi một chút: {t_topic}?", "NONE", b_name))
        bucket_counter[b_name] += 1

    # If still below 500, add unique math & science inquiries (each in its own bucket of 1)
    extra_questions = [
        "Định lý cuối cùng của Fermat được Andrew Wiles chứng minh hoàn tất vào năm nào?",
        "Giải thích nguyên lý hoạt động của bóng bán dẫn hiệu ứng trường MOSFET trong vi mạch.",
        "Cơ chế tự sửa chữa DNA mismatch repair trong tế bào sống diễn ra như thế nào?",
        "Khoảng cách trung bình từ Trái Đất đến Mặt Trăng là bao nhiêu nghìn cây số?",
        "Chu kỳ quỹ đạo quay quanh Mặt Trời của Sao Mộc mất khoảng bao nhiêu năm Trái Đất?",
        "Hiện tượng siêu dẫn ở nhiệt độ phòng có ý nghĩa công nghệ đột phá như thế nào?",
        "Hiệu ứng nhà kính khí quyển giữ ấm cho Trái Đất dựa trên nguyên lý quang học nào?",
        "Tầng ozon bảo vệ sinh quyển khỏi bức xạ tia cực tím UV-C như thế nào?",
        "Sự khác biệt giữa dung nham núi lửa bazan và andesit nằm ở hàm lượng silica nào?",
        "Nguyên tố hóa học nào có nhiệt độ nóng chảy cao nhất trong bảng tuần hoàn?",
        "Cơ chế khuếch tán thẩm thấu qua màng bán thấm tuân theo định luật Fick như thế nào?",
        "Tại sao bầu trời ban ngày lại có màu xanh lam còn hoàng hôn lại có màu đỏ cam?",
        "Nguyên lý làm mát của tủ lạnh máy nén hơi dựa trên chu trình nhiệt động lực học Carnot?",
        "Tác động của lực Coriolis đến hướng xoáy của các cơn bão nhiệt đới ở bán cầu Bắc?",
        "Định luật bảo toàn năng lượng trong nhiệt động lực học khẳng định điều gì?",
        "Sự chuyển dịch đỏ hấp dẫn của photon trong trường lực hấp dẫn mạnh diễn ra như thế nào?",
        "Cơ chế phát sáng huỳnh quang và lân quang khác nhau ở thời gian sống trạng thái kích thích?",
        "Tại sao sao Thủy có biên độ nhiệt độ ngày và đêm chênh lệch nhau tới hàng trăm độ C?",
        "Giải thích cơ chế sao chép ngược của enzyme reverse transcriptase ở retrovirus.",
        "Cấu trúc mạng tinh thể lập phương tâm khối của sắt biến đổi ở nhiệt độ bao nhiêu?",
        "Sóng thần lan truyền trên đại dương sâu với vận tốc tương đương một chiếc máy bay phản lực?",
        "Tại sao nước đá lại nhẹ hơn nước lỏng và nổi lên trên bề mặt ở bốn độ C?",
        "Cơ chế quang phát quang sinh học ở đom đóm được xúc tác bởi enzyme luciferase ra sao?",
        "Nguyên nhân hình thành hiện tượng cực quang Aurora ở hai vùng cực Trái Đất là gì?",
        "Sự suy biến lượng tử của electron ngăn chặn sao lùn trắng sụp đổ dưới lực hấp dẫn?",
        "Khái niệm chân trời sự kiện của lỗ đen Schwarzschild được xác định bằng bán kính nào?",
        "Giải thích hiện tượng vướng víu lượng tử giữa hai hạt photon phân cực cách xa nhau.",
        "Quá trình nhiệt hạch tổng hợp hạt nhân hydro thành heli trong lõi Mặt Trời xảy ra ra sao?",
        "Tại sao cá voi và cá heo là động vật có vú sống dưới biển mà vẫn phải thở bằng phổi?",
        "Chu trình acid citric Krebs trong ty thể tạo ra bao nhiêu phân tử ATP từ một phân tử glucose?",
        "Tại sao vàng và đồng lại có màu sắc ánh kim khác biệt so với hầu hết các kim loại khác?",
        "Cơ chế tác động của thuốc kháng sinh penicillin lên thành tế bào vi khuẩn peptidoglycan?",
        "Tại sao la bàn từ trường lại chỉ về hướng bắc từ chứ không phải cực bắc địa lý?",
        "Hiện tượng nhật thực toàn phần chỉ xảy ra khi Mặt Trăng nằm ở vị trí nút quỹ đạo nào?",
        "Giải thích định luật nghịch đảo bình phương khoảng cách của cường độ bức xạ điện từ.",
        "Tại sao âm thanh truyền trong kim loại sắt thép lại nhanh hơn nhiều so với trong không khí?",
        "Cơ chế tạo ảnh ba chiều hologram dựa trên hiện tượng giao thoa ánh sáng laser như thế nào?",
        "Sự khác biệt giữa động cơ tên lửa nhiên liệu rắn và nhiên liệu lỏng nằm ở khả năng kiểm soát nào?",
        "Tại sao chim di cư có thể định hướng bay hàng nghìn km dựa vào từ trường Trái Đất?",
        "Cấu trúc vỏ nguyên tử theo mô hình cơ học lượng tử Schrödinger giải thích điều gì?",
        "Quá trình bồi tụ vật chất hình thành nên các hành tinh trong đĩa tiền hành tinh ra sao?",
        "Tại sao kim cương có độ cứng cao nhất trong khi than chì cùng làm từ cacbon lại mềm?",
        "Cơ chế sinh điện của tế bào thần kinh thông qua bơm ion natri kali tiêu tốn bao nhiêu ATP?",
        "Hiện tượng siêu dẫn lượng tử Meissner đẩy từ trường ra khỏi lòng vật liệu hoạt động ra sao?",
        "Tại sao mặt trăng Titan của sao Thổ lại có khí quyển dày đặc và sông hồ hydrocarbon lỏng?",
        "Giải thích nguyên lý chụp ảnh cộng hưởng từ MRI dựa trên spin hạt nhân nguyên tử hydro.",
        "Quá trình phân hạch hạt nhân Uranium-235 trong lò phản ứng được điều khiển bằng thanh hấp thụ nào?",
        "Tại sao mắt người chỉ cảm nhận được vùng quang phổ ánh sáng khả kiến từ 380 đến 750 nanomet?",
        "Hiện tượng co ngắn chiều dài Lorentz khi vật thể chuyển động gần vận tốc ánh sáng xảy ra ra sao?",
        "Định lý bất toàn của Gödel trong logic toán học chứng minh điều gì về hệ tiên đề?",
        "Giải thích cơ chế ngưng tụ Bose-Einstein ở nhiệt độ sát độ không tuyệt đối.",
        "Tại sao hiện tượng thủy triều trên Trái Đất lại phụ thuộc vào vị trí của cả Mặt Trăng và Mặt Trời?",
        "Cơ chế hoạt động của pin lithium-ion dựa trên sự xen kẽ của ion lithium giữa các lớp điện cực?",
        "Tại sao sao neutron có mật độ vật chất đậm đặc đến mức một thìa cà phê nặng hàng tỷ tấn?",
        "Quá trình tạo mưa nhân tạo bằng cách rải bạc iodide vào các đám mây tích hoạt động ra sao?",
        "Giải thích hiệu ứng Doppler khi còi xe cấp cứu chuyển động lại gần và ra xa người quan sát.",
        "Tại sao loài dơi có thể định vị con mồi trong bóng tối bằng sóng siêu âm định vị hồi âm?",
        "Cơ chế quang điện của Albert Einstein giải thích việc giải phóng electron như thế nào?",
        "Tại sao bề mặt Sao Hỏa lại có màu đỏ đặc trưng do các khoáng chất oxit sắt rỉ sét?",
        "Hiện tượng phản xạ toàn phần trong sợi cáp quang viễn thông cho phép truyền dữ liệu như thế nào?",
        "Giải thích cơ chế điều hòa thân nhiệt của cơ thể người khi trời nóng thông qua tuyến mồ hôi.",
        "Tại sao muối ăn NaCl lại dễ tan trong nước lỏng nhưng không tan trong dầu ăn hữu cơ?",
        "Cấu trúc tinh thể graphene đơn lớp có độ bền kéo cao hơn thép hàng trăm lần do liên kết nào?",
        "Giải thích hiện tượng giao thoa sóng ánh sáng qua hai khe hẹp Young chứng minh tính chất sóng.",
        "Tại sao sao Hỏa chỉ có bầu khí quyển rất mỏng so với bầu khí quyển của Trái Đất?",
        "Cơ chế bẫy ion của máy tính lượng tử sử dụng trường điện từ Paul để cô lập qubit ra sao?",
        "Tại sao thủy tinh là chất rắn vô định hình chứ không có cấu trúc tuần hoàn tinh thể?",
        "Quá trình hình thành sấm sét trong cơn dông do sự phân tách điện tích giữa các hạt băng tuyết?",
        "Giải thích sự khác biệt giữa năng lượng phân hạch và năng lượng nhiệt hạch hạt nhân.",
        "Tại sao các phi hành gia trên trạm vũ trụ ISS lại ở trong trạng thái không trọng lượng liên tục?",
        "Cơ chế kháng khuẩn của enzyme lysozyme trong nước mắt và nước bọt của con người?",
        "Hiện tượng tán xạ Rayleigh giải thích vì sao khói bụi lại có màu xanh lơ dưới ánh sáng?",
        "Tại sao việc đo lường trạng thái lượng tử lại làm sụp đổ hàm sóng về một giá trị riêng cụ thể?",
        "Quá trình biến thái hoàn toàn của loài bướm từ sâu bướm thành nhộng rồi thành bướm diễn ra ra sao?",
        "Tại sao dầu mỏ và khí thiên nhiên lại được coi là nhiên liệu hóa thạch không thể tái tạo?",
        "Giải thích nguyên lý cảm ứng điện từ của Michael Faraday ứng dụng trong máy phát điện xoay chiều.",
        "Tại sao kim loại thủy ngân lại ở thể lỏng ở nhiệt độ phòng trong khi các kim loại khác ở thể rắn?",
        "Cơ chế quang dẫn của tế bào quang điện silicon chuyển đổi photon thành dòng điện một chiều ra sao?",
        "Tại sao loài tắc kè có thể bám dính trên trần kính nhẵn bóng nhờ lực hút phân tử Van der Waals?",
        "Hiện tượng siêu lỏng của Heli-4 ở nhiệt độ dưới 2.17 Kelvin cho phép nó leo qua thành cốc?",
        "Giải thích nguyên lý hoạt động của kính hiển vi điện tử quét SEM để quan sát mẫu vật kích thước nano.",
        "Tại sao các vệ tinh viễn thông địa tĩnh lại cần quay quanh Trái Đất ở độ cao cố định 35.786 km?",
        "Cơ chế kết tủa của nhôm hydroxide trong xử lý nước đục sinh hoạt dựa trên hiện tượng keo tụ nào?",
        "Tại sao tia laser lại có độ đơn sắc và độ định hướng cao vượt trội so với bóng đèn sợi đốt?",
        "Hiện tượng giãn nở thời gian của thuyết tương đối yêu cầu hệ thống định vị GPS phải bù trừ thế nào?",
        "Giải thích cơ chế vận chuyển nước ngược trọng lực từ rễ lên lá cây của các cây gỗ cao hàng trăm mét.",
        "Tại sao cá biển sâu có thể chịu được áp suất nước khổng lồ hàng nghìn mét dưới đáy đại dương?",
        "Quá trình tổng hợp protein tại ribosome từ khuôn mẫu mRNA diễn ra qua những bước dịch mã nào?",
        "Tại sao axit sunfuric đặc lại có tính háo nước mạnh đến mức làm cháy than hóa đường ăn?",
        "Hiện tượng phân hạch tự phát của đồng vị phóng xạ Californium-252 phát ra dòng neutron nhanh ra sao?",
        "Giải thích cơ chế phát quang của đèn LED khi electron tái hợp với lỗ trống trong chất bán dẫn p-n.",
        "Tại sao bề mặt Trăng lại có vô số vết lõm hố va chạm miệng núi lửa không hề bị bào mòn?",
        "Quá trình tạo từ trường hành tinh của Trái Đất thông qua hiệu ứng dynamo ở lõi sắt lỏng?",
        "Tại sao loài chim cánh cụt ở Nam Cực không bị đông cóng chân nhờ cơ chế trao đổi nhiệt ngược dòng?",
        "Giải thích nguyên lý tán sắc ánh sáng qua lăng kính thủy tinh của nhà bác học Isaac Newton.",
        "Tại sao khí helium lại khiến giọng nói của người trở nên thanh và cao hơn bình thường khi hít vào?",
        "Cơ chế xúc tác men amylase trong tuyến nước bọt thủy phân tinh bột thành đường maltose diễn ra ra sao?",
        "Hiện tượng Casimir trong cơ học lượng tử tạo ra lực hút giữa hai tấm kim loại đặt sát nhau trong chân không?",
        "Tại sao bầu khí quyển của Sao Kim lại có áp suất gấp 90 lần Trái Đất và nhiệt độ bề mặt lên tới 460 độ C?"
    ]

    for i, q in enumerate(extra_questions):
        if len(dataset) >= 500:
            break
        b_name = f"noise.inquiry.sci_{i}"
        dataset.append(make_record({}, f"Bot giải thích giúp tao: {q}", "NONE", b_name))
        bucket_counter[b_name] += 1

    # Exact trimming to 500
    dataset = dataset[:500]

    # Verify constraint: Strictly NO MORE THAN 5 SAMPLES PER BUCKET
    final_counter = Counter(r["bucket"] for r in dataset)
    max_count = final_counter.most_common(1)[0][1]
    if max_count > 5:
        raise ValueError(f"Violation: Bucket '{final_counter.most_common(1)[0][0]}' has {max_count} items (exceeds max 5)!")

    # Verify distinct sentences
    unique_texts = set(r["user_text"] for r in dataset)
    if len(unique_texts) != len(dataset):
        raise ValueError(f"Violation: Non-unique sentences detected! ({len(unique_texts)} unique vs {len(dataset)} total)")

    random.shuffle(dataset)
    return dataset, final_counter


def run_evaluation(seed: int = None, batch_size: int = 16):
    if seed is None:
        seed = int(time.time() * 1000) % 1000000

    print("=" * 70)
    print("500-SAMPLE ULTRA-DIVERSE GATEKEEPER EVALUATION")
    print(f"Random Seed                  : {seed}")
    print(f"Target Constraint            : Max 5 samples per topic/emotion/noise bucket")
    print("=" * 70)

    dataset, bucket_counter = build_500_diverse_dataset(seed)
    max_bucket_count = bucket_counter.most_common(1)[0][1]
    total_buckets = len(bucket_counter)

    print(f"Generated Samples            : {len(dataset)}")
    print(f"Unique Sentences             : {len(set(r['user_text'] for r in dataset))}")
    print(f"Distinct Topic Buckets       : {total_buckets}")
    print(f"Max Samples per Bucket       : {max_bucket_count} (Constraint <= 5: PASSED)")
    print(f"Average Samples per Bucket   : {round(len(dataset) / total_buckets, 2)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nLoading merged model from: {MODEL_DIR} onto {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()

    print(f"\nExecuting Batched Inference on GPU (Batch size: {batch_size})...")
    eval_start = time.time()

    results = []
    passed_count = 0
    failed_count = 0
    hn_passed = 0
    hn_total = 0
    mem_passed = 0
    mem_total = 0

    num_batches = (len(dataset) + batch_size - 1) // batch_size

    for b_idx in range(num_batches):
        batch_slice = dataset[b_idx * batch_size : (b_idx + 1) * batch_size]
        prompts = [
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{item['input']}<|im_end|>\n"
            f"<|im_start|>assistant\n"
            for item in batch_slice
        ]

        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prefix_len = enc["input_ids"].shape[1]
        for j, item in enumerate(batch_slice):
            gen_toks = output_ids[j][prefix_len:]
            gen_text = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()

            is_valid, reason = evaluate_sample_output(gen_text, item["target"], item["input"])

            is_hn = item["target"] == "NONE"
            if is_hn:
                hn_total += 1
                if is_valid:
                    hn_passed += 1
            else:
                mem_total += 1
                if is_valid:
                    mem_passed += 1

            if is_valid:
                passed_count += 1
            else:
                failed_count += 1

            results.append({
                "test_id": len(results) + 1,
                "bucket": item["bucket"],
                "input": item["input"],
                "expected": item["target"],
                "generated": gen_text,
                "passed": is_valid,
                "reason": reason,
            })

        processed = len(results)
        if processed % 50 == 0 or processed == len(dataset):
            print(
                f"Progress: {processed:3d}/{len(dataset)} | Passed: {passed_count:3d} | "
                f"Failed: {failed_count:2d} | Accuracy: {(passed_count / processed) * 100:.1f}%"
            )

    eval_duration = time.time() - eval_start
    overall_acc = (passed_count / len(dataset)) * 100
    hn_acc = (hn_passed / max(1, hn_total)) * 100
    mem_acc = (mem_passed / max(1, mem_total)) * 100
    avg_latency = (eval_duration / len(dataset)) * 1000

    report = {
        "metadata": {
            "random_seed": seed,
            "total_test_samples": len(dataset),
            "unique_sentences": len(set(r["user_text"] for r in dataset)),
            "distinct_buckets": total_buckets,
            "max_samples_per_bucket": max_bucket_count,
            "bucket_constraint_passed": max_bucket_count <= 5,
        },
        "performance": {
            "overall_accuracy_percent": round(overall_acc, 2),
            "passed_tests": passed_count,
            "failed_tests": failed_count,
            "hard_negative_accuracy_percent": round(hn_acc, 2),
            "hard_negative_passed": hn_passed,
            "hard_negative_total": hn_total,
            "memory_extraction_accuracy_percent": round(mem_acc, 2),
            "memory_extraction_passed": mem_passed,
            "memory_extraction_total": mem_total,
            "total_evaluation_time_seconds": round(eval_duration, 2),
            "average_latency_ms": round(avg_latency, 1),
        },
        "top_buckets": dict(bucket_counter.most_common(15)),
        "samples_detail": results[:50],
    }

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("FINAL 500 ULTRA-DIVERSE EVALUATION AUDIT REPORT")
    print("=" * 70)
    print(f"Random Seed                      : {seed}")
    print(f"Total Tests Executed             : {len(dataset)}")
    print(f"Unique Distinct Sentences        : {len(set(r['user_text'] for r in dataset))}")
    print(f"Distinct Buckets Represented     : {total_buckets}")
    print(f"Max Samples in Any Single Bucket : {max_bucket_count} (<= 5 Requirement: PASSED)")
    print(f"Total Passed                     : {passed_count}")
    print(f"Total Failed                     : {failed_count}")
    print(f"Overall Accuracy                 : {overall_acc:.2f}%")
    print(f"Hard Negative Accuracy (NONE)    : {hn_acc:.2f}%")
    print(f"Memory Extraction Accuracy       : {mem_acc:.2f}%")
    print(f"Total Inference Time             : {eval_duration:.2f}s ({avg_latency:.1f}ms / sample)")
    print(f"Report Saved To                  : {OUTPUT_REPORT}")
    print("=" * 70)

    return report


if __name__ == "__main__":
    seed_arg = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run_evaluation(seed=seed_arg, batch_size=16)
