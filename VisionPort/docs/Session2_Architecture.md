# VisionPort End-to-End System Architecture
**Skilling Session 2: FastAPI, Triton Inference Server, TensorRT, Model & GPU Pipeline**  
**Course:** Deep Learning Academic Coursework (DLAC) — CO1  
**Project:** VisionPort (Intelligent Vehicle Detection & Traffic Monitoring)  
**Student ID:** 2520090166  

---

## 1. Executive Architecture Overview

VisionPort is architected as a production-grade, low-latency intelligent traffic monitoring system. It decouples high-concurrency client communication, dynamic batch scheduling, hardware-accelerated deep learning execution, and real-time telemetry streaming into five specialized tiers:

```mermaid
flowchart TD
    subgraph ClientLayer ["1. Ingestion & Client Layer"]
        A1["Traffic Cameras / RTSP Stream"]
        A2["Web Evaluation Dashboard (Port 8000)"]
        A3["Batch Test Videos / Image Uploads"]
    end

    subgraph APILayer ["2. API & Routing Layer (FastAPI)"]
        B1["FastAPI Application Server"]
        B2["CORS, Auth & Rate Limiting"]
        B3["Image Decoding (OpenCV) & Resize"]
        B4["Task Logic Router (Tasks 1-20)"]
    end

    subgraph ServingLayer ["3. Serving & Queue Engine (Triton)"]
        C1["Triton Model Repository"]
        C2["Dynamic Batching Scheduler"]
        C3["Concurrent Model Instances (vCPU/Worker Pools)"]
        C4["gRPC / HTTP/2 High-Speed Sockets"]
    end

    subgraph OptimizationLayer ["4. Inference Optimization (TensorRT)"]
        D1["ONNX Intermediate Graph"]
        D2["Layer & Tensor Fusion Engine"]
        D3["Precision Calibration (FP32 -> FP16 / INT8)"]
        D4["Serialized Execution Plan (.engine)"]
    end

    subgraph HardwareLayer ["5. Acceleration Hardware (NVIDIA GPU)"]
        E1["Host-to-Device (PCIe DMA Transfer)"]
        E2["CUDA Cores & Tensor Cores"]
        E3["High-Bandwidth GPU VRAM"]
        E4["Device-to-Host Result Readback"]
    end

    A1 & A2 & A3 -->|HTTP POST / WebSocket| B1
    B1 --> B2 --> B3 --> B4
    B4 -->|IPC / gRPC Client| C4
    C4 --> C1 & C2 & C3
    C2 -->|Zero-Copy Pointer| D4
    D1 --> D2 --> D3 --> D4
    D4 -->|Asynchronous Stream| E1
    E1 --> E2 & E3
    E2 --> E4
    E4 -->|Decoded BBoxes & Class IDs| B1
    B1 -->|Annotated Frame & JSON Telemetry| A2
```

---

## 2. In-Depth Component Breakdown

### Tier 1: FastAPI (Application & Presentation Gateway)
- **Role:** Web gateway, routing, file ingress, and telemetry aggregator.
- **Why FastAPI?** Built on **Starlette** and **Pydantic** using Python `asyncio`. It achieves sub-millisecond route latency and handles thousands of concurrent image frames without blocking.
- **Responsibilities in VisionPort:**
  1. Accepts multipart image/video uploads and webcam frame streams.
  2. Executes modular task-specific pre-routing (`task1` to `task20`).
  3. Formats detection bounding boxes, vehicle classifications, speeds, and signal lights into structured JSON telemetry.
  4. Encodes and streams annotated visualization frames back to the browser HUD.

---

### Tier 2: NVIDIA Triton Inference Server (Serving & Orchestration)
- **Role:** Enterprise-grade model serving system designed for multi-model concurrency, dynamic batching, and high GPU utilization.
- **Why Triton?** Ordinary Python web servers (Flask/FastAPI calling PyTorch directly) suffer from the Python **Global Interpreter Lock (GIL)** and cannot batch concurrent requests arriving from multiple cameras efficiently.
- **Core Capabilities in VisionPort:**
  - **Dynamic Batching:** Triton pools incoming video frames from multiple intersection feeds within a tiny window (e.g., 2–4ms) into a single batch ($B=4, 8, 16$) before passing them to the GPU, multiplying inference throughput.
  - **Model Repository:** Manages versioned model artifacts (`model.onnx`, `model.engine`).
  - **Dual Protocols:** Exposes both **HTTP/REST** and **gRPC** interfaces. VisionPort uses **gRPC (Protocol Buffers)** for binary zero-copy tensor transfer between FastAPI and Triton.

```text
triton_model_repository/
└── visionport_detector/
    ├── config.pbtxt             # Model definition, max batch size, input/output tensors
    └── 1/
        └── model.plan           # Compiled TensorRT engine artifact
```

---

### Tier 3: NVIDIA TensorRT (Inference Optimization Engine)
- **Role:** High-performance deep learning inference optimizer and runtime engine.
- **How It Works (Compilation Pipeline):**
  1. **Graph Parsing:** Parses the PyTorch-trained YOLOv8 architecture via **ONNX** (`yolov8n.onnx`).
  2. **Layer & Tensor Fusion:** Combines adjacent operations (e.g., `Conv2D + BatchNorm + ReLU/SiLU`) into single optimized GPU kernels, eliminating redundant memory round-trips.
  3. **Precision Quantization:**
     - **FP32 (Single Precision):** Standard 32-bit floating point.
     - **FP16 (Half Precision):** 16-bit float utilizing NVIDIA **Tensor Cores**, cutting latency by $2\times$ to $3\times$ with zero noticeable loss in mAP.
     - **INT8 (8-Bit Integer):** Uses post-training calibration (PTQ) to represent weights as 8-bit integers, yielding up to $4\times$ speedup and $75\%$ VRAM reduction.
  4. **Kernel Auto-Tuning:** Benchmarks candidate CUDA algorithms specifically on the target GPU architecture (e.g., Turing T4 or Ada Lovelace) and outputs a frozen, compiled `.engine` (or `.plan`) binary.

---

### Tier 4: YOLOv8 Object Detection Model
- **Role:** Vision perception model responsible for detecting, localizing, and classifying vehicles and traffic elements.
- **Input Tensor Contract:**
  - Shape: `[Batch_Size, 3, 640, 640]` normalized to float range `[0.0, 1.0]`.
- **Output Tensor Contract:**
  - Shape: `[Batch_Size, 84, 8400]` (84 dimensions = 4 bounding box coordinates $(x, y, w, h)$ + 80 COCO class prediction scores across 8,400 anchor points).
- **Target Classes for VisionPort:**
  - Vehicles: `car` (Class 2), `motorcycle` (Class 3), `bus` (Class 5), `truck` (Class 7), `bicycle` (Class 1).
  - Infrastructure: `traffic light` (Class 9).

---

### Tier 5: NVIDIA GPU & CUDA Acceleration
- **Role:** Physical silicon execution environment.
- **Hardware Architecture:**
  - **Streaming Multiprocessors (SMs):** Massive parallel floating-point compute engines.
  - **Tensor Cores:** Dedicated matrix multiply-accumulate (MMA) hardware accelerating FP16 and INT8 GEMM operations.
  - **VRAM & PCIe Bus:** Fast GDDR6 memory connected to the CPU host via PCIe Gen4/Gen5 DMA channels.

---

## 3. End-to-End Inference Trace (Request Lifecycle)

```mermaid
sequenceDiagram
    autonumber
    participant Client as Client Web Dashboard
    participant FastAPI as FastAPI Gateway
    participant Triton as Triton Inference Server
    participant TensorRT as TensorRT Engine (GPU)
    participant Host as Python Post-Processing

    Client->>FastAPI: HTTP POST /process/ (Video Frame JPG)
    Note over FastAPI: Decode bytes -> BGR ndarray (cv2.imdecode)<br/>Letterbox resize to 640x640 -> Transpose CHW
    FastAPI->>Triton: gRPC Send Tensor: input_tensor [1, 3, 640, 640]
    Note over Triton: Dynamic Batching Window (2ms)<br/>Groups multiple frames into Batch [N, 3, 640, 640]
    Triton->>TensorRT: Transfer Host to Device VRAM (PCIe DMA)
    Note over TensorRT: Execute TensorRT Engine via CUDA Stream<br/>Fused FP16 Convolutions on Tensor Cores
    TensorRT-->>Triton: Transfer Raw Output Tensor [N, 84, 8400]
    Triton-->>FastAPI: gRPC Binary Response: Output Tensors
    FastAPI->>Host: Execute Non-Maximum Suppression (NMS) & ByteTrack
    Note over Host: Filter confidence >= 0.25<br/>Scale bboxes to original resolution<br/>Compute density, speed, wait times
    FastAPI-->>Client: HTTP 200 OK (Annotated Base64 JPEG + JSON Telemetry)
```

1. **Ingress:** Client posts image/video frames to FastAPI.
2. **Preprocessing:** Frame is decoded, letterboxed to $640 \times 640$, normalized to $[0, 1]$, and converted to float tensor format.
3. **Dispatch:** FastAPI dispatches tensor via gRPC to Triton.
4. **Dynamic Batching:** Triton gathers concurrent requests into a unified batch.
5. **Execution:** TensorRT executes the pre-compiled FP16/INT8 plan across GPU Tensor Cores.
6. **Post-Processing (NMS):** Raw bounding box predictions are filtered using Non-Maximum Suppression (IoU threshold $0.45$, confidence threshold $0.25$).
7. **Telemetry Mapping:** Coordinates are mapped back to native resolution; tracking, density calculation, and signal identification are applied.
8. **Egress:** Client receives the telemetry package and displays results on the Cybernetic HUD.

---

## 4. Architectural Comparison: Development vs. Production

| Metric / Feature | VisionPort Development (Current AGY Setup) | VisionPort Production (Triton + TensorRT Setup) |
| :--- | :--- | :--- |
| **Model Runtime** | Ultralytics PyTorch / OpenCV CPU | NVIDIA TensorRT Runtime (`.engine`) |
| **Serving Layer** | Direct FastAPI In-Process Calls | FastAPI Gateway + NVIDIA Triton Server |
| **Precision** | FP32 | FP16 or INT8 Quantized |
| **Batching** | Sequential Single-Frame ($B=1$) | Dynamic Adaptive Batching ($B=4$ to $16$) |
| **Average Latency** | $25\text{ms} - 40\text{ms}$ (CPU) | **$2\text{ms} - 5\text{ms}$ (GPU TensorRT)** |
| **Throughput** | $25 - 40\text{ FPS}$ | **$350 - 600+\text{ FPS}$** |
| **Multi-Camera Scalability**| Limited to 1–2 simultaneous video feeds | **Dozens of simultaneous RTSP video streams** |

---

## 5. Summary for Coursework Submission

- **Session 2 Focus:** Understanding how modern AI systems bridge the gap between high-level Python APIs (FastAPI) and bare-metal GPU acceleration (Triton + TensorRT).
- **Core Takeaway:** FastAPI handles the user and application domain, Triton orchestrates queues and concurrent scaling, and TensorRT ensures maximum hardware utilization through kernel fusion and precision calibration on NVIDIA GPUs.
