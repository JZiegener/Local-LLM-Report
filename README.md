# 📄 Local LLM Hardware Investment Report  
**Prepared for:** George Nicolas D'Andrea  
**Prepared by:** Jeffrey Ziegener
**Date:** 2025-11-25 

---

## Table of Contents  

| Section | 
|---------|
| 1. Executive Summary | 
| 2. AI Workloads & Hardware Requirements |
| 3. Model Landscape & Memory Footprint | 
| 4. Vector & Graph Databases | 
| 5. GPU Selection Matrix | 
| 6. Software Stack Overview | 
| 7. Market Outlook & Monetisation | 
| 8. Example Builds |

---

## 1. Executive Summary  

- **Objective:** Provide a clear, actionable roadmap for a local LLM deployment that balances cost, performance, and scalability.  
- **Key Findings:**  
  - Small‑to‑medium workloads can run effectively on consumer‑grade GPUs (RTX 4090 / RTX 3090).  
  - 7B and 20B Parameter models can be fun in full FP16 Precision
  - High‑throughput inference or training at 30‑B+ token levels requires data‑center GPUs (A100, H100, A6000) or Multiple Consumer GPUs.  
  - OSS models (LLaMA‑2, Mistral, Stable Diffusion) deliver near‑proprietary performance while keeping licensing costs low.  
  - Monetising GPU time via a private “GPU‑as‑a‑Service” model can offset initial CAPEX.

---

## 2. AI Workloads & Hardware Requirements  

| **Workload** | **Typical Use‑Cases** | **Hardware Profile** | **Memory/Compute Needs** | **Ideal GPU Family** |
|--------------|-----------------------|----------------------|--------------------------|----------------------|
| **Training** | Pre‑training large LLMs, multi‑modal models (e.g., vision‑language) | Multi‑node clusters, NVLink / Infiniband interconnect | 80–320 GB VRAM per node, 100–1000 TFLOP/s | A100, H100, H100‑PCIe, NVIDIA DGX‑H |
| **Inference** | Real‑time chat, content moderation, recommendation | Single or dual‑GPU servers, low‑latency | 16–48 GB VRAM, 5–20 ms inference latency | RTX 4090, RTX 3090, RTX 3090 Ti, RTX 2080 Ti |
| **Fine‑tuning / Prompt‑Engineering** | Domain‑specific tuning, few‑shot learning | 48–80 GB VRAM, high memory bandwidth | 4–8 GB VRAM for 13‑B models, 32–48 GB for 70‑B | RTX 4090, RTX 3090, RTX 4090 Ti, A100 (32 GB) |
| **Image / Video Generation** | Stable Diffusion, DALL‑E‑style generation | 24–80 GB VRAM, CUDA‑aware training | 24–48 GB VRAM for SD‑XL, 80 GB for 8‑B diffusion | A30, A6000, RTX 3090, RTX 4090 |
| **Embedding & Retrieval** | Semantic search, vector search | CPU + GPU or GPU‑only, 8–16 GB VRAM | 2–4 GB VRAM for small models, 12–24 GB for 30‑B | RTX 3080, RTX 3090, RTX 4090 |
| **Graph‑Based Reasoning** | Knowledge‑graph inference, recommendation | Mixed CPU/GPU, moderate VRAM | 16–32 GB VRAM, CPU‑heavy | RTX 3090, RTX 4090, A10 |

> **Takeaway:**  
> • *Consumer‑grade GPUs* are sufficient for most inference, fine‑tuning, and embedding workloads.  
> • *Data‑center GPUs* are only justified for full‑scale training or high‑volume image generation.

---

## 3. Model Landscape & Memory Footprint  

### 3.1. Major Models by Size & Architecture  


| **Model Family**       | **Params**       | **Typical VRAM**       | **OSS / Commercial** | **Key Use-Cases**                                                                 |
|-------------------------|------------------|------------------------|----------------------|-----------------------------------------------------------------------------------|
| **LLaMA** (Meta)        | 7B, 13B, 33B, 65B | 14–130 GB (16-bit)     | OSS                  | Research, lightweight inference, customization (e.g., Llama-3 variants).          |
| **BLOOM** (BigScience)  | 176B             | 350+ GB (16-bit)       | OSS                  | Multilingual tasks, academic research, large-scale NLP benchmarks.              |
| **Falcon** (TII)        | 40B              | 80+ GB (16-bit)        | OSS                  | High-performance coding, enterprise applications, cost-effective deployment.    |
| **Mistral** (Mistral AI)| 7B, 70B          | 14–140 GB (16-bit)     | OSS                  | Cost-effective inference, lightweight applications, multilingual support.       |
| **Vicuna** (LMSYS)      | 7B–70B           | 14–140 GB (16-bit)     | OSS                  | Chatbots, fine-tuning, research.                                                |
| **Claude 3** (Anthropic)| 200B–500B (est.)  | 400+ GB (16-bit)       | Commercial           | Enterprise-grade reasoning, safety-critical systems, customer service.          |
| **GPT-4** (OpenAI)      | 1.75T–100T (est.)| 1000+ GB (16-bit)      | Commercial           | Complex reasoning, enterprise workflows, multimodal tasks (text + vision).      |
| **Gemini Ultra** (Google)| 1.5T            | 1000+ GB (16-bit)      | Commercial           | Multimodal reasoning, large-scale data processing, enterprise AI.               |
| **ERNIE Bot 4** (Baidu) | 100B             | 200+ GB (16-bit)       | Commercial           | Multilingual tasks, enterprise applications, Chinese-centric use cases.         |
| **Llama 3** (Meta)      | 8B, 70B, 405B     | 16–800+ GB (16-bit)    | OSS                  | Ultra-large-scale research, high-performance inference, open-source benchmarks. |


> **Model Trends**  
> • **OSS wave**: Meta, OpenAI, and the community are pushing larger open models (e.g., LLaMA‑2‑70B, Stable Diffusion‑XL).  
> • **Parameter‑Efficiency**: Models like Mistral‑7B achieve 90 % of GPT‑3 performance with ~10× fewer parameters.  
> • **Embeddings**: Models like `sentence-transformers/all-mpnet-base-v2` (345 M) provide high‑quality vectors for 30‑B+ models.  

### 3.2. Memory & Precision

| **Precision** | **Memory Savings** | **Typical Impact on Accuracy** |
|---------------|--------------------|--------------------------------|
| FP32 | Base | Full precision |
| FP16 (Tensor Core) | 2× | Negligible for inference |
| INT8 | 4× | Minor accuracy loss for embeddings, acceptable for chat |
| BF16 | 2× | Good for training on Ampere+ GPUs |

> **Recommendation:**  
> *Use FP16 or INT8 inference for consumer deployments; use BF16 or FP16 for training.*

---

## 4. Vector & Graph Databases  

In a homelab setting, vector and graph databases play complementary roles in enhancing the capabilities of large language models (LLMs). These databases address specific challenges in data storage, 
retrieval, and relationship modeling, enabling efficient integration with LLMs for tasks like semantic search, knowledge graph construction, and personalized recommendation systems. Below is an 
analysis of their use cases, differences, and hardware considerations for deployment in a homelab environment.  

---

### **Use Cases**  

**Vector Databases**  
1. **Semantic Search**: Store and query high-dimensional embeddings (e.g., from LLMs like BERT or LLaMA) to enable similarity-based retrieval of documents, images, or code.  
   - *Example*: A personal knowledge base where queries like "Find similar articles about quantum computing" return contextually relevant results.  
2. **Chatbot Memory**: Enhance chatbots with persistent memory by linking user interactions to vector embeddings for contextual continuity.  
3. **Multimodal Retrieval**: Combine text, image, or audio embeddings for cross-modal searches (e.g., finding images described in a text query).  

**Graph Databases**  
1. **Knowledge Graph Construction**: Model relationships between entities (e.g., people, organizations, events) for tasks like entity disambiguation or fact-checking.  
   - *Example*: A family history project where nodes represent individuals and edges represent genealogical relationships.  
2. **Recommendation Systems**: Build personalized recommendations by analyzing user behavior and item relationships (e.g., "Users who liked X also liked Y").  
3. **Fraud Detection**: Detect anomalies in transactional data by analyzing complex network patterns (e.g., unusual connections between accounts).  

---

### **Key Differences**  

| **Aspect**               | **Vector Databases**                          | **Graph Databases**                          |  
|--------------------------|-----------------------------------------------|-----------------------------------------------|  
| **Data Structure**       | Stores high-dimensional numerical vectors.     | Stores nodes (entities) and edges (relationships). |  
| **Query Logic**          | Uses similarity metrics (e.g., cosine similarity). | Uses graph traversal and pattern matching (e.g., Cypher queries). |  
| **Scalability**          | Optimized for dense vector operations.         | Excels at complex relationship queries.       |  
| **Use Case Fit**         | Semantic search, embeddings, multimodal data.  | Knowledge graphs, network analysis, fraud detection. |  

---

#### **Hardware Requirements for Homelab Deployment**  

**Vector Databases**  
- **GPU Acceleration**: Critical for fast vector similarity computations. A mid-tier GPU (e.g., NVIDIA RTX 3060 or 4060) is sufficient for small-scale workloads.  
- **RAM**: 16–32GB recommended to handle large embedding datasets in memory.  
- **Storage**: NVMe SSDs improve read/write speeds for embedding indexing (e.g., FAISS, Weaviate).  
- **Software**: Open-source tools like Milvus, Pinecone, or Qdrant simplify deployment.  

**Graph Databases**  
- **CPU Cores**: Graph traversal benefits from multi-core CPUs (e.g., AMD Ryzen 7 or Intel i7).  
- **RAM**: 32–64GB recommended for complex graph queries and in-memory graph processing.  
- **Storage**: SSDs are ideal for fast access to graph data (e.g., Neo4j, ArangoDB).  
- **Software**: Neo4j (community edition) or TigerGraph (open-source) are popular choices for homelab use.  

---

#### **Hybrid Workloads and Optimization**  
In practice, vector and graph databases can be combined for advanced applications. For example:  
- **Vector-Graph Integration**: Use a vector database for semantic search and a graph database to model relationships between search results.  
- **Hardware Synergy**: A homelab with a GPU (for vector workloads) and a CPU-heavy machine (for graph processing) can balance performance and cost.  

**Cost-Effective Alternatives**:  
- Use quantized LLM embeddings (e.g., 4-bit compression) to reduce vector database storage and computation demands.  
- Leverage cloud-based solutions (e.g., AWS Neptune for graph databases) if local hardware is constrained.  


---

## 5. GPU Selection Matrix  

| **Vendor** | **GPU** | **CUDA/ROCm** | **VRAM** | **Price (USD)** | ** Peak Power Consumption (Watts)* | Idle Power Consumption (Watts) |  **Notes** |
|------------|---------|--------------|----------|-----------------|-----------------------|-----------|
| NVIDIA | RTX 5090 | CUDA | 32 GB | $2,700 | 600 | 30 | Best consumer grade |
| NVIDIA | RTX 4090 | CUDA | 24 GB | $1,300 | 600 | 25-25 | Best for consumer inference |
| NVIDIA | RTX 3090 | CUDA | 24 GB | $1,000 | 450 | 15-30 | Strong performance, high power, Supports NVlink |
| NVIDIA | RTX 3060 12 GB | CUDA | 12 GB | $900 | 240 | 10-20| Good balance of cost/VRAM |
| NVIDIA | A30 | CUDA | 48 GB | $3,300 | 165 | 20-30 | Data‑center, NVLink |
| NVIDIA | A6000 | CUDA | 48 GB | $5,200 | 300 | 30-50  | Versatile for training & inference |
| NVIDIA | H100 | CUDA | 80 GB | $25,000+ | 350-700 | 40-60 | Training, large‑scale inference |
| AMD | Radeon RX 7900 XTX | Vulcan/ROCm | 24 GB | $880 | 350 | 16-30 | Emerging consumer option |
| AMD | Radeon R9700 XTX | Vulcan/ROCm | 32 GB | $1200 | 300 | 10 | 7900 with extra ram  |

> **Recommendation:** Stick with consumer video cards. The increase in performance for the datacenter cards comes at a steep monitary, power, and noise cost. 

### 5.1. Vendor Compatibility

- **CUDA**: Native to NVIDIA; extensive ecosystem (TensorRT, Triton, PyTorch).  
- **ROCm**: AMD’s open stack; limited to recent models, growing community.  
- **DirectML**: Cross‑vendor, Windows‑centric; not widely used for large LLMs.

> **Recommendation:** Stick with **CUDA** for maximum software support unless you have a strong AMD preference. The higher costs also go with higher performance in tokens/second and better software compatibility.

---

### 5.2. Overall Recommendation

> **Recommendation:** Go with the highest VRAM footprint you can, with a secondary selection crietria of lower power consumption. You can target support for particular model sizes

| Model Size | FP16 (2 B/param) | INT8 (1 B/param) | MXPF4 (0.5 B/param) | INT4 (0.5 B/param) |
|------------|------------------|------------------|---------------------|--------------------|
| **7 B** | ~14 GB | ~7 GB | ~3.5 GB | ~3.5 GB |
| **20 B** | ~40 GB | ~20 GB | ~10 GB | ~10 GB |
| **70 B** | ~140 GB | ~70 GB | ~35 GB | ~35 GB |
| **120 B** | ~240 GB | ~120 GB | ~60 GB | ~60 GB |

Note: The memory consumption above will vary based on the individual model in question. Increasing the context window will also increase the required memory footprint.
The major breakpoints the models seem to be designed for is ~16G memory, ~48GB, ~80GB. With even a single GPU, token performance is going to start in the low hundreds of tokens per second for many model sizes. 

## 6. Software Stack Overview  

A home‑lab aimed at large‑language‑model (LLM) workloads can be assembled around a set of lightweight, open‑source tools that cover everything from model inference to full‑blown fine‑tuning. The following sections outline the primary software categories, highlight key options, and explain how they fit together in a typical homelab environment.

---

### Inference  

| Tool | GPU / CPU support | Notes |
|------|-------------------|-------|
| **Ollama** | CUDA, ROCm, Metal, Vulkan | One‑command model deployment, built‑in REST API, supports a wide range of LLMs (LLaMA, Mistral, GPT‑Neo, etc.). |
| **llama.cpp** | CPU (with quantization), CUDA, ROCm, Metal, Vulkan, DirectML, OpenCL, OpenGL (via OGLM) | Extremely lightweight, supports multiple back‑ends to leverage the GPU you have. |
| **OpenVINO / Intel OneAPI** | Intel CPU/GPU | Optimized for Intel hardware, useful for high‑throughput inference on mid‑range servers. |
| **ONNX Runtime** | Multi‑backend (CUDA, DirectML, ROCm) | Allows running models exported to ONNX format with fine‑tuned performance. |

---

### Image Generation  

| Tool | Backend | Highlights |
|------|---------|------------|
| **Stable Diffusion WebUI (AUTOMATIC1111)** | CUDA, ROCm, Metal, Vulkan | Rich UI, plugin ecosystem, supports many SD variants. |
| **diffusers** (🤗) | CUDA, ROCm, CPU | Python API, supports Stable Diffusion, SDXL, and other diffusion models. |
| **ldm (latent diffusion models)** | CUDA, DirectML | Lightweight, easy integration into custom pipelines. |
| **Llama.cpp + SD** | Same back‑ends as Llama.cpp | Combines LLM and diffusion in a single, minimal dependency stack. |

---

### Automation  

| Tool | Strength | Typical Usage |
|------|----------|---------------|
| **n8n** | Low‑code, open‑source workflow engine | Orchestrates LLM calls, data ingestion, scheduling, and API integrations (Slack, GitHub, etc.). |
| **Airflow** | DAG‑based orchestration | Complex, multi‑step pipelines, scheduling, and backfilling. |
| **Zapier / Make** | Cloud‑based automation | Quick webhooks and integrations for non‑technical users (not ideal for a self‑hosted lab). |

---

### Retrieval‑Augmented Generation (RAG)  

| Tool | Backend | Key Features |
|------|---------|--------------|
| **LangChain / LangSmith** | Python | Multi‑vector store support, prompt templates, chaining. |
| **Weaviate** | GraphQL + vector search | Scalable vector store with hybrid semantic search. |
| **Qdrant** | Rust | Real‑time updates, low‑latency vector queries. |
| **Chroma** | Python / Go | Lightweight, local RAG for rapid prototyping. |

---

### Fine‑tuning  

| Tool | Back‑ends | Notes |
|------|-----------|-------|
| **Transformers (🤗) + Accelerate** | CUDA, ROCm, CPU | Flexible fine‑tuning pipeline, mixed‑precision support. |
| **FastChat** | CUDA, DirectML | Open‑source fine‑tuning framework for LLaMA and Vicuna. |
| **SFT (Supervised Fine‑Tuning)** | Any GPU | Script‑based fine‑tuning of LLaMA models. |
| **Llama.cpp training** | CPU, CUDA | Tiny‑scale fine‑tuning with quantization for edge devices. |

---

### Other Common Workflows  

| Workflow | Tool | Purpose |
|----------|------|---------|
| **Embeddings Generation** | Sentence‑Transformers, HuggingFace Hub | Create vector embeddings for semantic search. |
| **Prompt Engineering Sandbox** | OpenAI Playground, ChatGPT UI | Test and refine prompts before deploying locally. |
| **Model Benchmarking** | MLPerf, LLM Bench | Compare latency and throughput across hardware setups. |
| **Data Curation** | Pandas, jq | Clean and format datasets for training or inference. |

---

## Management and Monitoring  

| Category | Tool | Role in Homelab |
|----------|------|-----------------|
| **Virtualization & Containerization** | **Proxmox VE** | Runs VMs and LXC containers, provides GPU passthrough, snapshots, and centralized backups. |
| **Container Orchestration** | Docker Compose, K3s | Deploys services (Ollama, n8n, Chroma, etc.) with minimal overhead. |
| **Monitoring** | Prometheus + Grafana, Node‑Exporter, cAdvisor | Collects host, container, and GPU metrics; visual dashboards for performance tracking. |
| **Logging** | Loki + Grafana, EFK stack | Centralized log collection for all services, enabling quick troubleshooting. |
| **Resource Management** | cgroups, NVIDIA‑smi, Proxmox resource limits | Ensures CPU, memory, and GPU allocations are respected across workloads. |


---

## 7. Market Outlook & Monetisation  

| **Trend** | **Impact** | **Actionable Insight** |
|-----------|------------|------------------------|
| **GPU Supply Tightness** | Rising prices for H100, A100, and consumer class card | Consider second‑hand or older generation GPUs for cost‑saving |
| **DRM Supply Tightness** | Rising prices for RAM and video cards | Make purchase soon, or delay until months after bubble collapses |
| **Cloud GPU Time Inflation** | Prices up 20–30 % YoY | On‑prem deployment can lock in predictable CAPEX |
| **OSS Model Proliferation** | Near‑proprietary performance at zero licensing | Accelerate in‑house model pipelines |
| **Edge & Hybrid Deployments** | Low‑latency, privacy | Deploy smaller models (LLaMA3.2‑7B, Mistral‑7B) on consumer GPUs |
| **GPU‑as‑a‑Service (GPU‑aaS)** | New revenue streams | Offer inference-as-a-service to partners or internal teams |
| **AI‑Driven Automation Platforms** | n8n, Airflow integration | Automate repetitive tasks, create end‑to‑end pipelines |

> **Projection (2025‑2026):**  
> • GPU‑aaS pricing could reach $0.25–$0.35 per vGPU‑hour for inference workloads.  
> • Consumer‑grade GPUs will dominate small‑to‑medium workloads, with enterprise data‑center GPUs reserved for high‑throughput training.  
> • Prices for DRAM continue to rise.

---
## 8. Homelab‑Scale LLM Build Recommendations  

Below you’ll find a curated list of homelab builds that cover the most common LLM workloads—from slow‑inference large‑model serving on a Mac to high‑throughput image‑generation pipelines on a 
PCI‑E5‑ready server. Each subsection follows the same format:

| Item | Description |
|------|-------------|
| **Build** | A short name that captures the core hardware concept |
| **Target Workloads** | Typical LLM tasks the build is tuned for |
| **Hardware Overview** | Core components and architecture |
| **Estimated Performance** | Rough tokens per second (tps) or inference latency |
| **Estimated Cost** | Rough total out‑of‑pocket price in USD (prices are rounded and can vary by region) |
| **Benefits** | Why this build shines for its niche |
| **Considerations** | Key trade‑offs, caveats, or upgrade paths |

> **Note**: All costs are ball‑park figures based on current market prices (April 2025). Prices for GPUs, CPUs, and other components can fluctuate, so use this as a starting point rather than a hard 
quote.

---

### 8.1 Mac‑Centric Large‑Model Serving (512 GB M3 Ultra)

| Item | Details |
|------|---------|
| **Build** | **Apple‑M3‑Ultra‑512GB‑LLM** |
| **Target Workloads** | Serving *large* transformer models (100‑+ B parameters) via shared‑memory inference, e.g., GPT‑4‑style fine‑tuned models that benefit from the 512 GB unified memory pool. |
| **Hardware Overview** | • Apple M3 Ultra (48 Cores, 96 GPU cores)<br>• 512 GB unified memory<br>• 512 GB SSD (NVMe)<br>• macOS + Apple Silicon ML stack (CoreML, Metal) |
| **Estimated Performance** | 1–5 tokens / ms (≈ 200–1,000 tps) on 2‑B‑parameter models; slower for > 100 B models but still feasible thanks to the huge memory window. |
| **Estimated Cost** | ~ $8,000 – $9,000 (includes CPU, GPU, memory, storage, and enclosure). |
| **Benefits** | • One‑box, highly integrated solution with zero GPU maintenance.<br>• Zero‑latency for shared‑memory inference.<br>• Excellent power efficiency (≈ 200 W). |
| **Considerations** | • No external GPU expansion – stuck with the M3’s GPU.\br>• Limited to models that fit within 512 GB; very large models require model‑parallelism.<br>• macOS ecosystem limits 
certain open‑source frameworks (e.g., PyTorch still in transition). |

---

### 8.2 Consumer‑GPU Single‑Node Inference (32 GB RTX 4090)

| Item | Details |
|------|---------|
| **Build** | **Consumer‑GPU‑S1** |
| **Target Workloads** | Real‑time inference of 7 B–10 B models (e.g., Llama‑2‑7B, Mistral‑7B) or quantized variants of larger models. |
| **Hardware Overview** | • NVIDIA RTX 4090 (32 GB GDDR6X)<br>• Consumer motherboard (e.g., MSI Z790-A PRO)<br>• 64 GB DDR4 3200 MHz<br>• 1 TB NVMe SSD<br>• 650 W modular PSU<br>• Mid‑tower case |
| **Estimated Performance** | ~ 4,000–6,000 tps on 7 B models (FP16); ~ 12,000–15,000 tps on 4‑bit quantized 13 B models. |
| **Estimated Cost** | ~ $3,200 – $3,500. |
| **Benefits** | • Low‑latency, high‑throughput inference with minimal setup.<br>• Fully programmable GPU (CUDA, cuBLAS, Triton).<br>• Relatively affordable compared to server‑grade hardware. |
| **Considerations** | • 32 GB VRAM limits maximum unquantized model size.<br>• PCI‑E 4.0 bandwidth can become a bottleneck for very large batch sizes.<br>• Cooling must be managed to avoid thermal throttling. |

---

### 8.3 Multi‑GPU Consumer Inference (4×32 GB RTX 4090)

| Item | Details |
|------|---------|
| **Build** | **Consumer‑GPU‑S4** |
| **Target Workloads** | Ultra‑fast inference of models that fit within a single H100 (≈ 120 B parameters), such as GPT‑OSS‑120B, or very large 30 B–50 B models in 4‑bit/8‑bit quantized mode. |
| **Hardware Overview** | • 4 × NVIDIA RTX 4090 (128 GB VRAM total)<br>• Consumer motherboard (e.g., ASUS ROG Maximus Z790 Hero) with 6× PCI‑E 4.0 slots<br>• 128 GB DDR4 3200 MHz<br>• 2 TB NVMe SSD<br>• 1000 W modular PSU (80+ Platinum)<br>• High‑airflow case (e.g., Corsair 4000D Airflow) |
| **Estimated Performance** | 80–120 tps per GPU → ~ 320–480 tps combined for GPT‑OSS‑120B; higher for quantized workloads. |
| **Estimated Cost** | ~ $10,500 – $12,000. |
| **Benefits** | • Achieves throughput comparable to a single H100 at a fraction of the cost.<br>• Flexible for multi‑modal or chained inference pipelines.<br>• Can scale to larger VRAM by adding more GPUs. |
| **Considerations** | • PCI‑E 4.0 bandwidth may become saturated (oversubscription).<br>• Heat density is high; requires robust cooling and airflow.<br>• GPU cost dominates; future GPU price drops will change economics. |

---

### 8.4 Server‑Class Image / Video Generation Pipeline

| Item | Details |
|------|---------|
| **Build** | **Server‑ImageGen‑S4** |
| **Target Workloads** | Real‑time image generation (Stable Diffusion, Stable Diffusion XL) and video synthesis (Make-A-Video, T4, etc.). |
| **Hardware Overview** | • 4 × NVIDIA RTX 4090 (or 4 × A6000) 32 GB VRAM<br>• Server‑grade motherboard (e.g., Supermicro MBD-X12SCL-F) with 6× Gen 5 PCI‑E 4.0 lanes<br>• 256 GB DDR5 4800 MHz<br>• 
4 TB NVMe SSD (PCI‑E 5.0)<br>• 2x 1200 W modular PSU (80+ Titanium)<br>• Full‑size chassis with active cooling |
| **Estimated Performance** | 3–5 fps for SDXL 1024×1024 images; 1–2 fps for 4K video generation; throughput scales linearly with GPU count. |
| **Estimated Cost** | ~ $11,800 – $13,500. |
| **Benefits** | • Gen 5 PCI‑E and DDR5 maximize bandwidth, critical for large tensor pipelines.<br>• Dedicated server chassis handles sustained thermal load.<br>• Ideal for studios or content‑creation teams needing high‑throughput video synthesis. |
| **Considerations** | • Power consumption ≈ 4 kW during peak workloads.<br>• Cost of server‑grade components is higher than consumer equivalents.<br>• Requires robust networking if integrated into a larger rendering farm. |

---

### 8.5 Edge‑Inference Build (Low Power, 8 GB GPU)

| Item | Details |
|------|---------|
| **Build** | **Edge‑GPU‑S1** |
| **Target Workloads** | On‑device inference of 2 B–3 B models (e.g., Llama‑2‑3B) or highly compressed models (4‑bit/8‑bit) for deployment on a small form factor. |
| **Hardware Overview** | • NVIDIA RTX 3060 12 GB GDDR6<br>• Mini‑ITX motherboard (e.g., ASUS ROG Strix Z590-I Gaming)<br>• 32 GB DDR4 3200 MHz<br>• 512 GB NVMe SSD<br>• 300 W PSU<br>• Mini‑tower 
case |
| **Estimated Performance** | 800–1,200 tps on 3 B models; 3,000–4,000 tps on 4‑bit quantized variants. |
| **Estimated Cost** | ~ $1,200 – $1,400. |
| **Benefits** | • Very low power draw (~ 200 W) suitable for remote or mobile deployments.<br>• Small footprint, easy to ship and install.<br>• Still offers competitive throughput for small‑model 
inference. |
| **Considerations** | • 12 GB VRAM limits you to mid‑size models.<br>• Not suitable for large‑model training or heavy multi‑modal workloads.<br>• Heat management is simpler but still needed for 
sustained use. |

---

### 8.6 Distributed GPU Training (2‑Node 4‑GPU Cluster)

| Item | Details |
|------|---------|
| **Build** | **Dist‑Train‑S4x2** |
| **Target Workloads** | Large‑scale distributed training of 30 B–100 B models, using model‑parallelism across two nodes. |
| **Hardware Overview** | • 2 nodes, each with:<br> • 4 × NVIDIA RTX 4090 (128 GB VRAM per node)<br> • Intel Xeon W‑3235 (28 Cores, 56 Threads) 3.1 GHz<br> • 256 GB DDR4 3200 MHz<br> • 2 TB NVMe SSD 
per node<br> • 1000 W PSU per node<br>• 10 GbE Mellanox ConnectX‑6 Dual‑Port NICs (for inter‑node GPU‑to‑GPU communication)<br>• Rack‑mounted chassis or dual‑tower configuration |
| **Estimated Performance** | 1–2 B tokens per hour on 70 B model (with 8 GPUs total). |
| **Estimated Cost** | ~ $18,000 – $20,000 (GPU + server + networking). |
| **Benefits** | • Enables training that would otherwise require a single H100 or A100.<br>• Scalable: add more nodes or GPUs as needed.<br>• Leveraging NVLink (within node) + 10 GbE (between nodes) 
provides good bandwidth. |
| **Considerations** | • Requires robust networking and NVLink cables.<br>• Cooling and power management become critical in rack environments.<br>• Higher operational cost compared to single‑node 
inference builds. |

---

### 8.7 CPU‑Only Quantized Inference Build

| Item | Details |
|------|---------|
| **Build** | **CPU‑Quant‑S1** |
| **Target Workloads** | 4‑bit/8‑bit quantized models that fit within a 32‑core CPU’s cache (e.g., Tiny LLaMA, GPT‑NeoX‑Tiny). |
| **Hardware Overview** | • AMD Threadripper PRO 3975WX (32 Cores, 64 Threads) 3.7 GHz<br>• 256 GB DDR4 3200 MHz<br>• 2 TB NVMe SSD<br>• 800 W PSU<br>• Full‑size chassis with active cooling |
| **Estimated Performance** | 10–15 k tokens/s for Tiny LLaMA; 30–40 k tokens/s for 4‑bit GPT‑NeoX‑Tiny. |
| **Estimated Cost** | ~ $3,000 – $3,500. |
| **Benefits** | • Extremely low power (~ 350 W) for CPU‑only inference.<br>• No GPU cost; all software runs on CPU, simplifying deployment.<br>• Good for micro‑services or edge servers that cannot 
host GPUs. |
| **Considerations** | • Not suitable for larger models (> 10 B).<br>• Requires optimized CPU kernels (oneDNN, TVM) to reach high throughput.<br>• Latency is higher than GPU builds for comparable 
workloads. |

---

### 8.8 High‑Performance Reinforcement‑Learning (RL) Training Build

| Item | Details |
|------|---------|
| **Build** | **RL‑Train‑S1** |
| **Target Workloads** | RL‑HF, policy gradient, or RL‑with‑Simulations where GPU‑accelerated policy training is required. |
| **Hardware Overview** | • NVIDIA RTX 4090 (32 GB)<br>• Intel Core i9‑13900K (24 Cores, 32 Threads) 5.8 GHz<br>• 64 GB DDR5 4800 MHz<br>• 1 TB NVMe SSD<br>• 850 W PSU<br>• Mid‑tower case |
| **Estimated Performance** | 5–10 k steps/s for typical policy networks (≈ 2 B parameters) in simulation loops. |
| **Estimated Cost** | ~ $3,700 – $4,200. |
| **Benefits** | • Balanced CPU‑GPU mix for RL workloads that require heavy simulation on CPU and neural net updates on GPU.<br>• High clock speeds accelerate simulation and data preprocessing. |
| **Considerations** | • RL pipelines often need large memory bandwidth; DDR5 helps.<br>• GPU‑to‑CPU data transfer can become a bottleneck if not managed.<br>• Cooling must handle sustained 3‑4 kW 
load. |

### 8.9 Refurbished Datacenter 
| Item | Details |
|------|---------|
| **Build** | Inspur DGX V100 |
| **Target Workloads** | RL‑HF, policy gradient, or RL‑with‑Simulations where GPU‑accelerated policy training is required. |
| **Hardware Overview** | 8xV100 <br>• 2x Intel Gold 6148 20C 2.4GHz <br>• 512GB DDR4 <br>• | 1x 2TB SSD <br>• 850 W PSU<br>• 2U Rack‑mounted |
| **Estimated Performance** | 5–10 k steps/s for typical policy networks (≈ 2 B parameters) in simulation loops. |
| **Estimated Cost** | ~ $6,800 |
| **Benefits** | • Huge VRAM footprint, Low power consumption for the VRAM amount |
| **Considerations** | • Extremely loud <br> • Slower Inference performance |
---

## Summary & Next Steps

| Build                    | Ideal Use‑Case                          | Approx. Cost | Recommendation                                    |
| ------------------------ | --------------------------------------- | ------------ | ------------------------------------------------- |
| Apple‑M3‑Ultra‑512GB‑LLM | Large‑model inference on a single box   | $5k          | Great for Mac‑centric teams, zero‑GPU maintenance |
| Consumer‑GPU‑x1          | Real‑time inference of 7‑10 B models    | $3.2–3.5k    | Best value for moderate workloads                 |
| Consumer‑GPU‑x4          | Ultra‑fast inference of GPT‑OSS‑120B    | $10.5–12k    | Matches server GPU at lower cost                  |
| Server‑ImageGen‑x4       | High‑throughput image/video synthesis   | $11.8–13.5k  | Ideal for content studios                         |
| Edge‑GPU‑S1              | Low‑power inference                     | $1.2–1.4k    | Mobile or remote deployment                       |
| Dist‑Train‑S4x2          | Distributed training of 30–100 B models | $18–20k      | For research labs needing scale                   |
| CPU‑Quant‑S1             | Quantized small‑model inference         | $3–3.5k      | CPU‑only edge or micro‑service                    |
| RL‑Train‑S1              | RL policy training                      | $3.7–4.2k    | Balanced CPU‑GPU RL workloads                     |

---

## Summary

| Build | Ideal Use‑Case | Approx. Cost | Recommendation |
|-------|----------------|--------------|----------------|
| Apple‑M3‑Ultra‑512GB‑LLM | Large‑model inference on a single box | $8–9k | Great for Mac‑centric teams, zero‑GPU maintenance |
| Consumer‑GPU‑x1 | Real‑time inference of 7‑10 B models | $3.2–3.5k | Best value for moderate workloads |
| Consumer‑GPU‑x4 | Ultra‑fast inference of GPT‑OSS‑120B | $10.5–12k | Matches server GPU at lower cost |
| Server‑ImageGen‑x4 | High‑throughput image/video synthesis | $11.8–13.5k | Ideal for content studios |
| Edge‑GPU‑x1 | Low‑power inference | $1.2–1.4k | Mobile or remote deployment |
| Dist‑Train‑S4x2 | Distributed training of 30–100 B models | $18–20k | For research labs needing scale |
| CPU‑Quant‑S1 | Quantized small‑model inference | $3–3.5k | CPU‑only edge or micro‑service |
| RL‑Train‑S1 | RL policy training | $3.7–4.2k | Balanced CPU‑GPU RL workloads |

---

**Prepared by:**  
Jeffrey Ziegener
Low Flying Space Industires
2025-11-25
