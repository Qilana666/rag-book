# 天龙八部 RAG 智能问答

基于 RAG（检索增强生成）技术的电子书问答系统。将《天龙八部》小说内容向量化存入 Milvus，通过语义检索找到相关片段，再由大模型生成回答。

## 技术栈

- **向量数据库**：Zilliz Cloud (Milvus) Serverless
- **Embedding**：阿里云 DashScope text-embedding-v3（1024 维）
- **LLM**：阿里云 DashScope qwen-plus（支持 thinking 模式）
- **前端**：原生 HTML/CSS/JS，SSE 流式输出
- **后端**：Node.js 原生 HTTP 服务

## 项目结构

```
├── server.mjs          # HTTP 服务，SSE 流式接口
├── ebook-query.mjs     # 向量检索 + LLM 流式回答
├── ebook-import.mjs    # EPUB 导入脚本（分块 → 向量化 → 写入 Milvus）
├── ebook-rag.mjs       # 命令行查询脚本
├── ebook-writer.mjs    # 写作辅助
├── 天龙八部.epub         # 数据源
├── public/index.html   # 前端页面（对话式 UI）
└── .env                # 环境变量配置
```

## 快速开始

### 1. 安装依赖

```bash
pnpm install
```

### 2. 配置环境变量

创建 `.env` 文件：

```env
MILVUS_ADDRESS=https://your-instance.serverless.ali-cn-hangzhou.cloud.zilliz.com.cn
MILVUS_TOKEN=your-milvus-token
OPENAI_API_KEY=sk-your-dashscope-api-key
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_NAME=qwen-plus
EMBEDDING_MODEL_NAME=text-embedding-v3
```

### 3. 导入数据

```bash
node ebook-import.mjs
```

将 epub 解析为文本片段（500 字/块），生成向量嵌入后写入 Milvus。

### 4. 启动服务

```bash
node server.mjs
```

浏览器打开 `http://localhost:3000` 即可使用。

## 功能特性

- **语义检索**：基于向量相似度搜索，而非关键词匹配
- **流式输出**：SSE 实时推送，打字机效果逐字显示
- **思考过程**：展示 AI 的推理过程（可折叠查看）
- **来源追溯**：显示检索到的小说片段及相似度分数
- **停止生成**：支持中途停止回答
- **对话历史**：自动保存到浏览器本地存储
