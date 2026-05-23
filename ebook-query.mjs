import 'dotenv/config';
import { fileURLToPath } from 'url';
import { resolve } from 'path';
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node';
import { OpenAIEmbeddings } from '@langchain/openai';
import OpenAI from 'openai';

const ADDRESS = process.env.MILVUS_ADDRESS;
const TOKEN = process.env.MILVUS_TOKEN;
const COLLECTION_NAME = 'ebook';
const VECTION_DIM = 1024;

const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.OPENAI_API_KEY,
  model: process.env.EMBEDDING_MODEL_NAME,
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL,
  },
  dimensions: VECTION_DIM,
});

// 独立的 OpenAI 客户端，用于直接流式调用以提取 reasoning_content
const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
  baseURL: process.env.OPENAI_BASE_URL,
});

let client = null;
let milvusConnected = false;
let milvusConnectionError = null;

function formatMilvusError(error) {
  const message = error?.message || '未知错误';

  if (/Name resolution failed|ENOTFOUND|EAI_AGAIN/i.test(message)) {
    return new Error(`Milvus 地址无法解析：${ADDRESS}`);
  }

  if (/UNAVAILABLE|connectPromise|connection/i.test(message)) {
    return new Error(`Milvus 连接失败：${message}`);
  }

  return error instanceof Error ? error : new Error(message);
}

async function getEmbedding(text) {
  return embeddings.embedQuery(text);
}

async function ensureCollectionLoaded() {
  await ensureMilvusConnected();
  if (!client) {
    return;
  }

  try {
    await client.loadCollection({
      collection_name: COLLECTION_NAME,
    });
  } catch (err) {
    console.log('Collection already loaded');
  }
}

async function ensureMilvusConnected() {
  if (milvusConnected) {
    return;
  }

  if (milvusConnectionError) {
    throw milvusConnectionError;
  }

  if (!ADDRESS || !TOKEN) {
    milvusConnectionError = new Error('Milvus 环境变量未配置完整');
    throw milvusConnectionError;
  }

  if (!client) {
    client = new MilvusClient({
      address: ADDRESS,
      token: TOKEN,
    });
  }

  try {
    await client.connectPromise.catch((error) => {
      milvusConnectionError = error;
      throw error;
    });
    milvusConnected = true;
  } catch (error) {
    milvusConnectionError = error;
    throw error;
  }
}

async function retrieveRelevantContent(question, k = 3) {
  await ensureMilvusConnected();
  if (!client) {
    throw new Error('Milvus 客户端未初始化');
  }

  const queryVector = await getEmbedding(question);
  const searchResult = await client.search({
    collection_name: COLLECTION_NAME,
    vector: queryVector,
    limit: k,
    metric_type: MetricType.COSINE,
    output_fields: ['id', 'content', 'book_id', 'chapter_num', 'index', 'book_name'],
  });

  return searchResult.results ?? [];
}

function buildPrompt(question, retrievedContent) {
  const context = retrievedContent
    .map((item, i) => {
      return `\n[片段${i + 1}]\n章节：第${item.chapter_num}章\n内容：${item.content}\n`;
    })
    .join('\n\n---\n\n');

  return `你是一个专业的《天龙八部》小说助手。基于小说内容回答问题，用准确、详细的语言。

请根据以下《天龙八部》小说片段内容回答问题：
${context}
用户问题：${question}

回答要求：
1.如果片段中有相关信息，请结合小说内容给出详情，准确的回答
2.可以综合多个片段的内容，提供完整的答案
3.如果片段中没有相关的信息，请如实告知用户
4.回答要准确，符合小说的情节和人物设定
5.可以引用原文内容来支持你的回答

AI助手的回答：`;
}

async function streamEbookQuestion(question, k = 3, onToken = () => { }) {
  try {
    const retrievedContent = await retrieveRelevantContent(question, k);

    if (retrievedContent.length === 0) {
      return {
        answer: '没有检索到相关内容',
        thinking: '',
        retrievedContent: [],
      };
    }

    return streamAnswerFromRetrievedContent(question, retrievedContent, onToken);
  } catch (err) {
    console.error('回答问题失败:', err.message);
    return {
      answer: `抱歉：处理你的问题时出现了错误。${formatMilvusError(err).message}`,
      thinking: '',
      retrievedContent: [],
    };
  }
}

async function streamAnswerFromRetrievedContent(question, retrievedContent, onToken = () => { }) {
  try {
    const prompt = buildPrompt(question, retrievedContent);

    const stream = await openai.chat.completions.create({
      model: process.env.MODEL_NAME,
      messages: [{ role: 'user', content: prompt }],
      stream: true,
      enable_thinking: true,
    });

    let thinking = '';
    let answer = '';

    for await (const chunk of stream) {
      const delta = chunk.choices?.[0]?.delta;
      if (!delta) continue;

      if (delta.reasoning_content) {
        thinking += delta.reasoning_content;
        onToken(delta.reasoning_content, 'thinking');
      }

      if (delta.content) {
        answer += delta.content;
        onToken(delta.content, 'answer');
      }
    }

    return {
      answer,
      thinking,
      retrievedContent,
    };
  } catch (err) {
    console.error('回答问题失败:', err.message);
    return {
      answer: '抱歉：处理你的问题时出现了错误',
      thinking: '',
      retrievedContent: [],
    };
  }
}

async function answerEbookQuestion(question, k = 3) {
  const result = await streamEbookQuestion(question, k);
  return result;
}

export { retrieveRelevantContent, answerEbookQuestion, streamEbookQuestion, streamAnswerFromRetrievedContent, ensureCollectionLoaded };

async function main() {
  try {
    console.log('Connection to Milvus...');
    await ensureMilvusConnected();
    await ensureCollectionLoaded();

    const question = process.argv.slice(2).join(' ').trim() || '谁的武功最厉害';
    const result = await answerEbookQuestion(question);

    console.log('问题：', question);
    if (result.thinking) {
      console.log('思考过程：', result.thinking);
    }
    console.log('回答：');
    console.log(result.answer);
  } catch (err) {
    console.log('Connect to Milvus failed', formatMilvusError(err).message);
  }
}

const isDirectRun = process.argv[1] && fileURLToPath(import.meta.url) === resolve(process.argv[1]);

if (isDirectRun) {
  main();
}
