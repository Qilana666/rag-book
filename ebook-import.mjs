import 'dotenv/config';
import { parse } from 'path';
import {
  MilvusClient,
  DataType,
  MetricType,
  IndexType,
} from '@zilliz/milvus2-sdk-node';
import { OpenAIEmbeddings } from '@langchain/openai';
import { EPubLoader } from '@langchain/community/document_loaders/fs/epub';
import { RecursiveCharacterTextSplitter } from '@langchain/textsplitters';

const COLLECTION_NAME = 'ebook';
const VECTION_DIM = 1024;
const CHUNK_SIZE = 500;
const CHUNK_OVERLAP = 50;
const EPUB_FILE = './天龙八部.epub';

const ADDRESS = process.env.MILVUS_ADDRESS;
const TOKEN = process.env.MILVUS_TOKEN;
const BOOK_NAME = parse(EPUB_FILE).name;

const embeddings = new OpenAIEmbeddings({
  apiKey: process.env.OPENAI_API_KEY,
  model: process.env.EMBEDDING_MODEL_NAME,
  configuration: {
    baseURL: process.env.OPENAI_BASE_URL,
  },
  dimensions: VECTION_DIM,
});

const client = new MilvusClient({
  address: ADDRESS,
  token: TOKEN,
});

async function getEmbedding(text) {
  return embeddings.embedQuery(text);
}

async function ensureBookCollection() {
  const has = await client.hasCollection({ collection_name: COLLECTION_NAME });
  if (has.value) {
    console.log('集合已存在，删除旧集合...');
    await client.dropCollection({ collection_name: COLLECTION_NAME });
  }

  console.log('创建集合...');
  await client.createCollection({
    collection_name: COLLECTION_NAME,
    fields: [
      { name: 'id', data_type: DataType.VarChar, max_length: 100, is_primary_key: true },
      { name: 'book_id', data_type: DataType.VarChar, max_length: 100 },
      { name: 'book_name', data_type: DataType.VarChar, max_length: 100 },
      { name: 'chapter_num', data_type: DataType.Int32 },
      { name: 'index', data_type: DataType.Int32 },
      { name: 'content', data_type: DataType.VarChar, max_length: 10000 },
      { name: 'vector', data_type: DataType.FloatVector, dim: VECTION_DIM },
    ],
  });
  console.log('集合创建成功');

  await client.createIndex({
    collection_name: COLLECTION_NAME,
    field_name: 'vector',
    index_type: IndexType.IVF_FLAT,
    metric_type: MetricType.COSINE,
    params: { nlist: VECTION_DIM },
  });
  console.log('索引创建成功');

  try {
    await client.loadCollection({ collection_name: COLLECTION_NAME });
    console.log('集合加载成功');
  } catch {
    console.log('集合已处于加载状态');
  }
}

async function insertChunksBatch(chunks, bookId, chapterNum) {
  if (chunks.length === 0) return 0;

  const insertData = await Promise.all(
    chunks.map(async (chunk, chunkIndex) => {
      const vector = await getEmbedding(chunk);
      return {
        id: `${bookId}_${chapterNum}_${chunkIndex}`,
        book_id: bookId,
        book_name: BOOK_NAME,
        chapter_num: chapterNum,
        index: chunkIndex,
        content: chunk,
        vector,
      };
    }),
  );

  const result = await client.insert({
    collection_name: COLLECTION_NAME,
    data: insertData,
  });
  return Number(result.insert_cnt) || 0;
}

async function loadAndProcessEPub(bookId) {
  console.log('加载 EPUB 文件...');
  const loader = new EPubLoader(EPUB_FILE, { splitChapters: true });
  const documents = await loader.load();
  console.log(`共 ${documents.length} 个章节`);

  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: CHUNK_SIZE,
    chunkOverlap: CHUNK_OVERLAP,
  });

  let totalInserted = 0;
  for (let i = 0; i < documents.length; i++) {
    const chapter = documents[i];
    const content = chapter.pageContent;

    // 跳过内容过短的章节（封面、插图等）
    if (content.length < 100) {
      console.log(`跳过章节 ${i + 1}（内容过短：${content.length}字）`);
      continue;
    }

    console.log(`处理第 ${i + 1}/${documents.length} 章（${content.length}字）`);
    const chunks = await textSplitter.splitText(content);

    if (chunks.length === 0) continue;

    const count = await insertChunksBatch(chunks, bookId, i + 1);
    totalInserted += count;
    console.log(`  插入 ${count} 个片段，累计 ${totalInserted}`);
  }

  console.log(`\n导入完成！共插入 ${totalInserted} 个片段`);
}

async function main() {
  try {
    console.log('连接 Milvus...');
    await client.connectPromise;
    console.log('连接成功');

    await ensureBookCollection();
    await loadAndProcessEPub(1);
  } catch (err) {
    console.error('导入失败:', err.message);
  }
}

main();
