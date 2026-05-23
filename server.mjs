import 'dotenv/config';
import { createServer } from 'http';
import { readFile } from 'fs/promises';
import { fileURLToPath } from 'url';
import { dirname, join } from 'path';
import { answerEbookQuestion, retrieveRelevantContent, streamAnswerFromRetrievedContent } from './ebook-query.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const PORT = Number(process.env.PORT || 3000);
const INDEX_PATH = join(__dirname, 'public', 'index.html');

const indexHtmlPromise = readFile(INDEX_PATH, 'utf8');

function sendJson(response, statusCode, data) {
    response.writeHead(statusCode, {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'no-store',
    });
    response.end(JSON.stringify(data));
}

function sendSseEvent(response, eventName, data) {
    response.write(`event: ${eventName}\n`);
    response.write(`data: ${JSON.stringify(data)}\n\n`);
}

function parseRequestBody(request) {
    return new Promise((resolve, reject) => {
        let body = '';

        request.on('data', (chunk) => {
            body += chunk;

            if (body.length > 1_000_000) {
                reject(new Error('请求体过大'));
                request.destroy();
            }
        });

        request.on('end', () => {
            if (!body) {
                resolve({});
                return;
            }

            try {
                resolve(JSON.parse(body));
            } catch (error) {
                reject(new Error('请求体不是合法 JSON'));
            }
        });

        request.on('error', reject);
    });
}

function normalizeSources(items = []) {
    return items.map((item) => ({
        id: item.id,
        bookName: item.book_name,
        bookId: item.book_id,
        chapterNum: item.chapter_num,
        index: item.index,
        content: item.content,
        score: typeof item.score === 'number' ? Number(item.score.toFixed(4)) : null,
    }));
}

function createAppServer() {
    return createServer(async (request, response) => {
        try {
            const url = new URL(request.url || '/', `http://${request.headers.host || 'localhost'}`);

            if (request.method === 'GET' && url.pathname === '/') {
                const html = await indexHtmlPromise;
                response.writeHead(200, {
                    'Content-Type': 'text/html; charset=utf-8',
                    'Cache-Control': 'no-store',
                });
                response.end(html);
                return;
            }

            if (request.method === 'GET' && url.pathname === '/api/health') {
                sendJson(response, 200, { ok: true });
                return;
            }

            if (request.method === 'POST' && url.pathname === '/api/query') {
                const body = await parseRequestBody(request);
                const question = typeof body.question === 'string' ? body.question.trim() : '';
                const k = Number.isInteger(body.k) ? body.k : 3;

                if (!question) {
                    sendJson(response, 400, {
                        ok: false,
                        message: '请输入问题',
                    });
                    return;
                }

                const result = await answerEbookQuestion(question, k);
                sendJson(response, 200, {
                    ok: true,
                    question,
                    answer: result.answer,
                    thinking: result.thinking || '',
                    sources: normalizeSources(result.retrievedContent),
                });
                return;
            }

            if (request.method === 'POST' && url.pathname === '/api/query/stream') {
                const body = await parseRequestBody(request);
                const question = typeof body.question === 'string' ? body.question.trim() : '';
                const k = Number.isInteger(body.k) ? body.k : 3;

                if (!question) {
                    sendJson(response, 400, {
                        ok: false,
                        message: '请输入问题',
                    });
                    return;
                }

                response.writeHead(200, {
                    'Content-Type': 'text/event-stream; charset=utf-8',
                    'Cache-Control': 'no-cache, no-transform',
                    Connection: 'keep-alive',
                });

                if (typeof response.flushHeaders === 'function') {
                    response.flushHeaders();
                }

                sendSseEvent(response, 'status', { message: '正在检索相关片段...' });
                let retrievedContent;
                try {
                    retrievedContent = await retrieveRelevantContent(question, k);
                } catch (error) {
                    const message = error?.message || '检索失败';
                    sendSseEvent(response, 'delta', { text: message });
                    sendSseEvent(response, 'done', { answer: message, thinking: '', sources: [] });
                    response.end();
                    return;
                }
                sendSseEvent(response, 'sources', { sources: normalizeSources(retrievedContent) });

                if (retrievedContent.length === 0) {
                    sendSseEvent(response, 'delta', { text: '没有检索到相关内容' });
                    sendSseEvent(response, 'done', { answer: '没有检索到相关内容', thinking: '', sources: [] });
                    response.end();
                    return;
                }

                let finalAnswer = '';
                let finalThinking = '';
                const streamResult = await streamAnswerFromRetrievedContent(question, retrievedContent, (deltaText, type) => {
                    if (type === 'thinking') {
                        finalThinking += deltaText;
                        sendSseEvent(response, 'thinking', { text: deltaText });
                    } else {
                        finalAnswer += deltaText;
                        sendSseEvent(response, 'delta', { text: deltaText });
                    }
                });

                finalAnswer = streamResult.answer || finalAnswer;
                finalThinking = streamResult.thinking || finalThinking;

                sendSseEvent(response, 'done', {
                    answer: finalAnswer,
                    thinking: finalThinking,
                    sources: normalizeSources(retrievedContent),
                });
                response.end();
                return;
            }

            sendJson(response, 404, {
                ok: false,
                message: '未找到接口',
            });
        } catch (error) {
            sendJson(response, 500, {
                ok: false,
                message: error.message || '服务器内部错误',
            });
        }
    });

}

async function listenWithFallback(startPort) {
    const maxAttempts = 10;

    for (let offset = 0; offset < maxAttempts; offset += 1) {
        const port = startPort + offset;
        const server = createAppServer();

        try {
            await new Promise((resolve, reject) => {
                const onError = (error) => {
                    server.off('listening', onListening);
                    reject(error);
                };

                const onListening = () => {
                    server.off('error', onError);
                    resolve();
                };

                server.once('error', onError);
                server.once('listening', onListening);
                server.listen(port);
            });

            console.log(`前端页面已启动：http://localhost:${port}`);
            return server;
        } catch (error) {
            if (error?.code !== 'EADDRINUSE') {
                throw error;
            }

            server.close();
        }
    }

    throw new Error(`端口 ${startPort} 到 ${startPort + maxAttempts - 1} 均被占用`);
}

await listenWithFallback(PORT);
