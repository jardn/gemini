import { Buffer } from "node:buffer";

export default {
  async fetch (request) {
    if (request.method === "OPTIONS") {
      return handleOPTIONS();
    }
    const errHandler = (err) => {
      console.error(err);
      return new Response(err.message, fixCors({ status: err.status ?? 500 }));
    };
    try {
      const auth = request.headers.get("Authorization");
      const apiKey = auth?.split(" ")[1];
      const assert = (success) => {
        if (!success) {
          throw new HttpError("The specified HTTP method is not allowed for the requested resource", 400);
        }
      };
      const { pathname } = new URL(request.url);
      switch (true) {
        case pathname.endsWith("/chat/completions"):
          assert(request.method === "POST");
          return handleCompletions(await request.json(), apiKey)
            .catch(errHandler);
        case pathname.endsWith("/responses"):
          assert(request.method === "POST");
          return handleResponses(await request.json(), apiKey)
            .catch(errHandler);
        case pathname.endsWith("/embeddings"):
          assert(request.method === "POST");
          return handleEmbeddings(await request.json(), apiKey)
            .catch(errHandler);
        case pathname.endsWith("/models"):
          assert(request.method === "GET");
          return handleModels(apiKey)
            .catch(errHandler);
        default:
          throw new HttpError("404 Not Found", 404);
      }
    } catch (err) {
      return errHandler(err);
    }
  }
};

class HttpError extends Error {
  constructor(message, status) {
    super(message);
    this.name = this.constructor.name;
    this.status = status;
  }
}

const fixCors = ({ headers, status, statusText }) => {
  headers = new Headers(headers);
  headers.set("Access-Control-Allow-Origin", "*");
  return { headers, status, statusText };
};

const handleOPTIONS = async () => {
  return new Response(null, {
    headers: {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "*",
      "Access-Control-Allow-Headers": "*",
    }
  });
};

const BASE_URL = "https://generativelanguage.googleapis.com";
const API_VERSION = "v1beta";

// https://github.com/google-gemini/generative-ai-js/blob/cf223ff4a1ee5a2d944c53cddb8976136382bee6/src/requests/request.ts#L71
const API_CLIENT = "genai-js/0.21.0"; // npm view @google/generative-ai version
const makeHeaders = (apiKey, more) => ({
  "x-goog-api-client": API_CLIENT,
  ...(apiKey && { "x-goog-api-key": apiKey }),
  ...more
});

async function handleModels (apiKey) {
  const response = await fetch(`${BASE_URL}/${API_VERSION}/models`, {
    headers: makeHeaders(apiKey),
  });
  let { body } = response;
  if (response.ok) {
    const { models } = JSON.parse(await response.text());
    body = JSON.stringify({
      object: "list",
      data: models.map(({ name }) => ({
        id: name.replace("models/", ""),
        object: "model",
        created: 0,
        owned_by: "",
      })),
    }, null, "  ");
  }
  return new Response(body, fixCors(response));
}

const DEFAULT_EMBEDDINGS_MODEL = "text-embedding-004";
async function handleEmbeddings (req, apiKey) {
  if (typeof req.model !== "string") {
    throw new HttpError("model is not specified", 400);
  }
  if (!Array.isArray(req.input)) {
    req.input = [ req.input ];
  }
  let model;
  if (req.model.startsWith("models/")) {
    model = req.model;
  } else {
    req.model = DEFAULT_EMBEDDINGS_MODEL;
    model = "models/" + req.model;
  }
  const response = await fetch(`${BASE_URL}/${API_VERSION}/${model}:batchEmbedContents`, {
    method: "POST",
    headers: makeHeaders(apiKey, { "Content-Type": "application/json" }),
    body: JSON.stringify({
      "requests": req.input.map(text => ({
        model,
        content: { parts: { text } },
        outputDimensionality: req.dimensions,
      }))
    })
  });
  let { body } = response;
  if (response.ok) {
    const { embeddings } = JSON.parse(await response.text());
    body = JSON.stringify({
      object: "list",
      data: embeddings.map(({ values }, index) => ({
        object: "embedding",
        index,
        embedding: values,
      })),
      model: req.model,
    }, null, "  ");
  }
  return new Response(body, fixCors(response));
}

const DEFAULT_MODEL = "gemini-1.5-pro-latest";
async function handleCompletions (req, apiKey) {
  let model = DEFAULT_MODEL;
  switch(true) {
    case typeof req.model !== "string":
      break;
    case req.model.startsWith("models/"):
      model = req.model.substring(7);
      break;
    case req.model.startsWith("gemini-"):
    case req.model.startsWith("learnlm-"):
      model = req.model;
  }
  const TASK = req.stream ? "streamGenerateContent" : "generateContent";
  let url = `${BASE_URL}/${API_VERSION}/models/${model}:${TASK}`;
  if (req.stream) { url += "?alt=sse"; }
  const response = await fetch(url, {
    method: "POST",
    headers: makeHeaders(apiKey, { "Content-Type": "application/json" }),
    body: JSON.stringify(await transformRequest(req, model)), // try
  });

  let body = response.body;
  if (response.ok) {
    let id = generateChatcmplId(); //"chatcmpl-8pMMaqXMK68B3nyDBrapTDrhkHBQK";
    if (req.stream) {
      body = response.body
        .pipeThrough(new TextDecoderStream())
        .pipeThrough(new TransformStream({
          transform: parseStream,
          flush: parseStreamFlush,
          buffer: "",
        }))
        .pipeThrough(new TransformStream({
          transform: toOpenAiStream,
          flush: toOpenAiStreamFlush,
          streamIncludeUsage: req.stream_options?.include_usage,
          model, id, last: [],
        }))
        .pipeThrough(new TextEncoderStream());
    } else {
      body = await response.text();
      body = processCompletionsResponse(JSON.parse(body), model, id);
    }
  }
  return new Response(body, fixCors(response));
}

const harmCategory = [
  "HARM_CATEGORY_HATE_SPEECH",
  "HARM_CATEGORY_SEXUALLY_EXPLICIT",
  "HARM_CATEGORY_DANGEROUS_CONTENT",
  "HARM_CATEGORY_HARASSMENT",
  "HARM_CATEGORY_CIVIC_INTEGRITY",
];
const safetySettings = harmCategory.map(category => ({
  category,
  threshold: "BLOCK_NONE",
}));
const fieldsMap = {
  stop: "stopSequences",
  n: "candidateCount", // not for streaming
  max_tokens: "maxOutputTokens",
  max_completion_tokens: "maxOutputTokens",
  temperature: "temperature",
  top_p: "topP",
  top_k: "topK", // non-standard
  frequency_penalty: "frequencyPenalty",
  presence_penalty: "presencePenalty",
};
// 思考档位映射：Gemini 3 用 thinkingLevel，2.5 用 thinkingBudget，二者不能同时发送。
const thinkingLevelMap = {
  none: "minimal", minimal: "minimal", low: "low", medium: "medium",
  high: "high", xhigh: "xhigh",
};
const thinkingBudgetMap = {
  none: 0, minimal: 1024, low: 1024, medium: 8192, high: 24576,
};
const transformThinkingConfig = (req, model) => {
  const raw = req.reasoning_effort;
  if (typeof raw !== "string") { return; }
  const effort = raw.toLowerCase();
  if (!(effort in thinkingLevelMap)) { return; }
  const match = /^gemini-(\d+)(?:\.(\d+))?/.exec(model || "");
  if (!match) { return; }
  const major = Number(match[1]);
  const minor = Number(match[2] || 0);
  const useLevel = major >= 3;
  if (!useLevel && !(major === 2 && minor >= 5)) { return; }
  if (effort === "none" && !useLevel) {
    return { thinkingBudget: 0 };
  }
  if (useLevel) {
    return {
      thinkingLevel: thinkingLevelMap[effort],
      includeThoughts: effort !== "none",
    };
  }
  return {
    thinkingBudget: thinkingBudgetMap[effort],
    includeThoughts: effort !== "none",
  };
};

const transformConfig = (req, model) => {
  let cfg = {};
  //if (typeof req.stop === "string") { req.stop = [req.stop]; } // no need
  for (let key in req) {
    const matchedKey = fieldsMap[key];
    if (matchedKey) {
      cfg[matchedKey] = req[key];
    }
  }
  const thinkingConfig = transformThinkingConfig(req, model);
  if (thinkingConfig) { cfg.thinkingConfig = thinkingConfig; }
  if (req.response_format) {
    switch(req.response_format.type) {
      case "json_schema":
        cfg.responseSchema = req.response_format.json_schema?.schema;
        if (cfg.responseSchema && "enum" in cfg.responseSchema) {
          cfg.responseMimeType = "text/x.enum";
          break;
        }
        // eslint-disable-next-line no-fallthrough
      case "json_object":
        cfg.responseMimeType = "application/json";
        break;
      case "text":
        cfg.responseMimeType = "text/plain";
        break;
      default:
        throw new HttpError("Unsupported response_format.type", 400);
    }
  }
  return cfg;
};

const parseImg = async (url) => {
  let mimeType, data;
  if (url.startsWith("http://") || url.startsWith("https://")) {
    try {
      const response = await fetch(url);
      if (!response.ok) {
        throw new Error(`${response.status} ${response.statusText} (${url})`);
      }
      mimeType = response.headers.get("content-type");
      data = Buffer.from(await response.arrayBuffer()).toString("base64");
    } catch (err) {
      throw new Error("Error fetching image: " + err.toString());
    }
  } else {
    const match = url.match(/^data:(?<mimeType>.*?)(;base64)?,(?<data>.*)$/);
    if (!match) {
      throw new Error("Invalid image data: " + url);
    }
    ({ mimeType, data } = match.groups);
  }
  return {
    inlineData: {
      mimeType,
      data,
    },
  };
};

const transformMsg = async ({ role, content }) => {
  const parts = [];
  if (!Array.isArray(content)) {
    // system, user: string
    // assistant: string or null (Required unless tool_calls is specified.)
    parts.push({ text: content });
    return { role, parts };
  }
  // user:
  // An array of content parts with a defined type.
  // Supported options differ based on the model being used to generate the response.
  // Can contain text, image, or audio inputs.
  for (const item of content) {
    switch (item.type) {
      case "text":
        parts.push({ text: item.text });
        break;
      case "image_url":
        parts.push(await parseImg(item.image_url.url));
        break;
      case "input_audio":
        parts.push({
          inlineData: {
            mimeType: "audio/" + item.input_audio.format,
            data: item.input_audio.data,
          }
        });
        break;
      default:
        throw new TypeError(`Unknown "content" item type: "${item.type}"`);
    }
  }
  if (content.every(item => item.type === "image_url")) {
    parts.push({ text: "" }); // to avoid "Unable to submit request because it must have a text parameter"
  }
  return { role, parts };
};

const transformMessages = async (messages) => {
  if (!messages) { return; }
  const contents = [];
  let system_instruction;
  for (const item of messages) {
    if (item.role === "system") {
      delete item.role;
      system_instruction = await transformMsg(item);
    } else {
      item.role = item.role === "assistant" ? "model" : "user";
      contents.push(await transformMsg(item));
    }
  }
  if (system_instruction && contents.length === 0) {
    contents.push({ role: "model", parts: { text: " " } });
  }
  //console.info(JSON.stringify(contents, 2));
  return { system_instruction, contents };
};

// OpenAI's built-in web_search tool has no direct equivalent in the OpenAI
// wire format understood by Gemini; Gemini exposes it as native Google Search
// grounding. Map both current and preview tool names here.
const transformTools = (tools) => {
  if (!Array.isArray(tools)) { return; }
  const result = [];
  for (const tool of tools) {
    if (tool?.type === "web_search" || tool?.type === "web_search_preview") {
      result.push({ google_search: {} });
    }
  }
  return result.length ? result : undefined;
};

const transformRequest = async (req, model) => {
  const body = {
    ...await transformMessages(req.messages),
    safetySettings,
    generationConfig: transformConfig(req, model),
  };
  const tools = transformTools(req.tools);
  if (tools) { body.tools = tools; }
  return body;
};

const generateChatcmplId = () => {
  const characters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const randomChar = () => characters[Math.floor(Math.random() * characters.length)];
  return "chatcmpl-" + Array.from({ length: 29 }, randomChar).join("");
};

const reasonsMap = { //https://ai.google.dev/api/rest/v1/GenerateContentResponse#finishreason
  //"FINISH_REASON_UNSPECIFIED": // Default value. This value is unused.
  "STOP": "stop",
  "MAX_TOKENS": "length",
  "SAFETY": "content_filter",
  "RECITATION": "content_filter",
  //"OTHER": "OTHER",
  // :"function_call",
};
const SEP = "\n\n|>";
// thought part 是模型的思考摘要，走 reasoning_content；只有签名的空 part 直接跳过。
const splitParts = (parts) => {
  const content = [], reasoning = [];
  for (const part of parts || []) {
    if (typeof part.text !== "string") { continue; }
    if (part.thought) {
      if (part.text) { reasoning.push(part.text); }
    } else {
      content.push(part.text);
    }
  }
  return { content: content.join(SEP), reasoning: reasoning.join(SEP) };
};
const transformCandidates = (key, cand) => {
  const { content, reasoning } = splitParts(cand.content?.parts);
  const message = { role: "assistant", content };
  if (reasoning) { message.reasoning_content = reasoning; }
  return {
    index: cand.index || 0, // 0-index is absent in new -002 models response
    [key]: message,
    logprobs: null,
    finish_reason: reasonsMap[cand.finishReason] || cand.finishReason,
  };
};
const transformCandidatesMessage = transformCandidates.bind(null, "message");
const transformCandidatesDelta = transformCandidates.bind(null, "delta");

const transformUsage = (data) => ({
  completion_tokens: data.candidatesTokenCount,
  prompt_tokens: data.promptTokenCount,
  total_tokens: data.totalTokenCount
});

const processCompletionsResponse = (data, model, id) => {
  return JSON.stringify({
    id,
    choices: data.candidates.map(transformCandidatesMessage),
    created: Math.floor(Date.now()/1000),
    model,
    //system_fingerprint: "fp_69829325d0",
    object: "chat.completion",
    usage: transformUsage(data.usageMetadata),
  });
};

const responseLineRE = /^data: (.*)(?:\n\n|\r\r|\r\n\r\n)/;
async function parseStream (chunk, controller) {
  chunk = await chunk;
  if (!chunk) { return; }
  this.buffer += chunk;
  do {
    const match = this.buffer.match(responseLineRE);
    if (!match) { break; }
    controller.enqueue(match[1]);
    this.buffer = this.buffer.substring(match[0].length);
  } while (true); // eslint-disable-line no-constant-condition
}
async function parseStreamFlush (controller) {
  if (this.buffer) {
    console.error("Invalid data:", this.buffer);
    controller.enqueue(this.buffer);
  }
}

function transformResponseStream (data, stop, first) {
  const item = transformCandidatesDelta(data.candidates[0]);
  if (stop) { item.delta = {}; } else { item.finish_reason = null; }
  if (first) { item.delta.content = ""; } else { delete item.delta.role; }
  const output = {
    id: this.id,
    choices: [item],
    created: Math.floor(Date.now()/1000),
    model: this.model,
    //system_fingerprint: "fp_69829325d0",
    object: "chat.completion.chunk",
  };
  if (data.usageMetadata && this.streamIncludeUsage) {
    output.usage = stop ? transformUsage(data.usageMetadata) : null;
  }
  return "data: " + JSON.stringify(output) + delimiter;
}
const delimiter = "\n\n";
async function toOpenAiStream (chunk, controller) {
  const transform = transformResponseStream.bind(this);
  const line = await chunk;
  if (!line) { return; }
  let data;
  try {
    data = JSON.parse(line);
  } catch (err) {
    console.error(line);
    console.error(err);
    const length = this.last.length || 1; // at least 1 error msg
    const candidates = Array.from({ length }, (_, index) => ({
      finishReason: "error",
      content: { parts: [{ text: err }] },
      index,
    }));
    data = { candidates };
  }
  const cand = data.candidates[0];
  console.assert(data.candidates.length === 1, "Unexpected candidates count: %d", data.candidates.length);
  cand.index = cand.index || 0; // absent in new -002 models response
  if (!this.last[cand.index]) {
    controller.enqueue(transform(data, false, "first"));
  }
  this.last[cand.index] = data;
  if (cand.content) { // prevent empty data (e.g. when MAX_TOKENS)
    controller.enqueue(transform(data));
  }
}
async function toOpenAiStreamFlush (controller) {
  const transform = transformResponseStream.bind(this);
  if (this.last.length > 0) {
    for (const data of this.last) {
      controller.enqueue(transform(data, "stop"));
    }
    controller.enqueue("data: [DONE]" + delimiter);
  }
}

// ---------- Responses API compatibility ----------
// GoWisp's web-search toggle calls POST /responses with
// tools: [{ type: "web_search" }]. Gemini implements the same capability as
// Google Search grounding, so translate the request and the stream back into
// the Responses API shapes the client expects.

const generateResponseId = () => {
  const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  return "resp_" + Array.from({ length: 24 }, () =>
    chars[Math.floor(Math.random() * chars.length)]).join("");
};

const responsesMessages = (req) => {
  const messages = [];
  if (typeof req.instructions === "string" && req.instructions.trim()) {
    messages.push({ role: "system", content: req.instructions });
  }
  const items = typeof req.input === "string"
    ? [{ role: "user", content: req.input }]
    : Array.isArray(req.input) ? req.input : [];
  for (const item of items) {
    const role = item?.role === "assistant" || item?.role === "model" ? "assistant" : "user";
    let content = item?.content;
    if (Array.isArray(content)) {
      content = content.map(part => (
        part?.type === "input_text" || part?.type === "output_text"
          ? { type: "text", text: part.text }
          : part
      ));
    }
    messages.push({
      role,
      content: typeof content === "string" || Array.isArray(content) ? content : "",
    });
  }
  return messages;
};

const transformAnnotations = (candidate) => (candidate?.groundingMetadata?.groundingChunks || [])
  .map(chunk => chunk?.web)
  .filter(Boolean)
  .map(web => ({ type: "url_citation", url: web.uri, title: web.title || web.uri }));

const buildResponseObject = ({ id, model, content, reasoning, annotations, usage }) => {
  const suffix = id.startsWith("resp_") ? id.slice(5) : id;
  const output = [];
  if (reasoning) {
    output.push({
      type: "reasoning",
      id: "rs_" + suffix,
      status: "completed",
      summary: [{ type: "summary_text", text: reasoning }],
    });
  }
  output.push({
    type: "message",
    id: "msg_" + suffix,
    status: "completed",
    role: "assistant",
    content: [{ type: "output_text", text: content, annotations: annotations || [] }],
  });
  const response = {
    id,
    object: "response",
    created_at: Math.floor(Date.now() / 1000),
    status: "completed",
    model,
    output,
  };
  if (usage) {
    response.usage = {
      input_tokens: usage.promptTokenCount,
      output_tokens: usage.candidatesTokenCount,
      total_tokens: usage.totalTokenCount,
      output_tokens_details: { reasoning_tokens: usage.thoughtsTokenCount || 0 },
    };
  }
  return response;
};

const sseEvent = (event, data) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;

async function toResponsesStream (chunk, controller) {
  const line = await chunk;
  if (!line) { return; }
  let data;
  try {
    data = JSON.parse(line);
  } catch (err) {
    console.error(err);
    return;
  }
  const candidate = data.candidates?.[0];
  const parts = candidate?.content?.parts || [];
  if (data.usageMetadata) { this.usage = data.usageMetadata; }
  if (candidate?.groundingMetadata) {
    this.annotations = transformAnnotations(candidate);
  }
  for (const part of parts) {
    if (typeof part.text !== "string" || !part.text) { continue; }
    if (part.thought) {
      this.hasReasoning = true;
      this.reasoning += part.text;
      controller.enqueue(sseEvent("response.reasoning_summary_text.delta", {
        type: "response.reasoning_summary_text.delta",
        item_id: this.reasoningItemId,
        output_index: 0,
        summary_index: 0,
        delta: part.text,
      }));
    } else {
      this.content += part.text;
      controller.enqueue(sseEvent("response.output_text.delta", {
        type: "response.output_text.delta",
        item_id: this.messageItemId,
        output_index: this.hasReasoning ? 1 : 0,
        content_index: 0,
        delta: part.text,
      }));
    }
  }
}

async function toResponsesStreamFlush (controller) {
  controller.enqueue(sseEvent("response.completed", {
    type: "response.completed",
    response: buildResponseObject({
      id: this.id,
      model: this.model,
      content: this.content,
      reasoning: this.reasoning,
      annotations: this.annotations,
      usage: this.usage,
    }),
  }));
  controller.enqueue("data: [DONE]" + delimiter);
}

async function handleResponses (req, apiKey) {
  let model = DEFAULT_MODEL;
  const requested = typeof req.model === "string" ? req.model : "";
  if (requested.startsWith("models/")) {
    model = requested.substring(7);
  } else if (requested.startsWith("gemini-") || requested.startsWith("learnlm-")) {
    model = requested;
  }
  const chatReq = {
    model,
    messages: responsesMessages(req),
    stream: !!req.stream,
    reasoning_effort: typeof req.reasoning?.effort === "string" ? req.reasoning.effort : undefined,
    max_tokens: req.max_output_tokens,
    temperature: req.temperature,
    top_p: req.top_p,
    tools: req.tools,
  };
  const TASK = chatReq.stream ? "streamGenerateContent" : "generateContent";
  let url = `${BASE_URL}/${API_VERSION}/models/${model}:${TASK}`;
  if (chatReq.stream) { url += "?alt=sse"; }
  const response = await fetch(url, {
    method: "POST",
    headers: makeHeaders(apiKey, { "Content-Type": "application/json" }),
    body: JSON.stringify(await transformRequest(chatReq, model)),
  });
  let body = response.body;
  if (response.ok) {
    const id = generateResponseId();
    if (chatReq.stream) {
      body = response.body
        .pipeThrough(new TextDecoderStream())
        .pipeThrough(new TransformStream({
          transform: parseStream,
          flush: parseStreamFlush,
          buffer: "",
        }))
        .pipeThrough(new TransformStream({
          transform: toResponsesStream,
          flush: toResponsesStreamFlush,
          id, model, content: "", reasoning: "", annotations: [],
          usage: undefined, hasReasoning: false,
          reasoningItemId: "rs_" + id.slice(5),
          messageItemId: "msg_" + id.slice(5),
        }))
        .pipeThrough(new TextEncoderStream());
    } else {
      const data = JSON.parse(await response.text());
      const candidate = data.candidates?.[0];
      const { content, reasoning } = splitParts(candidate?.content?.parts);
      body = JSON.stringify(buildResponseObject({
        id, model, content, reasoning,
        annotations: transformAnnotations(candidate),
        usage: data.usageMetadata,
      }), null, "  ");
    }
  }
  return new Response(body, fixCors(response));
}