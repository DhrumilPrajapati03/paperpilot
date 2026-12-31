const BASE = "/api/v1";
const KEY = "paperpilot-api-key";

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

// Set by the app: asks the user for a key and resolves once it is saved
let requestKey = async () => {};
export const onKeyNeeded = (handler) => { requestKey = handler; };
export const saveKey = (key) => sessionStorage.setItem(KEY, key);

async function send(path, { body, signal } = {}) {
  for (;;) {
    const headers = {};
    const key = sessionStorage.getItem(KEY);
    if (key) headers["X-API-Key"] = key;
    if (body) headers["Content-Type"] = "application/json";

    let response;
    try {
      response = await fetch(BASE + path, { method: body ? "POST" : "GET", headers, body: body && JSON.stringify(body), signal });
    } catch (error) {
      if (error.name === "AbortError") throw error;
      throw new ApiError(0, "The server can't be reached. Check that it is running.");
    }
    if (response.status === 401) {
      await requestKey();
      continue;
    }
    if (!response.ok) {
      const { detail } = await response.json().catch(() => ({}));
      throw new ApiError(response.status, typeof detail === "string" ? detail : `The server returned error ${response.status}.`);
    }
    return response;
  }
}

const json = async (path, options) => (await send(path, options)).json();
const encodeId = (id) => id.split("/").map(encodeURIComponent).join("/");

export const getHealth = () => json("/health");
export const getPapers = () => json("/papers?limit=100");
export const getSummary = (id, signal) => json(`/papers/${encodeId(id)}/summary`, { signal });
export const searchPassages = (body, signal) => json("/hybrid-search/", { body, signal });
export const askChecked = (body, signal) => json("/ask-agentic", { body, signal });
export const sendFeedback = (traceId, score) => json("/feedback", { body: { trace_id: traceId, score } });

/** Yields each event of a streamed answer: metadata first, then chunks, then the full answer. */
export async function* askQuick(body, signal) {
  const response = await send("/stream", { body, signal });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const events = buffer.split("\n\n");
    buffer = events.pop();
    for (const event of events) {
      const data = JSON.parse(event.replace(/^data: /, ""));
      if (data.error) throw new ApiError(500, data.error);
      yield data;
    }
  }
}
