import type { ChatRequest, ChatResponse } from "../types/chat";

/**
 * Base URL of the backend API. Must be provided via the VITE_API_URL
 * environment variable (see .env.example) — never hardcode localhost here.
 */
const API_BASE_URL = import.meta.env.VITE_API_URL;

/**
 * Error thrown by the API layer for any failure talking to the backend:
 * network failures, non-2xx responses, or malformed response bodies.
 * Components can catch this and show `message` directly to the user.
 */
export class ApiError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function assertApiUrlConfigured(): void {
  if (!API_BASE_URL) {
    throw new ApiError(
      "VITE_API_URL is not set. Create a .env file from .env.example and " +
        "set VITE_API_URL to your backend's URL."
    );
  }
}

/**
 * Sends a chat query to the backend and returns the parsed response.
 *
 * @param query - The user's message text.
 * @param sessionId - The current session id, or null to start a new session.
 */
export async function sendChatMessage(
  query: string,
  sessionId: string | null
): Promise<ChatResponse> {
  assertApiUrlConfigured();

  const payload: ChatRequest = {
    query,
    session_id: sessionId,
  };

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}/chat`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });
  } catch (err) {
    // fetch() throws TypeError on network failure (offline, DNS, CORS, server down, etc.)
    throw new ApiError(
      "Could not reach the server. Check your connection and try again."
    );
  }

  if (!response.ok) {
    let detail: string | undefined;
    try {
      const body = await response.json();
      detail = body?.detail ?? body?.message;
    } catch {
      // Response body wasn't JSON; fall back to a generic message below.
    }
    throw new ApiError(
      detail || `Request failed with status ${response.status}.`,
      response.status
    );
  }

  let data: ChatResponse;
  try {
    data = await response.json();
  } catch {
    throw new ApiError("Received an unexpected response from the server.");
  }

  if (typeof data.answer !== "string" || typeof data.session_id !== "string") {
    throw new ApiError("Received a malformed response from the server.");
  }

  return data;
}
