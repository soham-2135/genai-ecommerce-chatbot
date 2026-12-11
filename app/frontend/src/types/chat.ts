/**
 * Domain and API types for the chat application.
 */

/** Who authored a given chat message. */
export type MessageRole = "user" | "assistant";

/**
 * A single message rendered in the conversation history.
 * This is a frontend-only shape; it is not sent to the backend as-is.
 */
export interface ChatMessage {
  /** Client-generated id, used as the React list key. */
  id: string;
  role: MessageRole;
  content: string;
  /** ISO timestamp of when the message was created on the client. */
  createdAt: string;
  /** True only for the in-flight assistant placeholder while waiting on the API. */
  isPending?: boolean;
  /** True if this message represents a failed request. */
  isError?: boolean;
}

/**
 * Request body for POST /chat.
 */
export interface ChatRequest {
  query: string;
  session_id: string | null;
}

/**
 * A task item returned by the backend. The shape is intentionally unknown/opaque
 * since the current UI ignores tasks entirely.
 */
export type ChatTask = unknown;

/**
 * Response body for POST /chat.
 */
export interface ChatResponse {
  session_id: string;
  answer: string;
  tasks: ChatTask[];
}
