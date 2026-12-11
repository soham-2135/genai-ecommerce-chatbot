import type { ChatMessage as ChatMessageType } from "../types/chat";

interface ChatMessageProps {
  message: ChatMessageType;
}

/**
 * Renders a single message bubble, styled by role (user vs assistant)
 * and by state (pending / error).
 */
function ChatMessage({ message }: ChatMessageProps) {
  const { role, content, isPending, isError } = message;

  const bubbleClassName = [
    "chat-message__bubble",
    role === "user" ? "chat-message__bubble--user" : "chat-message__bubble--assistant",
    isError ? "chat-message__bubble--error" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <div
      className={`chat-message chat-message--${role}`}
      role="listitem"
      aria-label={`${role === "user" ? "You" : "Assistant"}: ${content}`}
    >
      <div className={bubbleClassName}>
        {isPending ? (
          <span className="chat-message__typing" aria-label="Assistant is typing">
            <span className="chat-message__dot" />
            <span className="chat-message__dot" />
            <span className="chat-message__dot" />
          </span>
        ) : (
          <p className="chat-message__text">{content}</p>
        )}
      </div>
    </div>
  );
}

export default ChatMessage;
