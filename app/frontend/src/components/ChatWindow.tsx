import { useEffect, useRef } from "react";
import type { ChatMessage as ChatMessageType } from "../types/chat";
import ChatMessage from "./ChatMessage";

interface ChatWindowProps {
  messages: ChatMessageType[];
}

/**
 * Renders the scrollable list of chat messages and keeps the view pinned
 * to the newest message whenever the conversation changes.
 */
function ChatWindow({ messages }: ChatWindowProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="chat-window chat-window--empty">
        <div className="chat-window__empty-state">
          <p className="chat-window__empty-title">Start the conversation</p>
          <p className="chat-window__empty-subtitle">
            Send a message below to get things going.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="chat-window" role="list" aria-label="Conversation history">
      <div className="chat-window__inner">
        {messages.map((message) => (
          <ChatMessage key={message.id} message={message} />
        ))}
        <div ref={bottomRef} />
      </div>
    </div>
  );
}

export default ChatWindow;
