import { useState } from "react";
import ChatWindow from "./components/ChatWindow";
import ChatInput from "./components/ChatInput";
import { sendChatMessage, ApiError } from "./services/api";
import type { ChatMessage } from "./types/chat";

const PENDING_ID = "pending-assistant-message";

function createId(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const handleSend = async (text: string) => {
    const userMessage: ChatMessage = {
      id: createId(),
      role: "user",
      content: text,
      createdAt: new Date().toISOString(),
    };

    const pendingMessage: ChatMessage = {
      id: PENDING_ID,
      role: "assistant",
      content: "",
      createdAt: new Date().toISOString(),
      isPending: true,
    };

    setMessages((prev) => [...prev, userMessage, pendingMessage]);
    setIsLoading(true);

    try {
      // session_id starts null and is reused for every subsequent call once set.
      const response = await sendChatMessage(text, sessionId);

      setSessionId(response.session_id);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === PENDING_ID
            ? {
                id: createId(),
                role: "assistant",
                content: response.answer,
                createdAt: new Date().toISOString(),
              }
            : m
        )
      );
      // response.tasks is intentionally ignored for now.
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : "Something went wrong. Please try again.";

      setMessages((prev) =>
        prev.map((m) =>
          m.id === PENDING_ID
            ? {
                id: createId(),
                role: "assistant",
                content: message,
                createdAt: new Date().toISOString(),
                isError: true,
              }
            : m
        )
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="app">
      <header className="app__header">
        <h1 className="app__title">Chat</h1>
      </header>
      <main className="app__main">
        <ChatWindow messages={messages} />
      </main>
      <footer className="app__footer">
        <ChatInput onSend={handleSend} disabled={isLoading} />
      </footer>
    </div>
  );
}

export default App;
