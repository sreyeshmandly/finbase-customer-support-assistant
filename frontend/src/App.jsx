import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000/api/chat";

const suggestions = [
  { icon: "◷", title: "Fixed deposits", question: "What is the penalty for premature withdrawal of a fixed deposit?" },
  { icon: "↗", title: "UPI & payments", question: "How long does a UPI refund take?" },
  { icon: "▤", title: "Credit cards", question: "What are the eligibility requirements for a credit card?" },
  { icon: "⌂", title: "Savings accounts", question: "What is the minimum balance requirement for a savings account?" },
  { icon: "₹", title: "Personal loans", question: "What is the personal loan prepayment policy?" },
  { icon: "✓", title: "KYC & security", question: "What documents are accepted for KYC verification?" },
];

function App() {
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [conversationId, setConversationId] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const bottomRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  function newConversation() {
    setMessages([]);
    setConversationId(null);
    setQuestion("");
    setError("");
    inputRef.current?.focus();
  }

  async function sendMessage(value = question) {
    const text = value.trim();
    if (!text || loading) return;

    setError("");
    setMessages((current) => [
      ...current,
      { role: "user", content: text },
    ]);
    setQuestion("");
    setLoading(true);

    try {
      const response = await fetch(API_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: text,
          conversation_id: conversationId,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Unable to get a response.");
      }

      setConversationId(data.conversation_id);

      const assistantMessage = {
        role: "assistant",
        content: data.answer,
        sources: data.sources || [],
        grounded: data.grounded,
      };

      setMessages((current) => [...current, assistantMessage]);

      setHistory((current) => [
        { question: text, conversationId: data.conversation_id },
        ...current,
      ].slice(0, 8));
    } catch (err) {
      setError(err.message || "Unable to connect to FinBase. Please try again.");
      setMessages((current) => current.slice(0, -1));
      setQuestion(text);
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  }

  function openHistory(item) {
    setConversationId(item.conversationId);
    setMessages([]);
    setQuestion("");
    setError("This conversation's messages are not available in the current session. Start a new conversation to continue.");
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">F</div>
          <div>
            <div className="brand-name">finbase</div>
            <div className="brand-caption">DIGITAL BANKING</div>
          </div>
        </div>

        <button className="new-chat" onClick={newConversation}>
          <span>＋</span> New conversation
        </button>

        <div className="side-label">YOUR ASSISTANT</div>
        <div className="assistant-card">
          <div className="assistant-avatar">F</div>
          <div>
            <strong>FinBase Assistant</strong>
            <span><i className="online-dot" /> AI support · Online</span>
          </div>
        </div>

        <div className="side-label history-label">RECENT QUESTIONS</div>
        <div className="history-list">
          {history.map((item, index) => (
            <button key={`${item.conversationId}-${index}`} onClick={() => openHistory(item)}>
              <span>◷</span>
              <span className="history-text">{item.question}</span>
            </button>
          ))}
          {history.length === 0 && (
            <p className="empty-history">Your recent questions will appear here.</p>
          )}
        </div>

        <div className="sidebar-bottom">
          <div className="security-note">
            <span className="shield">♢</span>
            <div>
              <strong>Secure assistance</strong>
              <p>Answers grounded in FinBase policy documents.</p>
            </div>
          </div>
          <div className="sidebar-footer">FINBASE CUSTOMER SUPPORT <span>v1.0</span></div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">
            <span>Workspace</span><b>/</b><strong>AI Assistant</strong>
          </div>
          <div className="topbar-right">
            <div className="knowledge-status"><span /> Knowledge base connected</div>
            <div className="profile-avatar">F</div>
          </div>
        </header>

        <section className="workspace">
          <div className="chat-column">
            <div className="page-heading">
              <div>
                <div className="eyebrow">FINBASE SUPPORT CENTER</div>
                <h1>How can we help you?</h1>
                <p>Get clear answers about your banking and financial services.</p>
              </div>
              <div className="secure-pill"><span>✦</span> AI-powered support</div>
            </div>

            <div className="chat-content">
              {messages.length === 0 ? (
                <div className="welcome-panel">
                  <div className="welcome-icon">✦</div>
                  <h2>Welcome to FinBase</h2>
                  <p>
                    I'm your AI banking assistant. Ask me about FinBase products,
                    policies, payments, accounts, loans, or security.
                  </p>

                  <div className="suggestion-heading">
                    <span>EXPLORE TOPICS</span>
                    <span>Choose a question to get started</span>
                  </div>

                  <div className="suggestion-grid">
                    {suggestions.map((item) => (
                      <button
                        className="suggestion-card"
                        key={item.title}
                        onClick={() => sendMessage(item.question)}
                      >
                        <span className="suggestion-icon">{item.icon}</span>
                        <span className="suggestion-copy">
                          <strong>{item.title}</strong>
                          <small>{item.question}</small>
                        </span>
                        <span className="suggestion-arrow">↗</span>
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="messages">
                  {messages.map((message, index) => (
                    <div className={`message-row ${message.role}`} key={index}>
                      {message.role === "assistant" && (
                        <div className="message-avatar">F</div>
                      )}
                      <div className="message-body">
                        <div className="message-meta">
                          <strong>{message.role === "assistant" ? "FinBase Assistant" : "You"}</strong>
                          <span>{message.role === "assistant" ? "AI SUPPORT" : "YOU"}</span>
                        </div>
                        <div className="message-bubble">
                          {message.content}
                        </div>

                        {message.role === "assistant" && message.sources?.length > 0 && (
                          <div className="sources-panel">
                            <div className="sources-title">
                              <span>▤</span> Sources & references
                              <span className="source-count">{message.sources.length}</span>
                            </div>
                            {message.sources.map((source, sourceIndex) => (
                              <div className="source-card" key={sourceIndex}>
                                <div className="source-file">PDF</div>
                                <div className="source-details">
                                  <strong>{source.document}</strong>
                                  <span>{source.document_code}</span>
                                  <small>{source.section}</small>
                                </div>
                                <div className="source-page">Page {source.page}</div>
                              </div>
                            ))}
                            <div className={`grounded-label ${message.grounded ? "verified" : ""}`}>
                              <span>{message.grounded ? "✓" : "!"}</span>
                              {message.grounded ? "Answer based on knowledge-base evidence" : "Evidence not verified"}
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                  {loading && (
                    <div className="message-row assistant">
                      <div className="message-avatar">F</div>
                      <div className="message-body">
                        <div className="message-meta"><strong>FinBase Assistant</strong><span>THINKING</span></div>
                        <div className="typing-bubble"><i /><i /><i /></div>
                      </div>
                    </div>
                  )}
                  <div ref={bottomRef} />
                </div>
              )}
            </div>

            {error && <div className="error-banner">{error}</div>}

            <div className="composer-area">
              <form className="composer" onSubmit={(event) => { event.preventDefault(); sendMessage(); }}>
                <input
                  ref={inputRef}
                  value={question}
                  onChange={(event) => setQuestion(event.target.value)}
                  placeholder="Ask anything about FinBase..."
                  maxLength={2000}
                  disabled={loading}
                />
                <span className="composer-hint">↵</span>
                <button type="submit" disabled={!question.trim() || loading} aria-label="Send message">
                  ↑
                </button>
              </form>
              <div className="composer-foot">
                <span>✧ AI responses are generated from FinBase's supplied knowledge base.</span>
                <span>{question.length}/2000</span>
              </div>
            </div>
          </div>

          <aside className="right-panel">
            <div className="panel-card status-card">
              <div className="panel-heading"><span className="panel-icon">✦</span> Assistant status</div>
              <div className="status-line"><span className="status-indicator" /> Operational</div>
              <p>FinBase AI is ready to help with your questions.</p>
              <div className="status-divider" />
              <div className="status-detail"><span>Knowledge base</span><strong>Connected</strong></div>
              <div className="status-detail"><span>Response mode</span><strong>Evidence-based</strong></div>
              <div className="status-detail"><span>Source citations</span><strong>Enabled</strong></div>
            </div>

            <div className="panel-card topics-card">
              <div className="panel-heading">What I can help with</div>
              {suggestions.map((item) => (
                <button key={item.title} onClick={() => sendMessage(item.question)}>
                  <span>{item.icon}</span>{item.title}<b>›</b>
                </button>
              ))}
            </div>

            <div className="help-card">
              <div className="help-icon">?</div>
              <strong>Need more assistance?</strong>
              <p>For account-specific issues or matters requiring verification, contact FinBase customer support.</p>
              <span>FINBASE · CUSTOMER CARE</span>
            </div>
          </aside>
        </section>

        <footer className="main-footer">
          <span>© 2026 FinBase. All rights reserved.</span>
          <span>AI-generated responses should be verified against the cited policy documents.</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
