import React, { useState, useRef, useEffect, useCallback } from "react";
import "./App.css";

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

const TOOL_LABELS = {
  tool_geocode_place:              "📍 Locating birthplace",
  tool_compute_birth_chart:        "🪐 Computing natal chart",
  tool_get_daily_transits:         "⭐ Fetching today's transits",
  tool_get_daily_transits_with_natal: "🔭 Calculating aspects",
  tool_knowledge_lookup:           "📚 Consulting knowledge base",
};
const formatToolName = (n) => TOOL_LABELS[n] || `🔧 ${n.replace(/_/g, " ")}`;

// ── StarField ─────────────────────────────────────────────────────────────
function StarField() {
  return (
    <div className="star-field" aria-hidden="true">
      {Array.from({ length: 60 }, (_, i) => (
        <div key={i} className="star" style={{
          left: `${Math.random()*100}%`, top: `${Math.random()*100}%`,
          animationDelay: `${Math.random()*4}s`,
          animationDuration: `${2+Math.random()*3}s`,
          width: `${1+Math.random()*2}px`, height: `${1+Math.random()*2}px`,
          opacity: 0.3 + Math.random()*0.5,
        }}/>
      ))}
    </div>
  );
}

// ── BirthDetailsForm ──────────────────────────────────────────────────────
function BirthDetailsForm({ onSubmit, isLoading }) {
  const [form, setForm]     = useState({ date: "", time: "", place: "" });
  const [errors, setErrors] = useState({});

  function validate() {
    const e = {};
    if (!form.date) e.date = "Birth date is required";
    else if (!/^\d{4}-\d{2}-\d{2}$/.test(form.date)) e.date = "Format: YYYY-MM-DD";
    else {
      const d = new Date(form.date);
      if (isNaN(d) || d > new Date()) e.date = "Enter a valid past date";
    }
    if (!form.place.trim()) e.place = "Birthplace is required";
    if (form.time && !/^\d{2}:\d{2}$/.test(form.time)) e.time = "Format: HH:MM (or leave blank)";
    return e;
  }

  function handleSubmit(ev) {
    ev.preventDefault();
    const e = validate();
    if (Object.keys(e).length) { setErrors(e); return; }
    setErrors({});
    onSubmit({ date: form.date, time: form.time || "unknown", place: form.place });
  }

  return (
    <form className="birth-form" onSubmit={handleSubmit} noValidate>
      <div className="form-header">
        <span className="form-moon">🌙</span>
        <h2>Begin Your Reading</h2>
        <p>Share your birth details so the stars may speak to you.</p>
      </div>

      <div className="form-group">
        <label htmlFor="bd">Birth Date *</label>
        <input id="bd" type="date" value={form.date}
          onChange={e => setForm(f => ({...f, date: e.target.value}))}
          max={new Date().toISOString().split("T")[0]} />
        {errors.date && <span className="field-error">{errors.date}</span>}
      </div>

      <div className="form-group">
        <label htmlFor="bt">Birth Time <span className="optional">(optional)</span></label>
        <input id="bt" type="time" value={form.time}
          onChange={e => setForm(f => ({...f, time: e.target.value}))} />
        {errors.time && <span className="field-error">{errors.time}</span>}
      </div>

      <div className="form-group">
        <label htmlFor="bp">Birthplace *</label>
        <input id="bp" type="text" value={form.place} placeholder="e.g. Mumbai, India"
          onChange={e => setForm(f => ({...f, place: e.target.value}))} />
        {errors.place && <span className="field-error">{errors.place}</span>}
      </div>

      <button type="submit" className="btn-primary" disabled={isLoading}>
        {isLoading ? "Aligning the stars…" : "Begin Consultation ✨"}
      </button>
    </form>
  );
}

// ── ToolActivity ──────────────────────────────────────────────────────────
function ToolActivity({ activities }) {
  if (!activities.length) return null;
  return (
    <div className="tool-activity">
      {activities.map((a, i) => (
        <div key={i} className={`tool-item ${a.status}`}>
          <span className="tool-spinner">{a.status === "calling" ? "⟳" : "✓"}</span>
          <span>{formatToolName(a.name)}</span>
        </div>
      ))}
    </div>
  );
}

// ── Message ───────────────────────────────────────────────────────────────
function Message({ msg }) {
  return (
    <div className={`message ${msg.role}`}>
      {msg.role === "assistant" && <div className="avatar">🔮</div>}
      <div className="bubble">
        {msg.toolActivities?.length > 0 && <ToolActivity activities={msg.toolActivities}/>}
        <div className="text">
          {msg.content}
          {msg.streaming && <span className="cursor" aria-hidden="true">|</span>}
        </div>
      </div>
      {msg.role === "user" && <div className="avatar user-avatar">🌟</div>}
    </div>
  );
}

function TypingIndicator() {
  return (
    <div className="message assistant">
      <div className="avatar">🔮</div>
      <div className="bubble typing"><span/><span/><span/></div>
    </div>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────
export default function App() {
  const [theme, setTheme]             = useState("dark");
  const [birthDetails, setBirthDetails] = useState(null);
  const [sessionId, setSessionId]     = useState(null);
  const [messages, setMessages]       = useState([]);
  const [input, setInput]             = useState("");
  const [isLoading, setIsLoading]     = useState(false);
  const [error, setError]             = useState(null);
  const bottomRef = useRef(null);
  const inputRef  = useRef(null);

  // Apply theme to document
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  // Restore session
  useEffect(() => {
    try {
      const saved = localStorage.getItem("aradhana_session");
      if (saved) {
        const { birthDetails: bd, sessionId: sid, messages: msgs, theme: t } = JSON.parse(saved);
        if (bd && sid) {
          setBirthDetails(bd); setSessionId(sid); setMessages(msgs || []);
          if (t) setTheme(t);
        }
      }
    } catch {}
  }, []);

  // Persist session
  useEffect(() => {
    if (sessionId) {
      try {
        localStorage.setItem("aradhana_session",
          JSON.stringify({ birthDetails, sessionId, messages, theme }));
      } catch {}
    }
  }, [sessionId, birthDetails, messages, theme]);

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth" }); }, [messages]);

  const handleBirthDetails = useCallback((details) => {
    setBirthDetails(details);
    setMessages([{
      id: "welcome", role: "assistant",
      content: `Namaste 🙏 I'm Aradhana, your cosmic companion. I've noted your birth details — ${details.place}, ${details.date}. What would you like to explore? Your natal chart, today's energy, or a question about love, career, or your soul's path?`,
      toolActivities: [],
    }]);
  }, []);

  const handleSend = useCallback(async () => {
    const text = input.trim();
    if (!text || isLoading) return;
    setInput(""); setError(null);

    const userMsgId      = Date.now();
    const assistantMsgId = Date.now() + 1;

    setMessages(prev => [...prev,
      { id: userMsgId, role: "user", content: text, toolActivities: [] },
      { id: assistantMsgId, role: "assistant", content: "", toolActivities: [], streaming: true },
    ]);
    setIsLoading(true);

    try {
      const res = await fetch(`${API_BASE}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id:    sessionId,
          message:       text,
          birth_details: !sessionId ? birthDetails : undefined,
        }),
      });

      if (!res.ok) throw new Error(`Server error: ${res.status}`);

      const reader  = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer    = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          try {
            const event = JSON.parse(line.slice(6));

            if (event.type === "token") {
              setMessages(prev => prev.map(m =>
                m.id === assistantMsgId ? { ...m, content: m.content + event.content } : m));

            } else if (event.type === "tool_call") {
              setMessages(prev => prev.map(m => {
                if (m.id !== assistantMsgId) return m;
                const idx = m.toolActivities.findIndex(a => a.name === event.name);
                if (idx >= 0) {
                  const updated = [...m.toolActivities];
                  updated[idx] = { ...updated[idx], status: event.status };
                  return { ...m, toolActivities: updated };
                }
                return { ...m, toolActivities: [...m.toolActivities, { name: event.name, status: event.status }] };
              }));

            } else if (event.type === "done") {
              if (!sessionId) setSessionId(event.session_id);
              setMessages(prev => prev.map(m =>
                m.id === assistantMsgId ? { ...m, streaming: false } : m));

            } else if (event.type === "error") {
              throw new Error(event.message);
            }
          } catch {}
        }
      }
    } catch (err) {
      setError(err.message || "Something went wrong. Please try again.");
      setMessages(prev => prev.map(m =>
        m.id === assistantMsgId
          ? { ...m, content: "I'm having trouble connecting right now. Please try again. 🙏", streaming: false }
          : m));
    } finally {
      setIsLoading(false);
      setTimeout(() => inputRef.current?.focus(), 100);
    }
  }, [input, isLoading, sessionId, birthDetails]);

  function handleKeyDown(e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); handleSend(); }
  }

  function handleReset() {
    if (window.confirm("Start a new consultation? Current session will be cleared.")) {
      localStorage.removeItem("aradhana_session");
      setBirthDetails(null); setSessionId(null);
      setMessages([]); setInput(""); setError(null);
    }
  }

  return (
    <div className="app">
      <StarField />

      <header className="header">
        <div className="header-inner">
          <div className="header-left">
            <div className="logo">
              <span className="logo-icon">🌙</span>
              <span className="logo-text">Aradhana</span>
              <span className="logo-sub">cosmic companion</span>
            </div>
          </div>
          <div className="header-right">
            <button
              className="theme-toggle"
              onClick={() => setTheme(t => t === "dark" ? "light" : "dark")}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              aria-label="Toggle theme"
            >
              {theme === "dark" ? "☀️" : "🌙"}
            </button>
            {birthDetails && (
              <button className="btn-ghost" onClick={handleReset}>↺ New Reading</button>
            )}
          </div>
        </div>
      </header>

      <main className="main">
        {!birthDetails ? (
          <div className="onboarding">
            <BirthDetailsForm onSubmit={handleBirthDetails} isLoading={isLoading} />
          </div>
        ) : (
          <div className="chat-container">
            <div className="messages-area" role="log" aria-live="polite">
              {messages.map(msg => <Message key={msg.id} msg={msg} />)}
              {isLoading && messages[messages.length-1]?.role === "user" && <TypingIndicator />}
              <div ref={bottomRef} />
            </div>

            {error && (
              <div className="error-banner" role="alert">
                ⚠️ {error}
                <button onClick={() => setError(null)}>×</button>
              </div>
            )}

            <div className="input-area">
              <textarea
                ref={inputRef}
                className="input-field"
                value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask about your chart, today's energy, love, career…"
                rows={2}
                disabled={isLoading}
                aria-label="Chat message"
              />
              <button className="btn-send" onClick={handleSend}
                disabled={!input.trim() || isLoading} aria-label="Send">
                {isLoading ? "…" : "✦"}
              </button>
            </div>
            <p className="disclaimer">
              Aradhana is for reflection only — not medical, legal, or financial advice.
            </p>
          </div>
        )}
      </main>
    </div>
  );
}
