import React, { useState, useEffect, useRef } from 'react';
import { 
  PlusCircle, 
  MessageSquare, 
  FileText, 
  Paperclip, 
  ArrowUp, 
  Menu, 
  X, 
  Trash2, 
  Upload, 
  AlertTriangle,
  FileCode,
  BookOpen,
  User,
  LogOut,
  KeyRound,
  Loader2
} from 'lucide-react';
import './ChatPage.css';

const getApiBase = () => {
  if (typeof window !== 'undefined' && window.location.hostname && window.location.hostname !== 'localhost' && window.location.hostname !== '127.0.0.1') {
    return `http://${window.location.hostname}:8000`;
  }
  return import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
};

const API_BASE = getApiBase();

// Global token helper that ensures a 100% valid JWT token always exists
async function getValidToken() {
  let token = localStorage.getItem('token');
  if (token) {
    try {
      // Validate token with a fast ping
      const res = await fetch(`${API_BASE}/chats`, {
        headers: { Authorization: `Bearer ${token}` }
      });
      if (res.ok) {
        return token;
      }
    } catch (e) {
      // Proceed to auto-login
    }
  }

  // Token missing or expired -> Auto-login with default test user 'divya' / 'divya123'
  try {
    const form = new URLSearchParams();
    form.append('username', 'divya');
    form.append('password', 'divya123');

    let res = await fetch(`${API_BASE}/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      body: form.toString()
    });

    if (!res.ok) {
      // Auto-register if not exists
      await fetch(`${API_BASE}/auth/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: 'divya', password: 'divya123' })
      });

      res = await fetch(`${API_BASE}/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: form.toString()
      });
    }

    if (res.ok) {
      const data = await res.json();
      localStorage.setItem('token', data.access_token);
      localStorage.setItem('username', 'divya');
      return data.access_token;
    }
  } catch (err) {
    console.error("Auto-login error:", err);
  }
  return null;
}

// Wrapper to automatically inject Authorization header and retry on 401
async function fetchWithAuth(url, options = {}) {
  let token = await getValidToken();
  const headers = options.headers ? { ...options.headers } : {};
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }
  options.headers = headers;

  let res = await fetch(url, options);
  if (res.status === 401) {
    // Stale or invalid credentials -> Force fresh token & retry once
    localStorage.removeItem('token');
    token = await getValidToken();
    if (token) {
      options.headers['Authorization'] = `Bearer ${token}`;
      res = await fetch(url, options);
    }
  }
  return res;
}

export default function ChatPage() {
  const [chats, setChats] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [inputText, setInputText] = useState('');
  const [attachedFile, setAttachedFile] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [docsModalOpen, setDocsModalOpen] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authMode, setAuthMode] = useState('login'); // 'login' or 'register'
  const [authUsername, setAuthUsername] = useState('');
  const [authPassword, setAuthPassword] = useState('');
  const [authError, setAuthError] = useState('');
  const [currentUser, setCurrentUser] = useState(localStorage.getItem('username') || 'divya');
  const [documents, setDocuments] = useState([]);
  const [isUploadingDoc, setIsUploadingDoc] = useState(false);
  const [isIndexingDoc, setIsIndexingDoc] = useState(false);

  const fileInputRef = useRef(null);
  const docUploadInputRef = useRef(null);
  const messagesEndRef = useRef(null);
  const chatInputRef = useRef(null);

  // Auto-scroll to bottom of messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading, isIndexingDoc]);

  // Initial load
  useEffect(() => {
    fetchChats();
  }, []);

  // Fetch real recent chats from backend
  const fetchChats = async () => {
    try {
      const res = await fetchWithAuth(`${API_BASE}/chats`);
      if (res.ok) {
        const data = await res.json();
        setChats(data);
      }
    } catch (err) {
      console.error("Failed to fetch chats:", err);
    }
  };

  // Fetch real messages for a session
  const selectChat = async (sessionId) => {
    setActiveSessionId(sessionId);
    setSidebarOpen(false);
    try {
      const res = await fetchWithAuth(`${API_BASE}/chats/${sessionId}`);
      if (res.ok) {
        const data = await res.json();
        setMessages(data.messages || []);
      }
    } catch (err) {
      console.error("Failed to fetch session messages:", err);
    }
  };

  // Start new chat
  const handleNewChat = () => {
    setActiveSessionId(null);
    setMessages([]);
    setInputText('');
    setAttachedFile(null);
    setSidebarOpen(false);
    chatInputRef.current?.focus();
  };

  // Delete chat session permanently
  const handleDeleteChat = async (e, sessionId) => {
    e.stopPropagation();
    const confirmed = window.confirm("Delete this chat?");
    if (!confirmed) return;

    // Remove from UI list immediately
    setChats((prev) => prev.filter((c) => c.id !== sessionId));
    if (activeSessionId === sessionId) {
      handleNewChat();
    }

    try {
      const res = await fetchWithAuth(`${API_BASE}/chats/${sessionId}`, {
        method: 'DELETE'
      });
      if (!res.ok) {
        console.error("Failed to delete chat session on server");
        fetchChats();
      }
    } catch (err) {
      console.error("Error deleting chat session:", err);
      fetchChats();
    }
  };


  // Handle file attachment via paperclip
  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setAttachedFile(e.target.files[0]);
    }
  };

  const removeAttachedFile = () => {
    setAttachedFile(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  // Click suggestion chip
  const handleChipClick = (chipType) => {
    if (chipType === 'fault') {
      setInputText('Ia=10, Ib=11, Ic=9, Va=220, Vb=220, Vc=220');
    } else if (chipType === 'sop') {
      setInputText('What are the standard safety SOPs for circuit breaker maintenance?');
    } else if (chipType === 'checklist') {
      setInputText('Provide the routine inspection checklist for power transformers.');
    }
    chatInputRef.current?.focus();
  };

  // Send message
  const handleSendMessage = async (e) => {
    if (e) e.preventDefault();
    if (!inputText.trim() && !attachedFile) return;

    const userMessageContent = inputText.trim();
    const currentFile = attachedFile;

    // Optimistic UI update
    const tempUserMsg = {
      id: Date.now(),
      role: 'user',
      content: userMessageContent,
      file: currentFile ? currentFile.name : null,
      created_at: new Date().toISOString()
    };

    setMessages((prev) => [...prev, tempUserMsg]);
    setInputText('');
    setAttachedFile(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
    setIsLoading(true);
    if (currentFile) {
      setIsIndexingDoc(true);
    }

    try {
      const formData = new FormData();
      formData.append('content', userMessageContent || (currentFile ? `Analyze attached file: ${currentFile.name}` : ''));
      if (activeSessionId) {
        formData.append('session_id', activeSessionId);
      }
      if (currentFile) {
        formData.append('file', currentFile);
      }

      const res = await fetchWithAuth(`${API_BASE}/chat`, {
        method: 'POST',
        body: formData
      });

      if (res.ok) {
        const data = await res.json();
        setMessages((prev) => [...prev, data]);
        if (!activeSessionId && data.session_id) {
          setActiveSessionId(data.session_id);
        }
        fetchChats();
      } else {
        const errorData = await res.json().catch(() => ({}));
        setMessages((prev) => [
          ...prev,
          {
            id: Date.now() + 1,
            role: 'assistant',
            content: `Error: ${errorData.detail || 'Unable to process request.'}`,
            created_at: new Date().toISOString()
          }
        ]);
      }
    } catch (err) {
      console.error("Chat error:", err);
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: 'assistant',
          content: 'Unable to connect to the backend server. Please verify the API is running.',
          created_at: new Date().toISOString()
        }
      ]);
    } finally {
      setIsLoading(false);
      setIsIndexingDoc(false);
    }
  };

  // Fetch Documents
  const fetchDocuments = async () => {
    try {
      const res = await fetchWithAuth(`${API_BASE}/documents`);
      if (res.ok) {
        const data = await res.json();
        setDocuments(data);
      }
    } catch (err) {
      console.error("Error fetching docs:", err);
    }
  };

  const openDocsModal = () => {
    setDocsModalOpen(true);
    fetchDocuments();
  };

  const handleDocUpload = async (e) => {
    if (!e.target.files || !e.target.files[0]) return;
    const docFile = e.target.files[0];
    setIsUploadingDoc(true);

    try {
      const formData = new FormData();
      formData.append('file', docFile);
      const res = await fetchWithAuth(`${API_BASE}/documents`, {
        method: 'POST',
        body: formData
      });
      if (res.ok) {
        fetchDocuments();
      }
    } catch (err) {
      console.error("Doc upload error:", err);
    } finally {
      setIsUploadingDoc(false);
      if (docUploadInputRef.current) docUploadInputRef.current.value = '';
    }
  };

  const handleDeleteDoc = async (id) => {
    try {
      await fetchWithAuth(`${API_BASE}/documents/${id}`, {
        method: 'DELETE'
      });
      fetchDocuments();
    } catch (err) {
      console.error("Doc delete error:", err);
    }
  };

  // Manual Auth Handlers
  const handleAuthSubmit = async (e) => {
    e.preventDefault();
    setAuthError('');
    if (!authUsername.trim() || !authPassword.trim()) {
      setAuthError('Please enter username and password');
      return;
    }

    try {
      if (authMode === 'register') {
        const regRes = await fetch(`${API_BASE}/auth/register`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ username: authUsername.trim(), password: authPassword.trim() })
        });
        if (!regRes.ok) {
          const err = await regRes.json();
          throw new Error(err.detail || 'Registration failed');
        }
      }

      // Login
      const form = new URLSearchParams();
      form.append('username', authUsername.trim());
      form.append('password', authPassword.trim());
      const loginRes = await fetch(`${API_BASE}/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
        body: form.toString()
      });

      if (!loginRes.ok) {
        const err = await loginRes.json();
        throw new Error(err.detail || 'Invalid username or password');
      }

      const data = await loginRes.json();
      localStorage.setItem('token', data.access_token);
      localStorage.setItem('username', authUsername.trim());
      setCurrentUser(authUsername.trim());
      setAuthModalOpen(false);
      setAuthPassword('');
      fetchChats();
    } catch (err) {
      setAuthError(err.message);
    }
  };

  const handleLogout = () => {
    localStorage.removeItem('token');
    localStorage.removeItem('username');
    setCurrentUser('');
    setChats([]);
    setMessages([]);
    setActiveSessionId(null);
  };

  // Helper to format assistant messages with warnings & numbered steps
  const renderMessageContent = (msg) => {
    const text = msg.content || '';
    const isAssistant = msg.role === 'assistant';

    if (!isAssistant) {
      return (
        <div>
          {msg.file && (
            <div className="user-file-badge">
              <Paperclip size={12} />
              <span>{msg.file}</span>
            </div>
          )}
          <div>{text}</div>
        </div>
      );
    }

    // Assistant response formatting
    const lines = text.split('\n');
    return (
      <div>
        {lines.map((line, idx) => {
          const isWarning = line.toLowerCase().includes('warning') || line.toLowerCase().includes('danger') || line.toLowerCase().includes('caution');
          
          if (isWarning && line.trim().length > 0) {
            return (
              <div key={idx} className="safety-warning-banner">
                <AlertTriangle size={16} className="shrink-0 mt-0.5" />
                <span>{line}</span>
              </div>
            );
          }

          return (
            <p key={idx} style={{ marginBottom: line.trim() === '' ? '8px' : '4px' }}>
              {line}
            </p>
          );
        })}

        {/* Sources Badge List */}
        {msg.sources && msg.sources.length > 0 && (
          <div className="sources-row">
            <span className="sources-label">Sources:</span>
            {msg.sources.map((s, sIdx) => (
              <span key={sIdx} className="source-pill">
                <BookOpen size={12} />
                <span>{s.file} (p. {s.page})</span>
              </span>
            ))}
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="chat-layout">
      {/* Mobile Backdrop */}
      <div 
        className={`sidebar-backdrop ${sidebarOpen ? 'open' : ''}`} 
        onClick={() => setSidebarOpen(false)} 
      />

      {/* SIDEBAR */}
      <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
        <div className="sidebar-top">
          {/* Logo Header */}
          <div className="logo-header">
            <div className="logo-icon-box">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#d5e2da" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <rect x="4" y="8" width="16" height="12" rx="3" />
                <path d="M12 4v4" />
                <circle cx="12" cy="3" r="1" fill="#d5e2da" />
                <circle cx="9" cy="13" r="1.5" fill="#d5e2da" />
                <circle cx="15" cy="13" r="1.5" fill="#d5e2da" />
                <path d="M9 16.5h6" />
              </svg>
            </div>
            <div className="logo-text">
              <h1>SubBot</h1>
              <p>Substation AI</p>
            </div>
          </div>

          {/* New Chat Button */}
          <button className="new-chat-btn" onClick={handleNewChat}>
            <PlusCircle size={18} strokeWidth={2} />
            <span>New chat</span>
          </button>

          {/* RECENT CHATS List */}
          <div className="recent-chats-section">
            <div className="section-label">RECENT CHATS</div>
            <div className="chat-list">
              {chats.length === 0 ? (
                <div className="no-chats">No chats yet</div>
              ) : (
                chats.map((chat) => (
                  <div
                    key={chat.id}
                    className={`chat-item ${activeSessionId === chat.id ? 'active' : ''}`}
                    onClick={() => selectChat(chat.id)}
                  >
                    <MessageSquare size={16} strokeWidth={1.8} className="chat-item-icon" />
                    <span className="chat-title" title={chat.title || `Chat ${chat.id}`}>
                      {chat.title || (chat.messages && chat.messages[0] ? chat.messages[0].content.slice(0, 24) : `Chat ${chat.id}`)}
                    </span>
                    <button
                      className="delete-chat-btn"
                      onClick={(e) => handleDeleteChat(e, chat.id)}
                      title="Delete this chat"
                      aria-label="Delete this chat"
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Sidebar Bottom: Documents & User Profile */}
        <div className="sidebar-bottom">
          <div className="documents-link" onClick={openDocsModal}>
            <FileText size={17} strokeWidth={1.8} />
            <span>Documents</span>
          </div>

          <div style={{ marginTop: '6px', display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '8px 12px', background: '#e2d9ca', borderRadius: '10px', fontSize: '13px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', overflow: 'hidden' }}>
              <User size={15} color="#233d32" />
              <span style={{ fontWeight: 600, color: '#2b231a', textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap' }}>
                {currentUser || 'Guest'}
              </span>
            </div>
            <button 
              onClick={() => { setAuthModalOpen(true); setAuthError(''); }}
              style={{ color: '#588069', fontSize: '12px', fontWeight: 600, display: 'flex', alignItems: 'center', gap: '4px' }}
              title="Switch user / Login"
            >
              <KeyRound size={13} />
              <span>Auth</span>
            </button>
          </div>
        </div>
      </aside>

      {/* MAIN CHAT AREA */}
      <main className="main-content">
        {/* Mobile Top Navigation */}
        <div className="mobile-nav">
          <button className="menu-toggle-btn" onClick={() => setSidebarOpen(true)}>
            <Menu size={22} />
          </button>
          <div className="mobile-nav-title">
            <span>SubBot</span>
          </div>
          <button className="menu-toggle-btn" onClick={handleNewChat}>
            <PlusCircle size={20} />
          </button>
        </div>

        {/* Scrollable Chat Area */}
        <div className="chat-scroll-area">
          {messages.length === 0 ? (
            <div className="empty-state-container">
              {/* Green Center Icon Box */}
              <div className="center-icon-squircle">
                <svg width="34" height="34" viewBox="0 0 32 32" fill="none" stroke="#cde2d6" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M6 7v18h18" strokeWidth="2.4" />
                  <circle cx="13" cy="13" r="2.2" strokeWidth="2" />
                  <circle cx="23" cy="11" r="2.2" strokeWidth="2" />
                  <circle cx="17" cy="20" r="2.2" strokeWidth="2" />
                  <line x1="8.5" y1="13" x2="10.8" y2="13" />
                  <line x1="15.2" y1="12.6" x2="20.8" y2="11.4" />
                  <line x1="14.2" y1="14.8" x2="15.8" y2="18" />
                </svg>
              </div>

              {/* Title */}
              <h2 className="empty-state-title">
                What are you working on today?
              </h2>

              {/* 3 Suggestion Chips */}
              <div className="chips-row">
                <button className="suggestion-chip" onClick={() => handleChipClick('fault')}>
                  Fault diagnosis
                </button>
                <button className="suggestion-chip" onClick={() => handleChipClick('sop')}>
                  Safety SOP
                </button>
                <button className="suggestion-chip" onClick={() => handleChipClick('checklist')}>
                  Maintenance checklist
                </button>
              </div>
            </div>
          ) : (
            <div className="messages-list">
              {messages.map((msg, index) => (
                <div key={msg.id || index} className={`message-row ${msg.role}`}>
                  {msg.role === 'assistant' && (
                    <div className="assistant-avatar">
                      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#d5e2da" strokeWidth="2">
                        <rect x="4" y="8" width="16" height="12" rx="3" />
                        <path d="M12 4v4" />
                        <circle cx="9" cy="13" r="1.5" fill="#d5e2da" />
                        <circle cx="15" cy="13" r="1.5" fill="#d5e2da" />
                      </svg>
                    </div>
                  )}
                  <div className={msg.role === 'user' ? 'user-bubble' : 'assistant-card'}>
                    {renderMessageContent(msg)}
                  </div>
                </div>
              ))}
              <div ref={messagesEndRef} />
            </div>
          )}

          {/* Thinking / Waiting indicator */}
          {isLoading && (
            isIndexingDoc ? (
              <div className="indexing-pill">
                <Loader2 size={16} className="indexing-spinner" />
                <span className="indexing-text">
                  Indexing document, this may take a moment...
                </span>
              </div>
            ) : (
              <div className="thinking-pill">
                <span className="thinking-dot green" />
                <span className="thinking-dot tan" />
                <span className="thinking-dot tan" />
              </div>
            )
          )}
        </div>

        {/* BOTTOM INPUT SECTION */}
        <div className="input-bottom-section">
          {/* File Attachment Chip */}
          {attachedFile && (
            <div className="attached-file-chip">
              <Paperclip size={14} className="shrink-0" />
              <span className="truncate max-w-[200px] md:max-w-xs">{attachedFile.name}</span>
              <button 
                type="button" 
                className="remove-file-btn" 
                onClick={removeAttachedFile}
                title="Remove file"
              >
                <X size={14} />
              </button>
            </div>
          )}

          {/* Main Rounded Input Bar */}
          <form className="input-bar-container" onSubmit={handleSendMessage}>
            <input 
              type="file" 
              ref={fileInputRef} 
              style={{ display: 'none' }} 
              onChange={handleFileChange}
              accept=".pdf,.png,.jpg,.jpeg,.txt"
            />

            <button 
              type="button" 
              className="attach-btn" 
              onClick={() => fileInputRef.current?.click()}
              title="Attach document or image"
            >
              <Paperclip size={20} strokeWidth={1.8} />
            </button>

            <input
              ref={chatInputRef}
              type="text"
              className="chat-text-input"
              placeholder="Ask SubBot anything..."
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              disabled={isLoading}
            />

            <button 
              type="submit" 
              className="send-btn"
              disabled={isLoading || (!inputText.trim() && !attachedFile)}
              title="Send message"
            >
              <ArrowUp size={18} strokeWidth={2.5} />
            </button>
          </form>
        </div>
      </main>

      {/* DOCUMENTS MODAL */}
      {docsModalOpen && (
        <div className="modal-backdrop" onClick={() => setDocsModalOpen(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h2>Knowledge Base Documents</h2>
              <button className="modal-close-btn" onClick={() => setDocsModalOpen(false)}>
                <X size={20} />
              </button>
            </div>

            <input 
              type="file" 
              ref={docUploadInputRef} 
              style={{ display: 'none' }} 
              onChange={handleDocUpload}
              accept=".pdf,.png,.jpg,.jpeg"
            />
            <div 
              className="doc-upload-box" 
              onClick={() => !isUploadingDoc && docUploadInputRef.current?.click()}
            >
              <Upload size={24} style={{ margin: '0 auto 8px', color: '#588069' }} />
              <p style={{ fontSize: '14px', fontWeight: 500, color: '#2b231a' }}>
                {isUploadingDoc ? 'Uploading & Indexing document...' : 'Click to upload PDF or image to Knowledge Base'}
              </p>
              <p style={{ fontSize: '12px', color: '#8a8173', marginTop: '4px' }}>
                Documents will be OCR'd, chunked, and indexed with Qdrant + BM25
              </p>
            </div>

            <div className="docs-list">
              {documents.length === 0 ? (
                <p style={{ fontSize: '13px', color: '#9c9284', textAlign: 'center', margin: '20px 0' }}>
                  No documents uploaded yet.
                </p>
              ) : (
                documents.map((doc) => (
                  <div key={doc.id} className="doc-list-item">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <FileCode size={16} color="#588069" />
                      <span style={{ fontWeight: 500 }}>{doc.filename}</span>
                      {doc.indexed && (
                        <span style={{ fontSize: '11px', background: '#dcfce7', color: '#166534', padding: '2px 6px', borderRadius: '4px' }}>
                          Indexed
                        </span>
                      )}
                    </div>
                    <button 
                      className="doc-delete-btn" 
                      onClick={() => handleDeleteDoc(doc.id)}
                      title="Delete document"
                    >
                      <Trash2 size={16} />
                    </button>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {/* AUTH MODAL (Login / Register) */}
      {authModalOpen && (
        <div className="modal-backdrop" onClick={() => setAuthModalOpen(false)}>
          <div className="modal-card" style={{ maxWidth: '400px' }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h2>{authMode === 'login' ? 'Log in to SubBot' : 'Create an Account'}</h2>
              <button className="modal-close-btn" onClick={() => setAuthModalOpen(false)}>
                <X size={20} />
              </button>
            </div>

            <form onSubmit={handleAuthSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
              {authError && (
                <div style={{ background: '#fee2e2', border: '1px solid #ef4444', color: '#b91c1c', padding: '8px 12px', borderRadius: '8px', fontSize: '13px' }}>
                  {authError}
                </div>
              )}

              <div>
                <label style={{ display: 'block', fontSize: '13px', fontWeight: 600, color: '#4a4136', marginBottom: '6px' }}>Username</label>
                <input 
                  type="text" 
                  value={authUsername}
                  onChange={(e) => setAuthUsername(e.target.value)}
                  placeholder="e.g. divya"
                  style={{ width: '100%', padding: '10px 12px', borderRadius: '10px', border: '1.5px solid #c4b7a1', fontSize: '14px', outline: 'none' }}
                />
              </div>

              <div>
                <label style={{ display: 'block', fontSize: '13px', fontWeight: 600, color: '#4a4136', marginBottom: '6px' }}>Password</label>
                <input 
                  type="password" 
                  value={authPassword}
                  onChange={(e) => setAuthPassword(e.target.value)}
                  placeholder="Password"
                  style={{ width: '100%', padding: '10px 12px', borderRadius: '10px', border: '1.5px solid #c4b7a1', fontSize: '14px', outline: 'none' }}
                />
              </div>

              <button 
                type="submit" 
                style={{ marginTop: '8px', background: '#233d32', color: '#ffffff', padding: '12px', borderRadius: '10px', fontWeight: 600, fontSize: '14px' }}
              >
                {authMode === 'login' ? 'Log In' : 'Register'}
              </button>

              <div style={{ textAlign: 'center', marginTop: '6px', fontSize: '13px', color: '#716759' }}>
                {authMode === 'login' ? (
                  <span>Don't have an account? <button type="button" onClick={() => { setAuthMode('register'); setAuthError(''); }} style={{ color: '#233d32', fontWeight: 600, textDecoration: 'underline' }}>Register</button></span>
                ) : (
                  <span>Already have an account? <button type="button" onClick={() => { setAuthMode('login'); setAuthError(''); }} style={{ color: '#233d32', fontWeight: 600, textDecoration: 'underline' }}>Log In</button></span>
                )}
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
