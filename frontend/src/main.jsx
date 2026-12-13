import Account from './account';
import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  ArrowDownRight, ArrowRight, ArrowUp, Check, CircleAlert, Copy,
  Trash2, LogOut, Replace, FileText, FileUp, FolderOpen, History, Layers3, MessageSquare, PanelRight, Plus, X,
} from 'lucide-react';
import { BorderBeam } from 'border-beam';
import { BotAvatar } from 'bot-avatars';
import { Liquid } from 'liquid-gooey';
import { BEND_DEFAULTS, MetalFx, useMetalBend } from 'metal-fx';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import '@fontsource-variable/roboto';
import './transitions.css';
import './styles.css';

const API = '/api/v1';
const PdfViewer = lazy(() => import('./pdf-viewer'));

async function request(path, options) {
  const response = await fetch(API + path, options).catch((error) => {
    if (error.name === 'AbortError') throw error;
    throw new Error("Can't connect to Folio. Try again.", { cause: error });
  });
  const data = await response.json().catch(() => null);
  if (response.status === 401 && !path.startsWith('/auth/')) window.dispatchEvent(new Event('folio:expired'));
  if (!response.ok) {
    throw new Error(typeof data?.detail === 'string'
      ? data.detail : 'Something went wrong. Try again.');
  }
  return data;
}

function MatrixLoader() {
  return (
    <span className="t-matrix" aria-hidden="true">
      {Array.from({ length: 16 }, (_, index) => (
        <i key={index} style={{ '--d': (index % 4) * 120 }} />
      ))}
    </span>
  );
}

function AttachmentControls({
  buttonRef, documents, uploading, pending, menu, setMenu, onUpload, onSelect, onDelete, selectedIds,
}) {
  const open = Boolean(menu);
  const browsing = menu === 'files';
  const disabled = uploading || pending;

  return (
    <div
      className="attachment-control"
      data-open={open}
      onKeyDown={(event) => {
        if (event.key === 'Escape' && open) {
          event.stopPropagation();
          setMenu('');
          buttonRef.current?.focus();
        }
      }}
    >
      <Liquid className="attachment-liquid" blur={6} contrast={18} fill="#303030">
        <Liquid.Item
          className="attachment-orb attachment-toggle"
          x={open ? 52 : 0}
          y={open ? 60 : 0}
          transition="bouncy"
          radius={22}
        >
          <button
            ref={buttonRef}
            type="button"
            className="attachment-action attachment-add"
            aria-label={uploading ? 'Adding file' : 'Add file'}
            aria-expanded={open}
            title="Add file"
            onClick={() => setMenu(open ? '' : 'actions')}
            disabled={disabled}
          >
            {uploading ? <MatrixLoader /> : <Plus size={20} aria-hidden="true" />}
          </button>
        </Liquid.Item>

        <Liquid.Item className="attachment-orb" y={open ? 13 : 0} transition="bouncy" radius={22}>
          <button
            type="button"
            className="attachment-action"
            aria-label="Upload file"
            title="Upload file"
            aria-hidden={!open}
            disabled={!open || disabled}
            onClick={() => {
              setMenu('');
              onUpload();
            }}
          >
            <FileUp size={20} aria-hidden="true" />
          </button>
        </Liquid.Item>
        <Liquid.Item
          className="attachment-orb"
          x={open ? 104 : 0}
          y={open ? 13 : 0}
          transition="bouncy"
          delay={25}
          radius={22}
        >
          <button
            type="button"
            className="attachment-action"
            aria-label="Choose a saved file"
            title="Choose a saved file"
            aria-hidden={!open}
            aria-expanded={browsing}
            aria-controls="uploaded-documents"
            disabled={!open || disabled}
            onClick={() => setMenu(browsing ? 'actions' : 'files')}
          >
            <FolderOpen size={20} aria-hidden="true" />
          </button>
        </Liquid.Item>
      </Liquid>
      <div className="attachment-files" id="uploaded-documents" aria-label="Saved files" hidden={!browsing}>
          {!documents.length && <p className="history-empty">No saved files yet.</p>}
          {documents.length > 0 && <p className="history-empty">Select up to four files.</p>}
          {documents.map((document) => (
            <div className="file-row" key={document.document_id}>
            <button
              type="button"
              className="history-item"
              aria-pressed={selectedIds.includes(document.document_id)}
              onClick={() => {
                setMenu('');
                onSelect(document.document_id);
              }}
            >
              <FileText size={16} aria-hidden="true" />
              <span><strong>{document.filename}</strong><small>Version {document.version}</small></span>
            </button>
            <button type="button" className="icon-button" title="Replace file" aria-label={'Replace ' + document.filename}
              onClick={() => { setMenu(''); onUpload(document.document_id); }}><Replace size={16} /></button>
            <button type="button" className="icon-button" title="Delete all versions" aria-label={'Delete ' + document.filename}
              onClick={() => onDelete(document)}><Trash2 size={16} /></button>
            </div>
          ))}
      </div>
    </div>
  );
}

function SendButton({ disabled, reducedMotion }) {
  const ring = useRef(null);
  const paused = disabled || reducedMotion;
  useMetalBend(ring, () => ({ ...BEND_DEFAULTS, enabled: !paused }));

  return (
    <MetalFx
      ref={ring}
      className="send-metal"
      preset="silver"
      variant="circle"
      theme="dark"
      innerShadow
      normalizeHostStyles={false}
      strength={disabled ? 0.35 : 1}
      disableGlow={disabled}
      paused={paused}
    >
      <button type="submit" className="send" aria-label="Send question" disabled={disabled}>
        <ArrowUp size={21} strokeWidth={2.4} aria-hidden="true" />
      </button>
    </MetalFx>
  );
}

const thinkingLabels = ['Checking the file…', 'Writing an answer…'];

function ThinkingStates({ reducedMotion, writing }) {
  const [index, setIndex] = useState(0);

  useEffect(() => {
    if (reducedMotion || writing) return;
    const timer = window.setInterval(() => setIndex((value) => 1 - value), 2000);
    return () => window.clearInterval(timer);
  }, [reducedMotion, writing]);

  return (
    <div className="thinking" role="status" aria-label="Answering your question">
      <span className="thinking-avatar" aria-hidden="true">
        <BotAvatar
          type="clover"
          state="working"
          face="mouth"
          size={54}
          color="#dedede"
          shading="smooth"
          theme="dark"
          paused={reducedMotion}
          interactive={!reducedMotion}
        />
      </span>
      <span className="thinking-loader"><MatrixLoader /></span>
      <span className="t-think" aria-hidden="true">
        <span className="t-think-sizer">{thinkingLabels[0]}</span>
        {thinkingLabels.map((label, position) => (
          <span
            className={`t-think-text ${position === (writing ? 1 : index) ? 'is-current' : 'is-exit'}`}
            data-text={label}
            key={label}
          >
            {label}
          </span>
        ))}
      </span>
    </div>
  );
}

const markdownComponents = {
  table: ({ children }) => (
    <div className="answer-table" role="region" aria-label="Answer table" tabIndex={0}>
      <table>{children}</table>
    </div>
  ),
};

function groupCitations(citations) {
  const sources = new Map();
  for (const citation of citations) {
    const key = `${citation.document_id}:${citation.source_type}:${citation.source_number}`;
    if (!sources.has(key)) {
      sources.set(key, { ...citation, key, chunks: new Map() });
    }
    sources.get(key).chunks.set(citation.chunk_number, citation);
  }
  return [...sources.values()];
}

function CitationButton({ citation, sourceUrl, onOpenSource }) {
  const isPage = citation.source_type === 'page';
  const location = `${isPage ? 'Page' : 'Element'} ${citation.source_number}`;
  const label = (
    <>
      <FileText size={14} aria-hidden="true" />
      <span>{citation.filename}</span>
      <small>{location}</small>
    </>
  );

  if (!isPage) return <div className="citation">{label}</div>;

  const params = new URLSearchParams();
  for (const [number, chunk] of citation.chunks) {
    const { highlight_start: start, highlight_end: end } = chunk;
    const reference = Number.isInteger(start) && Number.isInteger(end)
      ? `${number}:${start}:${end}`
      : String(number);
    params.append('chunks', reference);
  }
  const endpoint = `${API}/documents/${encodeURIComponent(citation.document_id)}/pdf/pages/${citation.source_number}`;
  const url = `${endpoint}?${params}#page=${citation.source_number}`;

  return (
    <button
      type="button"
      className="citation citation-button"
      aria-controls="pdf-source"
      aria-expanded={sourceUrl === url}
      aria-label={`Open ${citation.filename}, ${location}, with highlights`}
      onClick={(event) => onOpenSource(
        { url, filename: citation.filename, page: citation.source_number },
        event.currentTarget,
      )}
    >
      {label}
      <PanelRight size={13} aria-hidden="true" />
    </button>
  );
}

function AttachmentCard({ filename, onRemove, disabled }) {
  return (
    <div className="attachment-card">
      <span className="attachment-file-icon"><FileText size={18} aria-hidden="true" /></span>
      <span className="attachment-file-name" title={filename}>
        <strong>{filename}</strong>
        <small>{filename.split('.').pop().toUpperCase()}</small>
      </span>
      {onRemove && (
        <button
          type="button"
          className="icon-button attachment-remove"
          aria-label={`Remove ${filename} from chat`}
          onClick={onRemove}
          disabled={disabled}
        >
          <X size={16} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}

function pdfPaneWidths(pane) {
  const layout = pane.parentElement;
  const style = getComputedStyle(layout);
  const total = layout.clientWidth;
  const min = Math.ceil(parseFloat(style.getPropertyValue('--pdf-min-width')));
  const chatMinimum = parseFloat(style.getPropertyValue('--chat-min-width'));
  const maxPercent = parseFloat(style.getPropertyValue('--pdf-max-width'));
  const max = Math.max(min, Math.floor(Math.min(total - chatMinimum, total * maxPercent / 100)));
  return { layout, total, min, max, current: Math.round(pane.getBoundingClientRect().width) };
}

function PdfResizeHandle({ pane }) {
  const drag = useRef(null);
  const [widths, setWidths] = useState(null);

  useEffect(() => {
    const panel = pane.current;
    const observer = new ResizeObserver(() => {
      const { min, max, current } = pdfPaneWidths(panel);
      setWidths({ min, max, current });
    });
    observer.observe(panel);
    observer.observe(panel.parentElement);
    return () => observer.disconnect();
  }, [pane]);

  function resize(width, limits) {
    const bounded = Math.min(limits.max, Math.max(limits.min, width));
    limits.layout.style.setProperty('--pdf-width', `${bounded / limits.total * 100}%`);
  }

  return (
    <div
      className="pdf-resize-handle"
      role="separator"
      tabIndex={0}
      aria-label="Resize PDF panel"
      aria-controls="pdf-source"
      aria-orientation="vertical"
      aria-valuemin={widths?.min}
      aria-valuemax={widths?.max}
      aria-valuenow={widths?.current}
      aria-valuetext={widths ? `${widths.current} pixels wide` : undefined}
      onPointerDown={(event) => {
        if (event.button !== 0 || !event.isPrimary) return;
        event.preventDefault();
        event.currentTarget.focus({ preventScroll: true });
        event.currentTarget.setPointerCapture(event.pointerId);
        const limits = pdfPaneWidths(pane.current);
        drag.current = { pointerId: event.pointerId, position: event.clientX, limits };
      }}
      onPointerMove={(event) => {
        const start = drag.current;
        if (start?.pointerId === event.pointerId) {
          resize(start.limits.current + start.position - event.clientX, start.limits);
        }
      }}
      onLostPointerCapture={() => { drag.current = null; }}
      onKeyDown={(event) => {
        const limits = pdfPaneWidths(pane.current);
        const step = event.shiftKey ? 80 : 24;
        const widthsByKey = {
          ArrowLeft: limits.current + step,
          ArrowRight: limits.current - step,
          Home: limits.min,
          End: limits.max,
        };
        if (!Object.hasOwn(widthsByKey, event.key)) return;
        event.preventDefault();
        resize(widthsByKey[event.key], limits);
      }}
    />
  );
}

function PdfSource({ source, onClose }) {
  const pane = useRef(null);
  const [zoom, setZoom] = useState(100);

  return (
    <aside className="pdf-source" id="pdf-source" aria-label="PDF source" ref={pane}>
      <PdfResizeHandle pane={pane} />
      <header className="pdf-source-header">
        <FileText size={17} aria-hidden="true" />
        <span className="pdf-source-name" title={source.filename}>{source.filename}</span>
        <button type="button" className="icon-button" aria-label="Close PDF source" onClick={onClose}>
          <X size={18} aria-hidden="true" />
        </button>
      </header>
      <Suspense fallback={<p className="pdf-source-status" role="status">Loading PDF…</p>}>
        <PdfViewer key={source.url} source={source} zoom={zoom} onZoomChange={setZoom} />
      </Suspense>
    </aside>
  );
}

function Answer({
  message, revealing, reducedMotion, onRevealEnd, onRevealProgress, sourceUrl, onOpenSource,
}) {
  const [copied, setCopied] = useState(false);
  const [visibleWords, setVisibleWords] = useState(0);
  const words = useMemo(() => message.answer.match(/^\s+|\S+\s*/g) ?? [], [message.answer]);
  const sources = useMemo(() => groupCitations(message.citations), [message.citations]);
  const writing = revealing && !reducedMotion;

  useEffect(() => {
    if (!revealing) return;
    if (reducedMotion || words.length === 0) {
      onRevealEnd();
      return;
    }

    let count = 0;
    const delay = Math.max(8, Math.min(45, 4000 / words.length));
    const timer = window.setInterval(() => {
      count += 1;
      setVisibleWords(count);
      if (count === words.length) {
        window.clearInterval(timer);
        onRevealEnd();
      }
    }, delay);
    return () => window.clearInterval(timer);
  }, [revealing, reducedMotion, words, onRevealEnd]);

  useEffect(() => {
    if (writing) onRevealProgress();
  }, [writing, visibleWords, onRevealProgress]);

  async function copyAnswer() {
    try {
      await navigator.clipboard.writeText(message.answer);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  }

  return (
    <article className="reply" aria-busy={writing}>
      <div className="reply-icon"><Layers3 size={17} /></div>
      <div className="reply-content">
        <div className="reply-header">
          <h2>Folio</h2>
          {!writing && <button
            className="icon-button copy-button"
            type="button"
            onClick={copyAnswer}
            aria-label={copied ? 'Answer copied' : 'Copy answer'}
            title={copied ? 'Copied' : 'Copy answer'}
          >
            {copied ? <Check size={15} /> : <Copy size={15} />}
          </button>}
        </div>
        <div className="answer-body">
          <Markdown remarkPlugins={[remarkGfm]} components={markdownComponents} skipHtml disallowedElements={['img']}>
            {writing ? words.slice(0, visibleWords).join('') : message.answer}
          </Markdown>
        </div>
        {!writing && sources.length > 0 && (
          <div className="citations" aria-label="Citations">
            {sources.map((citation) => (
              <CitationButton
                key={citation.key}
                citation={citation}
                sourceUrl={sourceUrl}
                onOpenSource={onOpenSource}
              />
            ))}
          </div>
        )}
      </div>
    </article>
  );
}

function App({ account, signOut }) {
  const [additionalIds, setAdditionalIds] = useState([]);
  const replaceId = useRef(null);
  const [documents, setDocuments] = useState([]);
  const [documentId, setDocumentId] = useState('');
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [pendingQuestion, setPendingQuestion] = useState('');
  const [revealing, setRevealing] = useState(false);
  const [attachmentMenu, setAttachmentMenu] = useState('');
  const [libraryError, setLibraryError] = useState('');
  const [error, setError] = useState('');
  const [question, setQuestion] = useState('');
  const [chats, setChats] = useState([]);
  const [activeChatId, setActiveChatId] = useState('');
  const [pdfSource, setPdfSource] = useState(null);
  const [reducedMotion, setReducedMotion] = useState(
    () => window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  );
  const fileInput = useRef(null);
  const attachButton = useRef(null);
  const composer = useRef(null);
  const historyPanel = useRef(null);
  const sourceTrigger = useRef(null);
  const activeQuestion = useRef(null);
  const transcriptEnd = useRef(null);
  const followReply = useRef(true);
  const selected = documents.find((document) => document.document_id === documentId);
  const activeChat = chats.find((chat) => chat.id === activeChatId);
  const pending = Boolean(pendingQuestion);
  const busy = pending || revealing;
  const showAttachment = selected && !activeChat && !pending;
  const selectedIds = [documentId, ...additionalIds].filter(Boolean);
  const attachments = selectedIds.map(id => documents.find(doc => doc.document_id === id)).filter(Boolean);
  const messages = [...(activeChat?.messages || []), ...(pending ? [{ question: pendingQuestion }] : [])];
  const finishReveal = useCallback(() => setRevealing(false), []);
  const scrollToLatest = useCallback(() => {
    if (followReply.current) transcriptEnd.current?.scrollIntoView({ block: 'end' });
  }, []);

  useEffect(() => {
    loadDocuments();
    const preference = window.matchMedia('(prefers-reduced-motion: reduce)');
    const update = () => setReducedMotion(preference.matches);
    preference.addEventListener('change', update);
    return () => preference.removeEventListener('change', update);
  }, []);

  useEffect(() => {
    scrollToLatest();
  }, [messages.length, busy, activeChatId, scrollToLatest]);

  async function loadDocuments(preferredId) {
    setLoading(true);
    setLibraryError('');
    try {
      const [list, history] = await Promise.all([request('/documents'), request('/chats')]);
      setChats(history);
      setDocuments(list);
      if (preferredId) chooseDocument(preferredId, true);
    } catch (failure) {
      setLibraryError(failure.message);
    } finally {
      setLoading(false);
    }
  }

  async function upload(event) {
    const [file] = event.target.files;
    event.target.value = '';
    if (!file) return;
    setUploading(true);
    setLibraryError('');
    setError('');
    try {
      const form = new FormData();
      form.set('file', file);
      const replace = replaceId.current ? '&replace_id=' + replaceId.current : '';
      const job = await request('/documents?background=true&embed=true' + replace, { method: 'POST', body: form });
      const deadline = Date.now() + 10 * 60_000;
      for (;;) {
        if (Date.now() >= deadline) throw new Error('Processing continues. Check saved files in a few minutes.');
        await new Promise(resolve => setTimeout(resolve, 1200));
        const { status, result } = await request('/jobs/' + job.job_id);
        if (status === 'failed') throw new Error(result.detail);
        if (status === 'complete') {
          await loadDocuments(result.document_id);
          break;
        }
      }
    } catch (failure) {
      setError(failure.message);
    } finally {
      setUploading(false);
    }
  }

  function pickFile(id = null) {
    if (id && !window.confirm('Replace this file? Earlier versions will be archived and related chats will be deleted.')) return;
    if (!activeChat && !id && selectedIds.length >= 4) {
      setError('Remove one of the four files before uploading another.');
      return;
    }
    replaceId.current = id;
    fileInput.current.click();
  }

  function chooseDocument(id, uploaded = false) {
    const ids = activeChat ? [] : selectedIds.filter(key => !uploaded || key !== replaceId.current);
    if (ids.includes(id) && uploaded && !replaceId.current) return;
    const next = ids.includes(id) ? ids.filter(key => key !== id) : [...ids, id];
    if (next.length > 4) {
      setError('Remove a file before adding another. You can ask about four at a time.');
      return;
    }
    resetChat({ keepDraft: true });
    setDocumentId(next[0] || '');
    setAdditionalIds(next.slice(1));
    attachButton.current?.focus();
  }

  async function deleteFile(doc) {
    if (!window.confirm('Delete all versions of ' + doc.filename + ' and their chats?')) return;
    try {
      await request('/documents/' + doc.document_id, { method: 'DELETE' });
      if (selectedIds.includes(doc.document_id)) startNewChat();
      await loadDocuments();
    } catch (failure) {
      setError(failure.message);
    }
  }

  async function deleteChat(id) {
    if (!window.confirm('Delete this chat? Your files will be kept.')) return;
    try {
      await request('/chats/' + id, { method: 'DELETE' });
      if (id === activeChatId) startNewChat();
      setChats(current => current.filter(chat => chat.id !== id));
    } catch (failure) {
      setError(failure.message);
    }
  }

  function resetChat({ keepDraft = false } = {}) {
    activeQuestion.current?.abort();
    activeQuestion.current = null;
    setActiveChatId('');
    setPdfSource(null);
    sourceTrigger.current = null;
    setPendingQuestion('');
    setRevealing(false);
    followReply.current = true;
    if (!keepDraft) setQuestion('');
    setAttachmentMenu('');
    setError('');
    historyPanel.current?.hidePopover();
  }

  function startNewChat() {
    resetChat();
    setDocumentId('');
    setAdditionalIds([]);
    requestAnimationFrame(() => {
      const input = composer.current;
      (input?.disabled ? attachButton.current : input)?.focus();
    });
  }

  function openChat(chat) {
    resetChat();
    setDocumentId(chat.documentId);
    setAdditionalIds(chat.additionalIds || []);
    setActiveChatId(chat.id);
  }

  function openPdfSource(source, trigger) {
    sourceTrigger.current = trigger;
    setPdfSource(source);
    requestAnimationFrame(() => trigger.scrollIntoView({ block: 'nearest' }));
  }

  function closePdfSource() {
    setPdfSource(null);
    sourceTrigger.current?.focus();
  }

  async function ask(value) {
    const text = value.trim();
    if (!text || busy || activeQuestion.current || uploading) return;
    if (!selected || attachments.some(doc => !doc.searchable)) {
      setError(selected ? 'Upload this file again to send your question.' : 'Add a file before sending your question.');
      setAttachmentMenu('actions');
      attachButton.current?.focus();
      return;
    }

    const controller = new AbortController();
    activeQuestion.current = controller;
    followReply.current = true;
    setPendingQuestion(text);
    setAttachmentMenu('');
    setError('');
    setQuestion('');
    try {
      const id = activeChatId || crypto.randomUUID();
      const answer = await request('/chat', {
        method: 'POST',
        signal: controller.signal,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          document_id: documentId,
          question: text,
          conversation_id: id,
          additional_ids: additionalIds,
        }),
      });
      if (activeQuestion.current !== controller) return;
      const chat = {
        additionalIds,
        id,
        documentId,
        filename: selected.filename,
        messages: [...(activeChat?.messages || []), { question: text, ...answer }],
      };
      setChats((current) => [chat, ...current.filter((entry) => entry.id !== id)]);
      setActiveChatId(id);
      setRevealing(!reducedMotion);
    } catch (failure) {
      if (activeQuestion.current !== controller) return;
      setQuestion(text);
      setError(failure.message);
    } finally {
      if (activeQuestion.current === controller) {
        activeQuestion.current = null;
        setPendingQuestion('');
      }
    }
  }

  const isHandbook = selected?.filename === 'Nimbus_Orchard_Handbook.pdf';
  const suggestions = isHandbook
    ? [
        ['Product warranty', 'How long is the DewPoint Sensor warranty?'],
        ['Vacation policy', 'How much paid vacation do full-time staff get?'],
        ['About the sensor', 'What does the DewPoint Sensor measure?'],
      ]
    : [
        ['Summarize', 'Summarize the main points in this document.'],
        ['Key details', 'What are the most important details in this document?'],
        ['Action items', 'What actions does this document recommend?'],
      ];

  return (
    <main className={`chat ${pdfSource ? 'has-pdf-source' : ''}`}>
      <input ref={fileInput} type="file" accept=".pdf,.docx,.csv,.json" onChange={upload} hidden />
      <header className="topbar">
        <div className="brand">
          <span className="brand-icon"><Layers3 size={18} strokeWidth={1.7} aria-hidden="true" /></span>
          <strong>Folio</strong>
        </div>
        <div className="header-actions">
          {loading && <span className="document-loading" role="status" aria-label="Loading documents"><MatrixLoader /></span>}
          <button type="button" className="header-button new-chat" aria-label="New chat" title="New chat" disabled={uploading} onClick={startNewChat}>
            <Plus size={16} aria-hidden="true" /><span>New chat</span>
          </button>
          <button
            type="button"
            className="header-button history-toggle"
            aria-label="Previous chats"
            title="Previous chats"
            popoverTarget="previous-chats"
          >
            <History size={16} aria-hidden="true" /><span>Previous chats</span>
          </button>
          <button type="button" className="header-button" aria-label="Sign out" title={'Sign out of ' + account.username}
            onClick={() => signOut().catch(failure => setError(failure.message))}><LogOut size={16} /></button>
        </div>
      </header>

      <section className="history-popover" id="previous-chats" ref={historyPanel} popover="auto" aria-labelledby="history-title">
        <h2 id="history-title">Previous chats</h2>
        {!chats.length && <p className="history-empty">No chats yet.</p>}
        {chats.map((chat) => (
          <div className="file-row" key={chat.id}>
          <button
            className="history-item"
            type="button"
            key={chat.id}
            onClick={() => openChat(chat)}
            disabled={uploading}
            aria-pressed={chat.id === activeChatId}
          >
            <MessageSquare size={15} aria-hidden="true" />
            <span>
              <strong>{chat.messages[0].question}</strong>
              <small>{chat.filename}</small>
            </span>
          </button>
          <button className="icon-button" type="button" aria-label="Delete chat" onClick={() => deleteChat(chat.id)}>
            <Trash2 size={16} /></button>
          </div>
        ))}
      </section>

      <div
        className="conversation"
        onScroll={(event) => {
          const { scrollTop, scrollHeight, clientHeight } = event.currentTarget;
          followReply.current = scrollHeight - scrollTop - clientHeight < 80;
        }}
      >
        <div className="conversation-inner">
          {messages.length === 0 ? (
            <section className="welcome">
              <div className="welcome-mark" aria-hidden="true"><Layers3 size={28} strokeWidth={1.55} /></div>
              <h1>Ask about a document<span>.</span></h1>
              <p>{selected?.searchable
                ? 'Ask a question and see which page or section the answer came from.'
                : selected ? 'Upload the file again to ask about it.' : 'Use + to add a PDF, DOCX, CSV or JSON file.'}</p>
              {selected?.searchable && (
                <div className="suggestions" aria-label="Suggested questions">
                  {suggestions.map(([label, prompt]) => (
                    <button key={label} onClick={() => ask(prompt)} disabled={uploading}>
                      <ArrowDownRight size={15} />
                      <span>{label}</span>
                      <ArrowRight size={14} className="suggestion-arrow" />
                    </button>
                  ))}
                </div>
              )}
            </section>
          ) : (
            <section className="transcript" aria-label="Chat messages" aria-live="polite">
              {messages.map((message, index) => {
                const revealingMessage = revealing && index === messages.length - 1;
                return (
                  <div className="exchange" key={index}>
                    <div className="user-message">
                      {index === 0 && attachments.map(doc =>
                        <AttachmentCard key={doc.document_id} filename={doc.filename} />)}
                      <p className="question-bubble">{message.question}</p>
                    </div>
                    {(message.answer === undefined || revealingMessage) && (
                      <ThinkingStates reducedMotion={reducedMotion} writing={revealingMessage} />
                    )}
                    {message.answer !== undefined && (
                      <Answer
                        key={activeChatId}
                        message={message}
                        revealing={revealingMessage}
                        reducedMotion={reducedMotion}
                        onRevealEnd={finishReveal}
                        onRevealProgress={scrollToLatest}
                        sourceUrl={pdfSource?.url}
                        onOpenSource={openPdfSource}
                      />
                    )}
                  </div>
                );
              })}
              <span ref={transcriptEnd} className="transcript-end" />
            </section>
          )}
        </div>
      </div>

      <div className="composer-dock">
        <div className="composer-inner">
          {error && <div className="chat-error" role="alert"><CircleAlert size={17} /> {error}</div>}
          {libraryError && (
            <div className="chat-error" role="alert">
              <CircleAlert size={17} /> {libraryError}
              <button type="button" onClick={() => loadDocuments()}>Retry</button>
            </div>
          )}
          <BorderBeam
            className="composer-beam"
            size="md"
            theme="dark"
            colorVariant="mono"
            staticColors
            duration={7}
            brightness={0.9}
            strength={0.65}
            active={!reducedMotion}
          >
            <form className="composer" onSubmit={(event) => { event.preventDefault(); ask(question); }}>
              {showAttachment && <div className="attached-list">{attachments.map(doc => (
                <AttachmentCard key={doc.document_id} filename={doc.filename}
                  onRemove={() => chooseDocument(doc.document_id)} disabled={busy || uploading} />
              ))}</div>}
              <textarea
                ref={composer}
                aria-label="Question"
                placeholder="Ask a question…"
                rows={2}
                maxLength={2000}
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault();
                    event.currentTarget.form.requestSubmit();
                  }
                }}
                disabled={busy || uploading}
              />
              <div className="composer-footer">
                <AttachmentControls
                  buttonRef={attachButton}
                  documents={documents}
                  uploading={uploading}
                  pending={busy}
                  menu={attachmentMenu}
                  setMenu={setAttachmentMenu}
                  onUpload={pickFile}
                  onDelete={deleteFile}
                  selectedIds={selectedIds}
                  onSelect={chooseDocument}
                />
                <SendButton disabled={!question.trim() || busy || uploading} reducedMotion={reducedMotion} />
              </div>
            </form>
          </BorderBeam>
          {!selected?.searchable && (
            <p className="composer-note">
              {selected ? (
                <>
                  {selected.needs_upload ? 'The saved copy is missing. ' : 'This file isn’t ready for chat. '}
                  <button type="button" onClick={() => pickFile()} disabled={uploading}>
                    Upload it again
                  </button>
                </>
              ) : 'Up to 10 MiB per file.'}
            </p>
          )}
        </div>
      </div>
      {pdfSource && <PdfSource source={pdfSource} onClose={closePdfSource} />}
    </main>
  );
}

createRoot(document.getElementById('root')).render(
  <Account request={request}>{(account, signOut) =>
    <App key={account.username} account={account} signOut={signOut} />}</Account>,
);
