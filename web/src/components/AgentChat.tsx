import { useCallback, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { ApiError } from '../api/client';
import { useAuth } from '../context/auth';
import ApprovalCard from './ApprovalCard';
import type { ApprovalData } from './ApprovalCard';

interface Message {
  role: 'user' | 'assistant';
  content: string;
}

interface TurnProgress {
  messages: Message[];
  status: string;
  status_label: string;
  recovery: { hint: string; actions: { label: string; message: string }[] } | null;
}

interface SessionResponse extends TurnProgress {
  pending_approval: ApprovalData | null;
}

interface TurnResponse extends TurnProgress {
  approval?: ApprovalData;
}

interface ChatSession extends TurnProgress {
  approval: ApprovalData | null;
}

type Decision = 'confirm' | 'cancel';
type Turn = { message: string } | { interrupt_id: string; action: Decision };
type Phase = 'loading' | 'ready' | 'sending' | 'deciding' | 'unavailable';

export default function AgentChat({ policyMode }: { policyMode: boolean }) {
  const { request } = useAuth();
  const [session, setSession] = useState<ChatSession | null>(null);
  const [input, setInput] = useState('');
  const [phase, setPhase] = useState<Phase>('loading');
  const [error, setError] = useState('');
  const activeRequest = useRef<AbortController | null>(null);
  const messagesEnd = useRef<HTMLDivElement>(null);
  const awaitingApproval = session?.status === 'awaiting_approval';
  const approval = awaitingApproval ? session?.approval : null;
  const canSend = phase === 'ready' && !awaitingApproval;
  const recovery = session?.recovery;

  // GET 返回完整历史，并把 pending_approval 对齐为当前卡片的状态。
  const readSession = useCallback(async (signal: AbortSignal): Promise<ChatSession> => {
    const { pending_approval, ...progress } = await request<SessionResponse>('/agent/session', { signal });
    return { ...progress, approval: pending_approval };
  }, [request]);

  // 初始化和重新读取时，用服务器的完整历史覆盖当前消息列表。
  const loadSession = useCallback(() => {
    if (activeRequest.current) return;
    const controller = new AbortController();
    const { signal } = controller;
    activeRequest.current = controller;

    void readSession(signal)
      .then((data) => {
        if (signal.aborted) return;
        setSession(data);
        setPhase('ready');
      })
      .catch((failure: unknown) => {
        if (signal.aborted || (failure instanceof ApiError && failure.status === 401)) return;
        setError('无法读取会话历史，请重新读取。');
        setPhase('unavailable');
      })
      .finally(() => {
        if (activeRequest.current === controller) activeRequest.current = null;
      });
  }, [readSession]);

  useEffect(() => {
    loadSession();
    return () => {
      activeRequest.current?.abort();
      activeRequest.current = null;
    };
  }, [loadSession]);

  // 初次恢复和新增回复后，将最新一条消息滚动到可见范围。
  useEffect(() => {
    messagesEnd.current?.scrollIntoView({ block: 'nearest' });
  }, [session?.messages]);

  function reloadSession() {
    if (activeRequest.current) return;
    setError('');
    setPhase('loading');
    loadSession();
  }

  async function runTurn(turn: Turn, clearInput = false) {
    const isMessage = 'message' in turn;
    if (phase !== 'ready' || activeRequest.current) return;
    if (isMessage ? !canSend : approval?.interrupt_id !== turn.interrupt_id) return;
    // 读取、发送和确认共用请求槽，连续点击也只会发出一次操作。
    const controller = new AbortController();
    const { signal } = controller;
    activeRequest.current = controller;
    setPhase(isMessage ? 'sending' : 'deciding');
    setError('');

    try {
      const result = await request<TurnResponse>(isMessage ? '/agent/messages' : '/agent/approval', {
        method: 'POST',
        body: JSON.stringify(turn),
        signal,
      });
      if (signal.aborted) return;

      // 两个 POST 都只返回新增的助手回复。普通发送同时追加本轮用户输入。
      const sentMessage: Message[] = isMessage ? [{ role: 'user', content: turn.message }] : [];
      setSession((previous) => ({
        ...result,
        approval: result.approval ?? null,
        messages: [...(previous?.messages ?? []), ...sentMessage, ...result.messages],
      }));
      if (clearInput) setInput('');
      setPhase('ready');
    } catch (failure) {
      if (signal.aborted || (failure instanceof ApiError && failure.status === 401)) return;
      const conflict = failure instanceof ApiError && failure.status === 409;

      // 旧卡片或未知回执先读取历史和草稿，等用户核对后继续操作。
      try {
        const latest = await readSession(signal);
        if (signal.aborted) return;
        setSession(latest);
        if (conflict) {
          setError(isMessage ? '当前有待确认的草稿。' : '草稿已处理或已更新，已重新读取会话。');
        } else {
          setError(isMessage ? '已重新读取会话，请核对本轮消息是否送达。' : '已重新读取会话，请核对操作结果。');
        }
        setPhase('ready');
      } catch (readFailure) {
        if (signal.aborted || (readFailure instanceof ApiError && readFailure.status === 401)) return;
        setError('操作结果待核对。请重新读取会话后再继续。');
        setPhase('unavailable');
      }
    } finally {
      if (activeRequest.current === controller) activeRequest.current = null;
    }
  }

  function handleSend(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message) return;
    if ([...message].length > 2000) {
      setError('消息长度不能超过 2000 字。');
      return;
    }
    void runTurn({ message }, true);
  }

  function decide(action: Decision) {
    if (approval) void runTurn({ interrupt_id: approval.interrupt_id, action });
  }

  return (
    <section className="desk-chat" aria-labelledby="desk-chat-title">
      <header className="chat-header">
        <h2 id="desk-chat-title">{policyMode ? '政策问答' : '服务台对话'}</h2>
        {session && <span>{session.status_label}</span>}
      </header>

      {phase === 'loading' && <p role="status">正在读取会话…</p>}
      {session && (
        <div className="chat-history" role="log" aria-label="对话记录">
          {session.messages.length ? (
            <ul className="chat-messages">
              {session.messages.map((message, index) => (
                <li key={index} className="chat-message" data-role={message.role}>
                  <span className="chat-message-author">{message.role === 'user' ? '你' : '助手'}</span>
                  <div className="chat-bubble">{message.content}</div>
                </li>
              ))}
            </ul>
          ) : (
            <p>暂无对话记录。</p>
          )}
          <div ref={messagesEnd} />
        </div>
      )}

      {phase === 'sending' && <p role="status">正在发送…</p>}
      {error && <p role="alert" className="auth-alert">{error}</p>}
      {phase === 'unavailable' && (
        <button type="button" className="text-button" onClick={reloadSession}>重新读取</button>
      )}
      {approval && (
        <ApprovalCard
          data={approval}
          disabled={phase !== 'ready'}
          isSubmitting={phase === 'deciding'}
          onConfirm={() => decide('confirm')}
          onCancel={() => decide('cancel')}
        />
      )}
      {awaitingApproval && !approval && phase === 'ready' && (
        <div className="recovery-panel">
          <p role="status">当前草稿信息待同步。</p>
          <button type="button" className="text-button" onClick={reloadSession}>重新读取</button>
        </div>
      )}
      {recovery && (
        <section className="recovery-panel" aria-label="提交结果恢复">
          <p>{recovery.hint}</p>
          <div className="card-actions">
            {recovery.actions.map((action) => (
              <button
                key={action.message}
                type="button"
                className="secondary-button"
                disabled={!canSend}
                onClick={() => void runTurn({ message: action.message })}
              >
                {action.label}
              </button>
            ))}
          </div>
        </section>
      )}

      <form className="chat-form" onSubmit={handleSend}>
        <input
          aria-label="消息"
          type="text"
          value={input}
          onChange={(event) => setInput(event.target.value)}
          placeholder={policyMode ? '输入要查询的设备政策' : '输入消息'}
          disabled={!canSend}
        />
        <button type="submit" className="primary-button" disabled={!canSend || !input.trim()}>发送</button>
      </form>
    </section>
  );
}
