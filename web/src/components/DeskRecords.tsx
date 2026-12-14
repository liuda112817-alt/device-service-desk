import { useEffect, useState } from 'react';
import { ApiError } from '../api/client';
import { useAuth } from '../context/auth';

export type RecordsView = 'devices' | 'myTickets' | 'queue' | 'assigned';

interface Device {
  device_id: string;
  device_name: string;
}

interface Ticket {
  ticket_id: string;
  device_id: string;
  fault_description: string;
  status: string;
  assignee_id?: string | null;
  resolution?: string | null;
  reject_reason?: string | null;
}

interface Fault {
  fault_id: string;
  fault_description: string;
}

type Result<T> = { state: 'loading' } | { state: 'error'; message: string } | { state: 'ready'; data: T };
type Records = { devices: Device[] } | { tickets: Ticket[] };

const views: Record<RecordsView, { title: string; path: string; empty: string }> = {
  devices: { title: '我的设备', path: '/devices/me', empty: '当前账号名下暂无设备。' },
  myTickets: { title: '我的报修', path: '/tickets/me', empty: '暂无报修工单。' },
  queue: { title: '待接单池', path: '/tickets/queue', empty: '当前没有待接单工单。' },
  assigned: { title: '我的待处理工单', path: '/tickets/assigned', empty: '当前没有处理中工单。' },
};

const ticketStatuses: Record<string, string> = {
  pending: '待接单',
  in_progress: '处理中',
  awaiting_acceptance: '待验收',
  closed: '已关闭',
};

function TicketFaults({ ticketId }: { ticketId: string }) {
  const { request } = useAuth();
  const [result, setResult] = useState<Result<Fault[]>>({ state: 'loading' });

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    // 使用员工、当前接单人和待接单维修员均可按权限访问的故障记录接口。
    void request<Fault[]>(
      '/tickets/' + encodeURIComponent(ticketId) + '/faults', { signal },
    ).then((data) => {
      if (!signal.aborted) setResult({ state: 'ready', data });
    }).catch((error: unknown) => {
      if (!signal.aborted) {
        setResult({ state: 'error', message: error instanceof ApiError ? error.detail : '无法读取故障记录。' });
      }
    });
    return () => controller.abort();
  }, [request, ticketId]);

  if (result.state === 'loading') return <p role="status">正在读取故障记录…</p>;
  if (result.state === 'error') return <p className="auth-alert" role="alert">{result.message}</p>;
  if (!result.data.length) return <p>暂无故障记录。</p>;
  return (
    <ul className="fault-records" aria-label="故障记录">
      {result.data.map((fault) => <li key={fault.fault_id}>{fault.fault_description}</li>)}
    </ul>
  );
}

export default function DeskRecords({ view }: { view: RecordsView }) {
  const { request } = useAuth();
  const [result, setResult] = useState<Result<Records>>({ state: 'loading' });
  const [version, setVersion] = useState(0);
  const [openTicket, setOpenTicket] = useState<string | null>(null);
  const { title, path, empty } = views[view];

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    void request<Records>(path, { signal }).then((data) => {
      if (!signal.aborted) setResult({ state: 'ready', data });
    }).catch((error: unknown) => {
      if (!signal.aborted) {
        setResult({ state: 'error', message: error instanceof ApiError ? error.detail : '无法读取列表，请重试。' });
      }
    });
    return () => controller.abort();
  }, [path, request, version]);

  function refresh() {
    setOpenTicket(null);
    setResult({ state: 'loading' });
    setVersion((current) => current + 1);
  }

  return (
    <section className="desk-records" aria-labelledby="records-title">
      <header className="records-header">
        <h2 id="records-title">{title}</h2>
        <button type="button" className="text-button" onClick={refresh} disabled={result.state === 'loading'}>
          刷新列表
        </button>
      </header>
      {result.state === 'loading' && <p role="status">正在读取…</p>}
      {result.state === 'error' && <p className="auth-alert" role="alert">{result.message}</p>}
      {result.state === 'ready' && ('devices' in result.data ? (
        result.data.devices.length ? (
          <ul className="record-list" aria-label={title}>
            {result.data.devices.map((device) => (
              <li key={device.device_id} className="record-item">
                <strong>{device.device_name}</strong>
                <span className="record-meta">{device.device_id}</span>
              </li>
            ))}
          </ul>
        ) : <p>{empty}</p>
      ) : (
        result.data.tickets.length ? (
          <ul className="record-list" aria-label={title}>
            {result.data.tickets.map((ticket) => (
              <li key={ticket.ticket_id} className="record-item">
                <div className="record-title">
                  <strong>{ticket.ticket_id}</strong>
                  <span className="ticket-status">{ticketStatuses[ticket.status] ?? ticket.status}</span>
                </div>
                <p className="record-meta">设备 {ticket.device_id}</p>
                <p className="record-description">{ticket.fault_description}</p>
                {(ticket.assignee_id || ticket.resolution || ticket.reject_reason) && (
                  <dl className="detail-fields">
                    {ticket.assignee_id && <div><dt>维修员</dt><dd>{ticket.assignee_id}</dd></div>}
                    {ticket.resolution && <div><dt>维修结果</dt><dd>{ticket.resolution}</dd></div>}
                    {ticket.reject_reason && <div><dt>退回原因</dt><dd>{ticket.reject_reason}</dd></div>}
                  </dl>
                )}
                <button
                  type="button"
                  className="text-button"
                  aria-expanded={openTicket === ticket.ticket_id}
                  onClick={() => setOpenTicket(openTicket === ticket.ticket_id ? null : ticket.ticket_id)}
                >
                  {openTicket === ticket.ticket_id ? '收起故障记录' : '查看故障记录'}
                </button>
                {openTicket === ticket.ticket_id && <TicketFaults ticketId={ticket.ticket_id} />}
              </li>
            ))}
          </ul>
        ) : <p>{empty}</p>
      ))}
    </section>
  );
}
