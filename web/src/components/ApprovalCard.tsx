export interface ApprovalData {
  interrupt_id: string;
  operation_type: 'create' | 'append' | 'claim_ticket' | 'resolve_ticket' | 'accept_ticket' | 'reject_ticket';
  device_id?: string | null;
  ticket_id?: string | null;
  fault_description?: string | null;
  resolution?: string | null;
  reject_reason?: string | null;
  ticket?: {
    device_id?: string;
    fault_description?: string;
    resolution?: string;
    reject_reason?: string;
  } | null;
}

interface Props {
  data: ApprovalData;
  disabled: boolean;
  isSubmitting: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

const titles: Record<ApprovalData['operation_type'], string> = {
  create: '新建报修',
  append: '补充故障',
  claim_ticket: '接单',
  resolve_ticket: '提交维修结果',
  accept_ticket: '验收通过',
  reject_ticket: '验收退回',
};

export default function ApprovalCard({ data, disabled, isSubmitting, onConfirm, onCancel }: Props) {
  const title = titles[data.operation_type];
  const ticket = data.ticket;
  const isAcceptance = data.operation_type === 'accept_ticket' || data.operation_type === 'reject_ticket';
  // 顶层字段是本次提交，ticket 是当前工单摘要，维修和退回内容分别标明用途。
  const fields = [
    ['工单编号', data.ticket_id],
    ['设备编号', data.device_id ?? ticket?.device_id],
    ['原故障描述', ticket?.fault_description],
    [data.operation_type === 'append' ? '新增故障描述' : '故障描述', data.fault_description],
    ['待验收的维修结果', isAcceptance ? ticket?.resolution : null],
    ['上次退回原因', data.operation_type === 'resolve_ticket' ? ticket?.reject_reason : null],
    ['本次维修结果', data.resolution],
    ['本次退回原因', data.reject_reason],
  ];

  return (
    <section className="approval-card" aria-labelledby="approval-title" aria-busy={isSubmitting}>
      <h3 id="approval-title">{title}待确认</h3>
      <dl className="detail-fields">
        {fields.map(([label, value]) => value && (
          <div key={label}>
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
      <div className="card-actions">
        <button type="button" className="secondary-button" onClick={onCancel} disabled={disabled}>
          取消
        </button>
        <button type="button" className="primary-button" onClick={onConfirm} disabled={disabled}>
          {isSubmitting ? '正在处理…' : '确认'}
        </button>
      </div>
    </section>
  );
}
