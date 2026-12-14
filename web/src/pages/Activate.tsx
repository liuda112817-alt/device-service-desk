import { useState } from 'react';
import type { FormEvent } from 'react';
import { Link } from 'react-router-dom';
import { ApiError, request } from '../api/client';

interface Activation {
  user_id: string;
  message: string;
}

export default function Activate() {
  const [code, setCode] = useState('');
  const [password, setPassword] = useState('');
  const [confirmation, setConfirmation] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [activation, setActivation] = useState<Activation | null>(null);

  async function activate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitting) return;

    const invitationToken = code.trim();
    if (!invitationToken || password !== confirmation) {
      setError(invitationToken ? '两次输入的密码需要一致。' : '请输入邀请码。');
      return;
    }

    setSubmitting(true);
    setError('');
    try {
      const result = await request<Activation>('/auth/activate', {
        method: 'POST',
        body: JSON.stringify({ invitation_token: invitationToken, password }),
      });
      setActivation(result);
      setCode('');
      setPassword('');
      setConfirmation('');
    } catch (failure) {
      setError(failure instanceof ApiError ? failure.detail : '暂时无法激活账号，请稍后重试。');
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="login-layout">
      <section className="login-panel" aria-labelledby="activate-title">
        <h1 id="activate-title">{activation ? activation.message : '激活账号'}</h1>
        {activation ? (
          <p className="auth-followup" role="status">
            员工编号 {activation.user_id}。请使用获邀时分配的登录账号和刚设置的密码登录。
          </p>
        ) : (
          <>
            {error && <p className="auth-alert" role="alert">{error}</p>}
            <form className="login-form" onSubmit={activate} aria-busy={submitting}>
              <div>
                <label htmlFor="invitation-code">邀请码</label>
                <input id="invitation-code" value={code} onChange={(e) => setCode(e.target.value)} maxLength={100} required />
              </div>
              <div>
                <label htmlFor="new-password">新密码</label>
                <input
                  id="new-password" type="password" autoComplete="new-password"
                  value={password} onChange={(e) => setPassword(e.target.value)} minLength={6} maxLength={100} required
                />
              </div>
              <div>
                <label htmlFor="confirm-password">确认密码</label>
                <input
                  id="confirm-password" type="password" autoComplete="new-password"
                  value={confirmation} onChange={(e) => setConfirmation(e.target.value)} minLength={6} maxLength={100} required
                />
              </div>
              <button type="submit" className="primary-button" disabled={submitting}>
                {submitting ? '正在激活…' : '激活账号'}
              </button>
            </form>
          </>
        )}
        <Link className="auth-link" to="/login">返回登录</Link>
      </section>
    </main>
  );
}
