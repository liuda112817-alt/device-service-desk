import { useState } from 'react';
import type { FormEvent } from 'react';
import { Link } from 'react-router-dom';
import { ApiError } from '../api/client';
import { useAuth } from '../context/auth';

export default function Login({ notice }: { notice?: string }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const { login } = useAuth();

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (loading) return;
    setError('');
    setLoading(true);

    try {
      await login(username, password);
    } catch (error) {
      setError(error instanceof ApiError ? error.detail : '暂时无法登录，请确认服务可用后重试。');
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="login-layout">
      <section className="login-panel" aria-labelledby="login-title">
        <h1 id="login-title">设备服务台登录</h1>

        {(error || notice) && (
          <p className="auth-alert" role="alert">{error || notice}</p>
        )}

        <form onSubmit={handleSubmit} className="login-form" aria-busy={loading}>
          <div>
            <label htmlFor="username">账号</label>
            <input
              id="username"
              name="username"
              type="text"
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              maxLength={50}
              required
            />
          </div>
          <div>
            <label htmlFor="password">密码</label>
            <input
              id="password"
              name="password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              maxLength={100}
              required
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="primary-button"
          >
            {loading ? '登录中…' : '登录'}
          </button>
        </form>
        <Link className="auth-link" to="/activate">使用邀请码激活</Link>
      </section>
    </main>
  );
}
