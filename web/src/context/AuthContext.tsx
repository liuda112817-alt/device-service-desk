import { useCallback, useEffect, useState } from 'react';
import type { ReactNode } from 'react';
import { ApiError, request } from '../api/client';
import { AuthContext } from './auth';
import type { AuthState, UserInfo } from './auth';

const TOKEN_KEY = 'token';
const SESSION_EXPIRED = '登录已失效，请重新登录。';

type Identity = { user_id: string; role: string };

function deskUser({ user_id, role }: Identity): UserInfo {
  if (role !== 'employee' && role !== 'technician') {
    throw new ApiError(403, '该账号角色暂未开放网页工作台。');
  }
  return { user_id, role };
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<AuthState>(() => (
    sessionStorage.getItem(TOKEN_KEY) ? { status: 'checking' } : { status: 'signed_out' }
  ));

  const clearSession = useCallback((notice?: string) => {
    sessionStorage.removeItem(TOKEN_KEY);
    setState({ status: 'signed_out', notice });
  }, []);

  const authenticatedRequest = useCallback(<T,>(path: string, options?: RequestInit): Promise<T> => {
    const token = sessionStorage.getItem(TOKEN_KEY);
    const response = token
      ? request<T>(path, { ...options, token })
      : Promise.reject(new ApiError(401, SESSION_EXPIRED));
    return response.catch((error: unknown) => {
      if (
        error instanceof ApiError && error.status === 401 && !options?.signal?.aborted
        && sessionStorage.getItem(TOKEN_KEY) === token
      ) {
        clearSession(SESSION_EXPIRED);
      }
      throw error;
    });
  }, [clearSession]);

  const restore = useCallback((signal?: AbortSignal) => {
    const token = sessionStorage.getItem(TOKEN_KEY);
    if (!token) return;

    // 刷新时用 Token 重新确认身份和角色。已经退出或更换账号的请求结果作废。
    const isCurrentSession = () => !signal?.aborted && sessionStorage.getItem(TOKEN_KEY) === token;
    void authenticatedRequest<Identity>('/auth/me', { signal })
      .then(deskUser)
      .then((user) => {
        if (isCurrentSession()) setState({ status: 'signed_in', user });
      })
      .catch((error: unknown) => {
        if (!isCurrentSession()) return;
        if (error instanceof ApiError && error.status === 403) {
          clearSession(error.detail);
          return;
        }
        setState({ status: 'unavailable', message: '暂时无法验证登录，请确认服务可用后重试。' });
      });
  }, [authenticatedRequest, clearSession]);

  useEffect(() => {
    // 清掉旧版本保存的用户副本。登录身份以后都从 /auth/me 获取。
    sessionStorage.removeItem('user');
    const controller = new AbortController();
    void restore(controller.signal);
    return () => controller.abort();
  }, [restore]);

  async function login(username: string, password: string) {
    const { token } = await request<{ token: string }>('/auth/login', {
      method: 'POST',
      body: JSON.stringify({ username, password }),
    });
    // 用本次签发的 Token 获取角色，校验成功后再保存登录状态。
    const user = deskUser(await request<Identity>('/auth/me', { token }));
    sessionStorage.setItem(TOKEN_KEY, token);
    setState({ status: 'signed_in', user });
  }

  function retry() {
    if (!sessionStorage.getItem(TOKEN_KEY)) {
      clearSession(SESSION_EXPIRED);
      return;
    }
    setState({ status: 'checking' });
    void restore();
  }

  return (
    <AuthContext.Provider value={{ state, login, logout: () => clearSession(), retry, request: authenticatedRequest }}>
      {children}
    </AuthContext.Provider>
  );
}
