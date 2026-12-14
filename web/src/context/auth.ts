import { createContext, useContext } from 'react';

export interface UserInfo {
  user_id: string;
  role: 'employee' | 'technician';
}

export type AuthState =
  | { status: 'checking' }
  | { status: 'signed_out'; notice?: string }
  | { status: 'signed_in'; user: UserInfo }
  | { status: 'unavailable'; message: string };

interface AuthContextValue {
  state: AuthState;
  login: (username: string, password: string) => Promise<void>;
  logout: () => void;
  retry: () => void;
  request: <T>(path: string, options?: RequestInit) => Promise<T>;
}

export const AuthContext = createContext<AuthContextValue | null>(null);

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) throw new Error('useAuth must be used within AuthProvider');
  return context;
}
