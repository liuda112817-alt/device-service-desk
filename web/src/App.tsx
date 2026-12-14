import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import { useAuth } from './context/auth';
import Login from './pages/Login';
import Activate from './pages/Activate';
import Desk from './pages/Desk';

function AppRoutes() {
  const { state, retry, logout } = useAuth();

  // 先完成 /auth/me 校验，再决定进入工作台还是返回登录页。
  if (state.status === 'checking') {
    return <main className="login-layout"><p role="status">正在验证登录状态…</p></main>;
  }

  if (state.status === 'unavailable') {
    return (
      <main className="login-layout">
        <section className="login-panel">
          <p role="alert">{state.message}</p>
          <div className="auth-actions">
            <button className="primary-button" type="button" onClick={retry}>重试</button>
            <button className="text-button" type="button" onClick={logout}>返回登录</button>
          </div>
        </section>
      </main>
    );
  }

  const signedIn = state.status === 'signed_in';
  return (
    <Routes>
      <Route path="/login" element={signedIn ? <Navigate to="/desk" replace /> : <Login notice={state.notice} />} />
      <Route path="/activate" element={signedIn ? <Navigate to="/desk" replace /> : <Activate />} />
      <Route path="/desk" element={signedIn ? <Desk key={state.user.user_id} user={state.user} /> : <Navigate to="/login" replace />} />
      <Route path="*" element={<Navigate to={signedIn ? '/desk' : '/login'} replace />} />
    </Routes>
  );
}

function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
