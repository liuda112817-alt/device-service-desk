import { useState } from 'react';
import { useAuth } from '../context/auth';
import type { UserInfo } from '../context/auth';
import AgentChat from '../components/AgentChat';
import DeskRecords from '../components/DeskRecords';
import type { RecordsView } from '../components/DeskRecords';

type View = 'chat' | 'policy' | RecordsView;

const entriesByRole: Record<UserInfo['role'], { view: View; label: string }[]> = {
  employee: [
    { view: 'chat', label: '服务台对话' },
    { view: 'devices', label: '我的设备' },
    { view: 'myTickets', label: '我的报修' },
    { view: 'policy', label: '政策问答' },
  ],
  technician: [
    { view: 'chat', label: '服务台对话' },
    { view: 'queue', label: '待接单池' },
    { view: 'assigned', label: '我的待处理工单' },
  ],
};

export default function Desk({ user }: { user: UserInfo }) {
  const { logout } = useAuth();
  const [view, setView] = useState<View>('chat');
  const isEmployee = user.role === 'employee';
  const isChat = view === 'chat' || view === 'policy';

  return (
    <div className="desk-layout">
      {/* 顶部导航 */}
      <header className="desk-header">
        <div className="desk-header-inner">
          <h1>{isEmployee ? '员工工作台' : '维修员工作台'}</h1>
          <div className="desk-account">
            <span>{user.user_id}（{isEmployee ? '员工' : '维修员'}）</span>
            <button type="button" className="text-button" onClick={logout}>退出登录</button>
          </div>
        </div>
      </header>

      {/* 主体区域 */}
      <main className="desk-content">
        {/* 左侧侧边栏：列表入口 */}
        <nav className="desk-sidebar" aria-labelledby="desk-entries">
          <h2 id="desk-entries">工作台入口</h2>
          <ul>
            {entriesByRole[user.role].map((entry) => (
              <li key={entry.view}>
                <button
                  type="button"
                  className="desk-link"
                  aria-current={view === entry.view ? 'true' : undefined}
                  onClick={() => setView(entry.view)}
                >
                  {entry.label}
                </button>
              </li>
            ))}
          </ul>
        </nav>

        {/* 浏览名单和工单时保留当前对话，回到对话后可继续填写或确认。 */}
        <div className="desk-workspace">
          <div hidden={!isChat}>
            <AgentChat key={user.user_id} policyMode={view === 'policy'} />
          </div>
          {!isChat && <DeskRecords key={view} view={view} />}
        </div>
      </main>
    </div>
  );
}
