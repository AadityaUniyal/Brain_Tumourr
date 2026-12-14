import { lazy } from 'react';
import { createBrowserRouter, RouterProvider, useRouteError, type RouteObject } from 'react-router';
import { AuthProvider } from './auth/AuthContext';
import { Layout } from './components/Layout';
import { ErrorBlock } from './components/Status';
import { MetaProvider } from './lib/MetaContext';
import Home from './pages/Home';

// Everything except Home is code-split; CaseViewer (Niivue, ~1 MB) only loads on /cases/:id.
const Slice = lazy(() => import('./pages/Slice'));
const Explorer = lazy(() => import('./pages/Explorer'));
const Cases = lazy(() => import('./pages/Cases'));
const CaseViewer = lazy(() => import('./pages/CaseViewer'));
const Evidence = lazy(() => import('./pages/Evidence'));
const Upload = lazy(() => import('./pages/Upload'));
const Admin = lazy(() => import('./pages/Admin'));
const NotFound = lazy(() => import('./pages/NotFound'));
const HistoryList = lazy(() => import('./pages/History').then((m) => ({ default: m.HistoryList })));
const HistoryDetail = lazy(() => import('./pages/History').then((m) => ({ default: m.HistoryDetail })));
const HistoryReport = lazy(() => import('./pages/History').then((m) => ({ default: m.HistoryReport })));
const Privacy = lazy(() => import('./pages/Privacy'));

/** Shown inside the layout when a page throws while rendering (e.g. an unexpected API response shape). */
function RouteError() {
  const error = useRouteError();
  return (
    <div className="page">
      <h1>Something went wrong on this page</h1>
      <ErrorBlock error={error} onRetry={() => window.location.reload()} />
    </div>
  );
}

export const routes: RouteObject[] = [
  {
    element: <Layout />,
    children: [
      {
        errorElement: <RouteError />,
        children: [
      { index: true, element: <Home /> },
      { path: 'slice', element: <Slice /> },
      { path: 'explorer', element: <Explorer /> },
      { path: 'cases', element: <Cases /> },
      { path: 'cases/:id', element: <CaseViewer /> },
      { path: 'evidence', element: <Evidence /> },
      { path: 'upload', element: <Upload /> },
      { path: 'admin', element: <Admin /> },
      { path: 'history', element: <HistoryList /> },
      { path: 'history/:id', element: <HistoryDetail /> },
      { path: 'history/:id/report', element: <HistoryReport /> },
      { path: 'privacy', element: <Privacy /> },
      { path: '*', element: <NotFound /> },
        ],
      },
    ],
  },
];

export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <MetaProvider>
      <AuthProvider>{children}</AuthProvider>
    </MetaProvider>
  );
}

const router = createBrowserRouter(routes);

export default function App() {
  return (
    <Providers>
      <RouterProvider router={router} />
    </Providers>
  );
}
