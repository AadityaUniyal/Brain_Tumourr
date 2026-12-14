import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import { registerServiceWorker } from './lib/pwa';
import './styles/tokens.css';
import './styles/app.css';
import './styles/home.css';
import './styles/sequence.css';
import './styles/product.css';

async function start() {
  // Mock mode: install the fetch shim before anything renders (and fetches). Tree-shaken from normal builds.
  if (import.meta.env.VITE_MOCK === '1') {
    const { installMockFetch } = await import('./mock/install');
    installMockFetch();
  }
  const root = document.getElementById('root');
  if (!root) throw new Error('#root missing');
  createRoot(root).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}

void start();
registerServiceWorker();
