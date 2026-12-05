// Mock-mode switches (persisted in localStorage) so every UI state can be inspected without a backend.
export interface MockSettings {
  model3d: 'not_trained' | 'active';
  cases: 'empty' | 'mock';
  evidence3d: 'null' | 'mock';
}

const KEY = 'sulcus.mock.settings';
const DEFAULTS: MockSettings = { model3d: 'not_trained', cases: 'mock', evidence3d: 'null' };

export function readMockSettings(): MockSettings {
  try {
    return { ...DEFAULTS, ...(JSON.parse(localStorage.getItem(KEY) ?? '{}') as Partial<MockSettings>) };
  } catch {
    return DEFAULTS;
  }
}

export function writeMockSettings(s: MockSettings): void {
  localStorage.setItem(KEY, JSON.stringify(s));
}
