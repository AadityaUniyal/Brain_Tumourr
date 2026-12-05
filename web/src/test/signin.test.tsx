import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import { meta } from './fixtures';
import { renderRoute, stubFetch } from './utils';

async function openDialog() {
  const user = userEvent.setup();
  renderRoute('/');
  await user.click(await screen.findByRole('button', { name: 'Sign in' }));
  const dialog = await screen.findByRole('dialog', { hidden: true });
  return { user, dialog };
}

describe('sign-in flow', () => {
  it('signs in as attending, shows the role, keeps the token in sessionStorage, and signs out', async () => {
    const fetchMock = stubFetch((url, init) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/auth/session' && init?.method === 'POST')
        return { status: 200, body: { session_token: 'tok-att', role: 'attending', name: 'Dr Rao', expires_in_seconds: 28800 } };
      return undefined;
    });
    const { user, dialog } = await openDialog();
    const name = within(dialog).getByLabelText('Name') as HTMLInputElement;
    const code = within(dialog).getByLabelText('Access code') as HTMLInputElement;
    expect(name.value).toBe(''); // never prefilled
    expect(code.value).toBe('');
    expect(code.type).toBe('password');
    await user.type(name, 'Dr Rao');
    await user.type(code, 'secret-code');
    await user.click(within(dialog).getByRole('button', { name: /sign in as attending/i, hidden: true }));

    await waitFor(() => expect(screen.getByText('attending')).toBeInTheDocument());
    expect(screen.getByText(/Dr Rao/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Audit' })).toBeInTheDocument();
    expect(JSON.parse(sessionStorage.getItem('sulcus.session') ?? '{}').token).toBe('tok-att');
    expect(localStorage.getItem('sulcus.session')).toBeNull();
    const call = fetchMock.mock.calls.find(([u]) => String(u).includes('/auth/session'));
    expect(JSON.parse(String((call?.[1] as RequestInit).body))).toEqual({ is_guest: false, name: 'Dr Rao', access_code: 'secret-code' });

    await user.click(screen.getByRole('button', { name: 'Sign out' }));
    expect(sessionStorage.getItem('sulcus.session')).toBeNull();
    expect(screen.getByRole('button', { name: 'Sign in' })).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'Audit' })).toBeNull();
  });

  it.each([
    [401, 'Name or access code not accepted.', /not accepted/i],
    [403, 'Attending sign-in disabled', /disabled/i],
    [429, 'Too many attempts.', /wait a minute/i],
  ])('shows a message for HTTP %i and stores nothing', async (status, detail, expected) => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/auth/session') return { status, body: { detail } };
      return undefined;
    });
    const { user, dialog } = await openDialog();
    await user.type(within(dialog).getByLabelText('Name'), 'X');
    await user.type(within(dialog).getByLabelText('Access code'), 'wrong');
    await user.click(within(dialog).getByRole('button', { name: /sign in as attending/i, hidden: true }));
    expect(await within(dialog).findByRole('alert', { hidden: true })).toHaveTextContent(expected);
    expect(sessionStorage.getItem('sulcus.session')).toBeNull();
  });

  it('guest sign-in gives a read-only viewer session', async () => {
    stubFetch((url) => {
      if (url.pathname === '/api/v2/meta') return { status: 200, body: meta };
      if (url.pathname === '/api/v2/auth/session')
        return { status: 200, body: { session_token: 'g', role: 'viewer', name: 'Guest', expires_in_seconds: 28800 } };
      return undefined;
    });
    const { user, dialog } = await openDialog();
    await user.click(within(dialog).getByRole('button', { name: /continue as guest/i, hidden: true }));
    await waitFor(() => expect(screen.getByText('viewer')).toBeInTheDocument());
    expect(screen.queryByRole('link', { name: 'Audit' })).toBeNull();
  });
});
