import { useEffect, useState } from 'react';
import { ArrowRight, Layers3 } from 'lucide-react';

export default function Account({ request, children }) {
  const [account, setAccount] = useState();
  const [register, setRegister] = useState(false);
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);

  useEffect(() => {
    const clear = () => setAccount(null);
    window.addEventListener('folio:expired', clear);
    request('/auth/me').then(setAccount).catch(clear);
    return () => window.removeEventListener('folio:expired', clear);
  }, []);

  async function authenticate(event) {
    event.preventDefault();
    setPending(true);
    setError('');
    const fields = Object.fromEntries(new FormData(event.currentTarget));
    if (!fields.invitation) delete fields.invitation;
    try {
      setAccount(await request(register ? '/auth/register' : '/auth/login', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(fields),
      }));
      setRegister(false);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(false);
    }
  }

  if (account === undefined) return <div className="account">Loading Folio…</div>;
  if (account) return children(account, async () => {
    await request('/auth/logout', { method: 'POST' });
    setAccount(null);
  });

  return (
    <main className="account">
      <form onSubmit={authenticate}>
        <div className="brand"><span className="brand-icon"><Layers3 size={19} /></span><strong>Folio</strong></div>
        <h1>{register ? 'Create your account' : 'Sign in to Folio'}</h1>
        <label>Username<input name="username" required minLength={3} maxLength={64}
          pattern="[a-zA-Z0-9_.\-]{3,64}" autoComplete="username" /></label>
        <label>Password<input name="password" type="password" required minLength={12} maxLength={128}
          placeholder={register ? 'At least 12 characters' : ''} autoComplete={register ? 'new-password' : 'current-password'} /></label>
        {register && <label>Invitation code<input type="password" name="invitation" autoComplete="off" /></label>}
        {error && <p role="alert">{error}</p>}
        <button disabled={pending} type="submit">{pending ? 'Please wait…' : register ? 'Create account' : 'Sign in'}<ArrowRight size={16} /></button>
        <button disabled={pending} type="button" onClick={() => { setRegister(!register); setError(''); }}>
          {register ? 'Back to sign in' : 'Use an invitation'}
        </button>
      </form>
    </main>
  );
}
