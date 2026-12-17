import { useState } from 'react';
import { login } from './api';

function Login({ onLoggedIn }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);

  const handleSubmit = async (event) => {
    event.preventDefault();
    setBusy(true);
    setMessage('');
    try {
      await login(username.trim(), password);
      setPassword('');
      onLoggedIn();
    } catch (error) {
      if (error.status === 400) {
        setMessage('Wrong username or password.');
      } else {
        setMessage('Could not reach the server. Check that Django is running.');
      }
    } finally {
      setBusy(false);
    }
  };

  const inputStyle = {
    display: 'block',
    width: '100%',
    margin: '6px 0 16px',
    padding: '12px',
    fontSize: '1rem',
    boxSizing: 'border-box',
  };

  return (
    <section className="section" aria-labelledby="login-title">
      <h2 id="login-title">Log in</h2>
      <form onSubmit={handleSubmit} style={{ maxWidth: '380px' }}>
        <label>
          Username
          <input
            type="text"
            value={username}
            onChange={(event) => setUsername(event.target.value)}
            autoComplete="username"
            required
            style={inputStyle}
          />
        </label>
        <label>
          Password
          <input
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete="current-password"
            required
            style={inputStyle}
          />
        </label>
        <button type="submit" className="btn-lime" disabled={busy}>
          {busy ? 'Logging in...' : 'Log in'}
        </button>
      </form>
      {message && (
        <p className="state-line" role="alert">
          {message}
        </p>
      )}
    </section>
  );
}

export default Login;