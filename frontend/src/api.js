const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api';
const TOKEN_KEY = 'vhr_token';

// App.jsx sets this, so any 401 from the server logs the user out on screen too
let onUnauthorized = () => {};

export function setUnauthorizedHandler(handler) {
  onUnauthorized = handler;
}

export function getToken() {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

function saveToken(token) {
  try {
    localStorage.setItem(TOKEN_KEY, token);
  } catch {
    // Storage can be blocked; login then lasts only until the page reloads
  }
}

function clearToken() {
  try {
    localStorage.removeItem(TOKEN_KEY);
  } catch {
    // Nothing to remove if storage is blocked
  }
}

export function isLoggedIn() {
  return Boolean(getToken());
}

// One place for every call to the server, so the token header is never forgotten
async function request(path, options = {}) {
  const token = getToken();
  const headers = { ...(options.headers || {}) };
  if (token) headers.Authorization = `Token ${token}`;

  const response = await fetch(`${API_URL}${path}`, { ...options, headers });

  if (response.status === 401 && token) {
    // The saved token is no longer valid, so forget it
    clearToken();
    onUnauthorized();
  }
  if (!response.ok) {
    const error = new Error(`Server answered ${response.status}`);
    error.status = response.status;
    throw error;
  }
  return response;
}

export async function login(username, password) {
  const response = await fetch(`${API_URL}/auth/token/`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  });
  if (!response.ok) {
    const error = new Error(`Login answered ${response.status}`);
    error.status = response.status;
    throw error;
  }
  const data = await response.json();
  saveToken(data.token);
}

// Deletes the token on the server, then on this device
export async function logout() {
  try {
    await request('/auth/logout/', { method: 'POST' });
  } catch {
    // Even if the server cannot be reached, this device must forget the token
  }
  clearToken();
}

export async function fetchMe() {
  const response = await request('/auth/me/');
  return response.json();
}

export async function fetchPlots() {
  const response = await request('/v1/cadastral/plots/');
  return response.json();
}

export async function fetchResult(plotId) {
  const response = await request(`/v1/cadastral/plots/${plotId}/result/`);
  return response.json();
}

// Saves one polygon as the logged-in farmer's plot
export async function savePlot(boundary, plotCode) {
  const body = { boundary };
  if (plotCode) body.plot_code = plotCode;

  const response = await request('/v1/cadastral/plots/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  return response.json();
}

// The heatmap picture is protected too, and an <img> tag cannot send a token,
// so we download it with the token and give the map a local link to it
export async function fetchHeatmapImage(url) {
  const token = getToken();
  const response = await fetch(url, {
    headers: token ? { Authorization: `Token ${token}` } : {},
  });
  if (!response.ok) {
    throw new Error(`Heatmap answered ${response.status}`);
  }
  return URL.createObjectURL(await response.blob());
}