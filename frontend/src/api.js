const API_URL = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api';
async function getJson(path) {
  const response = await fetch(`${API_URL}${path}`);
  if (!response.ok) {
    throw new Error(`Server answered ${response.status}`);
  }
  return response.json();
}

export function fetchPlots() {
  return getJson('/v1/cadastral/plots/');
}

export function fetchResult(plotId) {
  return getJson(`/v1/cadastral/plots/${plotId}/result/`);
}