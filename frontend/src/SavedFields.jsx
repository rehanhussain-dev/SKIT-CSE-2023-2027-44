import { useEffect, useState } from 'react';
import { fetchPlots } from './api';

const OUTLINE_WIDTH = 160;
const OUTLINE_HEIGHT = 120;
const OUTLINE_PADDING = 14;

// Turns a GeoJSON polygon into SVG points that keep the real shape of the field
function outlinePoints(geometry) {
  const ring = geometry?.coordinates?.[0];
  if (!ring || ring.length < 3) return '';

  const lngs = ring.map((p) => p[0]);
  const lats = ring.map((p) => p[1]);
  const minLng = Math.min(...lngs);
  const maxLat = Math.max(...lats);
  const minLat = Math.min(...lats);

  // A degree of longitude is shorter than a degree of latitude, so squeeze it
  const lngScale = Math.cos((((minLat + maxLat) / 2) * Math.PI) / 180);
  const width = (Math.max(...lngs) - minLng) * lngScale || 1e-9;
  const height = maxLat - minLat || 1e-9;

  const scale = Math.min(
    (OUTLINE_WIDTH - 2 * OUTLINE_PADDING) / width,
    (OUTLINE_HEIGHT - 2 * OUTLINE_PADDING) / height
  );
  const offsetX = (OUTLINE_WIDTH - width * scale) / 2;
  const offsetY = (OUTLINE_HEIGHT - height * scale) / 2;

  return ring
    .map(([lng, lat]) => {
      const x = offsetX + (lng - minLng) * lngScale * scale;
      const y = offsetY + (maxLat - lat) * scale;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

function formatDate(value) {
  if (!value) return '';
  return new Date(value).toLocaleDateString('en-IN', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
  });
}

function PlotCard({ plot, onOpen }) {
  const points = outlinePoints(plot.geometry || plot.boundary);
  const area =
    typeof plot.area_hectares === 'number' ? plot.area_hectares.toFixed(2) : '?';
  const place = [plot.village, plot.district].filter(Boolean).join(', ');

  return (
    <article className="plot-card">
      <svg
        className="plot-outline"
        viewBox={`0 0 ${OUTLINE_WIDTH} ${OUTLINE_HEIGHT}`}
        aria-hidden="true"
      >
        <rect
          className="plot-outline-bg"
          width={OUTLINE_WIDTH}
          height={OUTLINE_HEIGHT}
        />
        {points && <polygon className="plot-outline-shape" points={points} />}
      </svg>
      <div className="plot-info">
        <h3 className="plot-code">{plot.plot_code}</h3>
        {place && <p className="plot-place">{place}</p>}
        <p className="plot-area">
          <strong>{area}</strong> hectares
        </p>
        <p className="plot-date">Saved on {formatDate(plot.created_at)}</p>
        <button
          type="button"
          className="btn-primary"
          onClick={() => onOpen(plot)}
        >
          See result
        </button>
      </div>
    </article>
  );
}

function SavedFields({ onDraw, onOpen }) {
  const [plots, setPlots] = useState([]);
  const [status, setStatus] = useState('loading');
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;

    fetchPlots()
      .then((data) => {
        if (cancelled) return;
        setPlots(Array.isArray(data) ? data : data.results ?? []);
        setStatus('ready');
      })
      .catch(() => {
        if (!cancelled) setStatus('error');
      });

    return () => {
      cancelled = true;
    };
  }, [attempt]);

  const retry = () => {
    setStatus('loading');
    setAttempt((value) => value + 1);
  };

  return (
    <section className="section" aria-labelledby="fields-title">
      <div className="section-head">
        <h2 id="fields-title">My saved fields</h2>
        {status === 'ready' && plots.length > 0 && (
          <span className="count-tag">{plots.length} saved</span>
        )}
      </div>

      {status === 'loading' && (
        <p className="state-line" role="status">
          Loading your fields...
        </p>
      )}

      {status === 'error' && (
        <div className="state-box" role="alert">
          <p>
            The server did not answer. Check that Django is running, then try
            again.
          </p>
          <button type="button" className="btn-secondary" onClick={retry}>
            Try again
          </button>
        </div>
      )}

      {status === 'ready' && plots.length === 0 && (
        <div className="state-box">
          <p>You have not saved any field yet. Draw your first field on the map.</p>
          <button type="button" className="btn-primary" onClick={onDraw}>
            Draw my field
          </button>
        </div>
      )}

      {status === 'ready' && plots.length > 0 && (
        <div className="plot-grid">
          {plots.map((plot) => (
            <PlotCard key={plot.id} plot={plot} onOpen={onOpen} />
          ))}
        </div>
      )}
    </section>
  );
}

export default SavedFields;