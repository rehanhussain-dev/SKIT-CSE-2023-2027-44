import { useEffect, useState } from 'react';
import { fetchResult } from './api';
import AdvisoryCard from './AdvisoryCard';
import ErrorBoundary from './ErrorBoundary';
import HeatmapMap from './HeatmapMap';

// Plain words for farmers. The Hindi switch will replace this map later.
const ZONE_NAMES = {
  high: 'Best part',
  medium: 'Middle part',
  low: 'Weakest part',
};

function Result({ plot, onBack }) {
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState('loading');
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;

    fetchResult(plot.id)
      .then((data) => {
        if (cancelled) return;
        setResult(data);
        setStatus('ready');
      })
      .catch(() => {
        if (!cancelled) setStatus('error');
      });

    return () => {
      cancelled = true;
    };
  }, [plot.id, attempt]);

  const retry = () => {
    setStatus('loading');
    setAttempt((value) => value + 1);
  };

  const stress = result?.stress_breakdown;
  const biggerStress =
    stress && stress.heat_percent >= stress.salinity_percent ? 'Heat' : 'Salty soil';
  const zones = Array.isArray(result?.zones) ? result.zones : null;
  const boundary = plot.geometry || plot.boundary;

  return (
    <section className="section" aria-labelledby="result-title">
      <div className="section-head">
        <h2 id="result-title">Result for {plot.plot_code}</h2>
        <button type="button" className="btn-secondary" onClick={onBack}>
          Back to my fields
        </button>
      </div>

      {status === 'loading' && (
        <p className="state-line" role="status">
          Working out your result...
        </p>
      )}

      {status === 'error' && (
        <div className="state-box" role="alert">
          <p>The server did not answer. Check that Django is running, then try again.</p>
          <button type="button" className="btn-secondary" onClick={retry}>
            Try again
          </button>
        </div>
      )}

      {status === 'ready' && result && (
        <>
          {result.heatmap && (
            <ErrorBoundary
              key={result.heatmap.image_url}
              message="The map could not be shown. Your numbers are below."
            >
              <HeatmapMap
                heatmap={result.heatmap}
                boundary={boundary}
                zoneNames={ZONE_NAMES}
              />
            </ErrorBoundary>
          )}

          <div className="bento">
            <div className="bento-card bento-main" style={{ '--i': 0 }}>
              <p className="bento-label">Expected yield</p>
              <p className="bento-value">{result.yield_tons} t</p>
              <p className="bento-sub">
                {result.mean_yield_tons_per_hectare} tons per hectare
              </p>
            </div>

            <div className="bento-card" style={{ '--i': 1 }}>
              <p className="bento-label">Field area</p>
              <p className="bento-value">{result.area_hectares} ha</p>
            </div>

            {stress && (
              <div className="bento-card" style={{ '--i': 2 }}>
                <p className="bento-label">Bigger problem</p>
                <p className="bento-value">{biggerStress}</p>
                <div className="stress-bar" aria-hidden="true">
                  <span
                    className="stress-heat"
                    style={{ width: `${stress.heat_percent}%` }}
                  />
                  <span
                    className="stress-salt"
                    style={{ width: `${stress.salinity_percent}%` }}
                  />
                </div>
                <p className="bento-sub">
                  Heat {stress.heat_percent}% &middot; Salty soil{' '}
                  {stress.salinity_percent}%
                </p>
              </div>
            )}

            {zones && (
              <div className="bento-card bento-wide" style={{ '--i': 3 }}>
                <p className="bento-label">Parts of your field</p>
                {zones.length === 0 ? (
                  <p className="bento-sub">
                    This field is too small to split into parts.
                  </p>
                ) : (
                  <ul className="zone-list">
                    {zones.map((zone) => (
                      <li key={zone.zone_id}>
                        <span>
                          {ZONE_NAMES[zone.label] || zone.label} (
                          {zone.area_hectares} ha)
                        </span>
                        <strong>{zone.yield_tons_per_hectare} t/ha</strong>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            <ErrorBoundary message="The advice could not be shown.">
              <AdvisoryCard keys={result.advisory_keys} />
            </ErrorBoundary>
          </div>
        </>
      )}
    </section>
  );
}

export default Result;