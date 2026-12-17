import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import { fetchHeatmapImage } from './api';

// Small read-only map: field outline plus the yield heatmap picture on top
function HeatmapMap({ heatmap, boundary, zoneNames }) {
  const containerRef = useRef(null);
  const [imageFailed, setImageFailed] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let imageUrl = null;

    // Leaflet wants [[south, west], [north, east]], which is what the API sends
    const bounds = heatmap.bounds;

    const map = L.map(containerRef.current, {
      // Keep page scrolling smooth on phones and laptops
      scrollWheelZoom: false,
    });

    // The view must be set first, otherwise layers are not drawn yet
    map.fitBounds(bounds);

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
    }).addTo(map);

    if (boundary) {
      L.geoJSON(boundary, {
        style: { color: '#ffffff', weight: 3, fill: false },
      }).addTo(map);
    }

    // The picture is protected, so it is downloaded with the login token first
    fetchHeatmapImage(heatmap.image_url)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url);
          return;
        }
        imageUrl = url;
        const overlay = L.imageOverlay(url, bounds, { opacity: 1 }).addTo(map);

        // Show crisp squares instead of a blurry picture when zoomed in
        const overlayElement = overlay.getElement();
        if (overlayElement) {
          overlayElement.style.imageRendering = 'pixelated';
        }
        setImageFailed(false);
      })
      .catch(() => {
        if (!cancelled) setImageFailed(true);
      });

    return () => {
      cancelled = true;
      map.remove();
      if (imageUrl) URL.revokeObjectURL(imageUrl);
    };
  }, [heatmap, boundary]);

  const legend = heatmap.legend || {};

  return (
    <div className="bento-card" style={{ marginBottom: '16px' }}>
      <p className="bento-label">Your field on the map</p>
      <div
        ref={containerRef}
        role="img"
        aria-label="Map of your field coloured by yield"
        style={{
          height: '320px',
          width: '100%',
          borderRadius: '16px',
          overflow: 'hidden',
        }}
      />
      {imageFailed && (
        <p className="bento-sub" role="alert">
          The coloured picture could not be loaded. Your numbers are below.
        </p>
      )}
      <ul
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: '16px',
          listStyle: 'none',
          margin: '12px 0 0',
          padding: 0,
        }}
      >
        {['high', 'medium', 'low'].map((label) =>
          legend[label] ? (
            <li
              key={label}
              style={{ display: 'flex', alignItems: 'center', gap: '8px' }}
            >
              <span
                aria-hidden="true"
                style={{
                  width: '18px',
                  height: '18px',
                  borderRadius: '4px',
                  background: legend[label],
                }}
              />
              {zoneNames[label] || label}
            </li>
          ) : null
        )}
      </ul>
    </div>
  );
}

export default HeatmapMap;