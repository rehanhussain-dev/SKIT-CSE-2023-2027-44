import { useEffect, useRef, useState } from 'react';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import 'leaflet-draw/dist/leaflet.draw.css';
import 'leaflet-draw';
import { fetchPlots, isLoggedIn, savePlot } from './api';

// Loads the logged-in farmer's saved plots and draws them on the map (read-only layer)
async function loadSavedFields(map, savedLayer) {
  // Plots are private, so there is nothing to load before login
  if (!isLoggedIn()) return;

  try {
    const plots = await fetchPlots();
    savedLayer.clearLayers();

    plots.forEach((plot) => {
      const geometry = plot.geometry || plot.boundary;
      if (!geometry) return;

      const layer = L.geoJSON(geometry, {
        style: { color: '#2e7d32', weight: 2, fillOpacity: 0.25 },
      });

      // textContent keeps the popup safe even if a plot code contains HTML characters
      const popup = document.createElement('div');
      popup.textContent = `${plot.plot_code} - ${plot.area_hectares ?? '?'} ha`;
      layer.bindPopup(popup);

      savedLayer.addLayer(layer);
    });

    if (savedLayer.getLayers().length > 0) {
      map.fitBounds(savedLayer.getBounds());
    }
  } catch (err) {
    console.log('Could not load saved fields:', err);
  }
}

function FieldMap() {
  const mapContainerRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const drawnItemsRef = useRef(null);
  const locationLayerRef = useRef(null);
  const [coordInput, setCoordInput] = useState('');
  const [error, setError] = useState('');
  const [fieldCount, setFieldCount] = useState(0);
  const [fields, setFields] = useState([]);
  const [panelOpen, setPanelOpen] = useState(false);
  const [plotCode, setPlotCode] = useState('');
  const [saveStatus, setSaveStatus] = useState('');
  const [saving, setSaving] = useState(false);
  const [locationStatus, setLocationStatus] = useState('');
  const [locating, setLocating] = useState(false);

  // Reads every polygon on the map (drawn + manual) and keeps state in sync
  const syncFields = () => {
    const features = drawnItemsRef.current.toGeoJSON().features;
    setFields(features);
    setFieldCount(features.length);
  };

  useEffect(() => {
    if (mapInstanceRef.current) return;

    const map = L.map(mapContainerRef.current).setView([26.9124, 75.7873], 8);

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
    }).addTo(map);

    const drawnItems = new L.FeatureGroup();
    map.addLayer(drawnItems);
    // Separate layer for plots that are already saved (not editable, never re-saved)
    const savedLayer = new L.FeatureGroup();
    map.addLayer(savedLayer);
    // Dev only: shows the farmer's saved plots for testing
    if (import.meta.env.DEV) {
      loadSavedFields(map, savedLayer);
    }
    drawnItemsRef.current = drawnItems;

    const drawControl = new L.Control.Draw({
      draw: {
        polygon: true,
        polyline: false,
        rectangle: false,
        circle: false,
        marker: false,
        circlemarker: false,
      },
      edit: {
        featureGroup: drawnItems,
      },
    });
    map.addControl(drawControl);

    map.on(L.Draw.Event.CREATED, (event) => {
      const layer = event.layer;
      drawnItems.addLayer(layer);
      syncFields();
      console.log('Field boundary drawn:', layer.toGeoJSON());
    });

    map.on(L.Draw.Event.EDITED, (event) => {
      event.layers.eachLayer((layer) => {
        console.log('Field boundary edited:', layer.toGeoJSON());
      });
      syncFields();
    });

    map.on(L.Draw.Event.DELETED, () => {
      syncFields();
      console.log('Field(s) deleted. Remaining:', drawnItems.getLayers().length);
    });

    mapInstanceRef.current = map;

    return () => {
      map.remove();
      mapInstanceRef.current = null;
    };
  }, []);

  // Moves the map to where the farmer is standing. It does not draw the field boundary
  const handleUseLocation = () => {
    if (!('geolocation' in navigator)) {
      setLocationStatus('This browser cannot find your location.');
      return;
    }

    setLocating(true);
    setLocationStatus('Finding your location...');

    navigator.geolocation.getCurrentPosition(
      (position) => {
        const { latitude, longitude, accuracy } = position.coords;
        const map = mapInstanceRef.current;
        setLocating(false);
        if (!map) return;

        // Replace the earlier marker if the button is pressed again
        if (locationLayerRef.current) locationLayerRef.current.remove();

        const here = L.featureGroup([
          L.circle([latitude, longitude], {
            radius: accuracy,
            color: '#2c7fb8',
            weight: 1,
            fillOpacity: 0.1,
          }),
          L.circleMarker([latitude, longitude], {
            radius: 7,
            color: '#ffffff',
            weight: 2,
            fillColor: '#2c7fb8',
            fillOpacity: 1,
          }),
        ]).addTo(map);
        locationLayerRef.current = here;

        map.fitBounds(here.getBounds(), { maxZoom: 17 });
        setLocationStatus(
          `You are here (about ${Math.round(accuracy)} m accurate). Now draw your field boundary.`
        );
      },
      (problem) => {
        setLocating(false);
        if (problem.code === 1) {
          setLocationStatus(
            'Location is blocked. Allow it in your browser, or find your village on the map.'
          );
        } else if (problem.code === 3) {
          setLocationStatus('Finding your location took too long. Please try again.');
        } else {
          setLocationStatus('Your location is not available right now.');
        }
      },
      { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 }
    );
  };

  const handleLoadCoordinates = () => {
    setError('');
    try {
      const parsed = JSON.parse(coordInput);

      if (!Array.isArray(parsed) || parsed.length < 3) {
        setError('At least 3 coordinate pairs are required.');
        return;
      }

      const polygon = L.polygon(parsed, { color: 'red' });
      drawnItemsRef.current.addLayer(polygon);
      mapInstanceRef.current.fitBounds(polygon.getBounds());
      syncFields();

      console.log('Manual field loaded:', polygon.toGeoJSON());
      setCoordInput('');
    } catch (err) {
      setError('Invalid format. Example: [[26.92,75.79],[26.921,75.792],[26.919,75.793]]');
    }
  };

  const handleClearAll = () => {
    if (fieldCount === 0) return;
    const confirmClear = window.confirm('Are you sure you want to clear all fields?');
    if (confirmClear) {
      drawnItemsRef.current.clearLayers();
      syncFields();
      setSaveStatus('');
    }
  };

  // Sends every polygon on the map to the API (one POST per polygon).
  // The server makes the logged-in farmer the owner of each saved plot
  const handleSave = async () => {
    if (fields.length === 0) {
      setSaveStatus('Draw a polygon first.');
      return;
    }
    if (!isLoggedIn()) {
      setSaveStatus('Please log in first, then save your field.');
      return;
    }

    setSaving(true);
    setSaveStatus('Saving...');
    let savedCount = 0;

    for (const feature of fields) {
      // plot_code is optional and must be unique, so it is sent only for a single polygon
      const code = fields.length === 1 ? plotCode.trim() : '';

      try {
        await savePlot(feature.geometry, code);
        savedCount += 1;
      } catch (err) {
        if (err.status === 401) {
          setSaveStatus('Your login has ended. Please log in again.');
        } else if (err.status === 400) {
          setSaveStatus(
            'The server did not accept this field. Check that its edges do not cross, and that the plot code is not already used.'
          );
        } else {
          setSaveStatus('Could not reach the server. Is Django running?');
        }
        setSaving(false);
        return;
      }
    }

    setSaveStatus(`Saved ${savedCount} field(s). You can see them in My fields.`);
    setSaving(false);
  };

  return (
    <div style={{ position: 'relative', height: '100vh', width: '100%' }}>
      <button
        onClick={() => setPanelOpen(!panelOpen)}
        style={{
          position: 'absolute',
          top: '10px',
          left: '50px',
          zIndex: 1001,
          padding: '8px 12px',
          borderRadius: '6px',
          border: 'none',
          background: '#2c7fb8',
          color: 'white',
          fontWeight: 'bold',
          cursor: 'pointer',
          boxShadow: '0 1px 5px rgba(0,0,0,0.4)',
        }}
      >
        {panelOpen ? '\u2715 Close' : '\u2630 Field Tools'}
      </button>

      <div
        style={{
          position: 'absolute',
          top: '10px',
          right: '10px',
          zIndex: 1001,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'flex-end',
          gap: '6px',
          maxWidth: '280px',
        }}
      >
        <button
          onClick={handleUseLocation}
          disabled={locating}
          style={{
            padding: '10px 16px',
            borderRadius: '999px',
            border: '2px solid #0f3b27',
            background: '#c8f560',
            color: '#06190f',
            fontWeight: 'bold',
            cursor: locating ? 'wait' : 'pointer',
            boxShadow: '0 1px 5px rgba(0,0,0,0.4)',
          }}
        >
          {locating ? 'Finding...' : 'Use my location'}
        </button>
        {locationStatus && (
          <p
            role="status"
            style={{
              margin: 0,
              padding: '8px 10px',
              borderRadius: '8px',
              background: 'white',
              fontSize: '12px',
              boxShadow: '0 1px 5px rgba(0,0,0,0.4)',
            }}
          >
            {locationStatus}
          </p>
        )}
      </div>

      {panelOpen && (
        <div
          style={{
            position: 'absolute',
            top: '55px',
            left: '50px',
            zIndex: 1000,
            background: 'white',
            padding: '12px',
            borderRadius: '6px',
            boxShadow: '0 1px 5px rgba(0,0,0,0.4)',
            width: '320px',
          }}
        >
          <p style={{ margin: '0 0 6px 0', fontWeight: 'bold', fontSize: '13px' }}>
            Option A: Draw on map
          </p>
          <p style={{ margin: '0 0 10px 0', fontSize: '12px', color: '#555' }}>
            Use the polygon tool to draw a field boundary directly.
          </p>

          <hr style={{ margin: '10px 0' }} />

          <p style={{ margin: '0 0 6px 0', fontWeight: 'bold', fontSize: '13px' }}>
            Option B: Load known coordinates
          </p>
          <textarea
            value={coordInput}
            onChange={(e) => setCoordInput(e.target.value)}
            placeholder="[[26.92,75.79],[26.921,75.792],[26.919,75.793]]"
            rows={3}
            style={{ width: '100%', fontSize: '12px', boxSizing: 'border-box' }}
          />
          <button onClick={handleLoadCoordinates} style={{ marginTop: '6px', width: '100%' }}>
            Load Field Coordinates
          </button>
          {error && <p style={{ color: 'red', fontSize: '12px', marginTop: '4px' }}>{error}</p>}

          <hr style={{ margin: '10px 0' }} />

          <p style={{ margin: '0 0 6px 0', fontSize: '12px' }}>
            Fields on map: <strong>{fieldCount}</strong>
          </p>

          <p style={{ margin: '8px 0 4px 0', fontSize: '12px', fontWeight: 'bold' }}>
            Coordinates [lng, lat]:
          </p>
          <pre
            style={{
              maxHeight: '150px',
              overflow: 'auto',
              fontSize: '11px',
              background: '#f4f4f4',
              padding: '6px',
              margin: '0 0 6px 0',
            }}
          >
            {fields.length
              ? JSON.stringify(fields.map((f) => f.geometry.coordinates), null, 1)
              : 'Draw a polygon to see coordinates'}
          </pre>
          <button
            onClick={() =>
              navigator.clipboard.writeText(
                JSON.stringify(fields.map((f) => f.geometry), null, 2)
              )
            }
            style={{ width: '100%', marginBottom: '6px' }}
          >
            Copy GeoJSON
          </button>

          <hr style={{ margin: '10px 0' }} />

          <p style={{ margin: '0 0 6px 0', fontWeight: 'bold', fontSize: '13px' }}>
            Save to my fields
          </p>
          <input
            type="text"
            value={plotCode}
            onChange={(e) => setPlotCode(e.target.value)}
            placeholder="Plot code (optional, single polygon only)"
            style={{
              width: '100%',
              fontSize: '12px',
              boxSizing: 'border-box',
              marginBottom: '6px',
            }}
          />
          <button
            onClick={handleSave}
            disabled={saving}
            style={{
              width: '100%',
              marginBottom: '6px',
              background: '#2c7fb8',
              color: 'white',
              border: 'none',
              padding: '6px',
              cursor: saving ? 'not-allowed' : 'pointer',
              opacity: saving ? 0.6 : 1,
            }}
          >
            {saving ? 'Saving...' : 'Save my field'}
          </button>
          {saveStatus && (
            <p style={{ fontSize: '12px', margin: '0 0 6px 0', wordBreak: 'break-word' }}>
              {saveStatus}
            </p>
          )}

          <button onClick={handleClearAll} style={{ width: '100%', background: '#f5b3b3' }}>
            Clear All Fields
          </button>
        </div>
      )}

      <div ref={mapContainerRef} style={{ height: '100%', width: '100%' }} />
    </div>
  );
}

export default FieldMap;