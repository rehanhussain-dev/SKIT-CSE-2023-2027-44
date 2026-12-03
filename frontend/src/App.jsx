import { useRef, useState } from 'react';
import FieldMap from './FieldMap';
import SavedFields from './SavedFields';
import './App.css';

// Icons are unicode escapes so the file stays safe in any editor encoding
const OPTIONS = [
  {
    id: 'map',
    icon: '\u{1F5FA}\uFE0F',
    title: 'Draw my field',
    text: 'Mark your field boundary on the map. It takes about a minute.',
    action: 'Open the map',
    ready: true,
    main: true,
  },
  {
    id: 'fields',
    icon: '\u{1F4CB}',
    title: 'My saved fields',
    text: 'See every field you have saved.',
    action: 'Open my fields',
    ready: true,
  },
  {
    id: 'yield',
    icon: '\u{1F33E}',
    title: 'My expected yield',
    text: 'Harvest estimate in tons and in tons per hectare.',
    ready: false,
  },
  {
    id: 'stress',
    icon: '\u{1F321}\uFE0F',
    title: 'Heat or salty soil?',
    text: 'See which one is hurting your crop more.',
    ready: false,
  },
];

const STEPS = [
  {
    title: 'Draw your field',
    text: 'Mark the boundary of your field on the map.',
  },
  {
    title: 'We do the sums',
    text: 'The area of your field and the expected harvest are worked out for you.',
  },
  {
    title: 'Read the result',
    text: 'See tons, tons per hectare, and whether heat or salt is the bigger problem.',
  },
];

// Corners of the field outline drawn in the hero picture
const FIELD_POINTS = [
  [120, 110],
  [340, 70],
  [420, 210],
  [330, 320],
  [150, 290],
  [90, 200],
];

function BrandMark() {
  return (
    <svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">
      <polygon
        points="4,10 20,4 28,16 18,28 6,22"
        fill="none"
        stroke="#e5a823"
        strokeWidth="3"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function Navbar({ view, onHome, onMap, onFields, onHow }) {
  return (
    <header className="site-nav">
      <button type="button" className="brand" onClick={onHome}>
        <BrandMark />
        <span>VHR-YieldNet</span>
      </button>

      <nav className="nav-links" aria-label="Main">
        <button
          type="button"
          className="nav-link"
          aria-current={view === 'home' ? 'page' : undefined}
          onClick={onHome}
        >
          Home
        </button>
        <button type="button" className="nav-link" onClick={onHow}>
          How it works
        </button>
        <button
          type="button"
          className="nav-link"
          aria-current={view === 'fields' ? 'page' : undefined}
          onClick={onFields}
        >
          My fields
        </button>
        <button type="button" className="nav-link" disabled title="Coming soon">
          My yield
        </button>
        <button type="button" className="nav-cta" onClick={onMap}>
          Draw my field
        </button>
      </nav>
    </header>
  );
}

function FieldArt() {
  const points = FIELD_POINTS.map((p) => p.join(',')).join(' ');

  return (
    <div className="hero-art">
      <svg
        viewBox="0 0 500 400"
        preserveAspectRatio="xMidYMid slice"
        role="img"
        aria-label="A field with its boundary drawn around it"
      >
        <defs>
          <pattern
            id="crop-rows"
            width="26"
            height="26"
            patternUnits="userSpaceOnUse"
            patternTransform="rotate(-18)"
          >
            <rect width="26" height="26" fill="#2a6a4a" />
            <rect width="13" height="26" fill="#357d58" />
          </pattern>
        </defs>
        <rect width="500" height="400" fill="url(#crop-rows)" />
        <polygon className="art-fill" points={points} />
        <polygon className="art-line" points={points} pathLength="1" />
        {FIELD_POINTS.map(([x, y]) => (
          <circle key={`${x}-${y}`} className="art-dot" cx={x} cy={y} r="7" />
        ))}
      </svg>
    </div>
  );
}

function Hero({ onMap, onHow }) {
  return (
    <section className="hero">
      <div className="hero-text">
        <h1>Know how much your field will yield.</h1>
        <p className="hero-lead">
          Draw your field on the map and get an estimate of the harvest, in tons
          and in tons per hectare.
        </p>
        <div className="hero-actions">
          <button type="button" className="btn-primary" onClick={onMap}>
            Draw my field
          </button>
          <button type="button" className="btn-secondary" onClick={onHow}>
            How it works
          </button>
        </div>
        <p className="hero-note">
          Test version: the numbers are samples, not a real forecast yet.
        </p>
      </div>
      <FieldArt />
    </section>
  );
}

function OptionsCarousel({ onPick }) {
  const trackRef = useRef(null);

  const scrollByCard = (direction) => {
    const track = trackRef.current;
    if (!track) return;
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    track.scrollBy({
      left: direction * 320,
      behavior: reduceMotion ? 'auto' : 'smooth',
    });
  };

  return (
    <section className="section" aria-labelledby="options-title">
      <div className="section-head">
        <h2 id="options-title">What would you like to do?</h2>
        <div className="carousel-btns">
          <button
            type="button"
            className="round-btn"
            aria-label="Show earlier options"
            onClick={() => scrollByCard(-1)}
          >
            {'\u2039'}
          </button>
          <button
            type="button"
            className="round-btn"
            aria-label="Show more options"
            onClick={() => scrollByCard(1)}
          >
            {'\u203A'}
          </button>
        </div>
      </div>

      <div
        className="carousel-track"
        ref={trackRef}
        role="region"
        aria-label="Options"
        tabIndex={0}
      >
        {OPTIONS.map((option) => (
          <button
            key={option.id}
            type="button"
            className={option.main ? 'option-card is-main' : 'option-card'}
            disabled={!option.ready}
            onClick={() => onPick(option.id)}
          >
            <span className="option-icon" aria-hidden="true">
              {option.icon}
            </span>
            <span className="option-title">{option.title}</span>
            <span className="option-text">{option.text}</span>
            {option.ready ? (
              <span className="option-foot">{option.action}</span>
            ) : (
              <span className="tag-soon">Coming soon</span>
            )}
          </button>
        ))}
      </div>
    </section>
  );
}

function HowItWorks() {
  return (
    <section className="section" id="how" aria-labelledby="how-title">
      <h2 id="how-title" className="how-title">
        How it works
      </h2>
      <ol className="steps">
        {STEPS.map((step, index) => (
          <li className="step" key={step.title}>
            <span className="step-num" aria-hidden="true">
              {index + 1}
            </span>
            <div>
              <h3 className="step-title">{step.title}</h3>
              <p className="step-text">{step.text}</p>
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}

function Footer({ onMap, onHow }) {
  return (
    <footer className="site-footer">
      <div className="footer-inner">
        <div>
          <p className="footer-brand">VHR-YieldNet</p>
          <p className="footer-note">
            Crop yield estimates for fields in Rajasthan. Test version: the
            numbers come from sample data until the real model is connected.
          </p>
        </div>
        <div className="footer-links">
          <button type="button" className="footer-link" onClick={onMap}>
            Draw my field
          </button>
          <button type="button" className="footer-link" onClick={onHow}>
            How it works
          </button>
        </div>
      </div>
      <p className="footer-small">
        Final-year project, SKIT Jaipur, {new Date().getFullYear()}
      </p>
    </footer>
  );
}

function App() {
  // 'home' shows the website, 'fields' the saved fields, 'map' the field map
  const [view, setView] = useState('home');

  const openMap = () => setView('map');

  const openFields = () => {
    setView('fields');
    window.scrollTo(0, 0);
  };

  const goHome = () => {
    setView('home');
    window.scrollTo(0, 0);
  };

  const goHow = () => {
    setView('home');
    // Wait one moment so the home page is on screen before scrolling
    setTimeout(() => {
      document.getElementById('how')?.scrollIntoView();
    }, 50);
  };

  const pickOption = (id) => {
    if (id === 'map') openMap();
    if (id === 'fields') openFields();
  };

  return (
    <>
      <Navbar
        view={view}
        onHome={goHome}
        onMap={openMap}
        onFields={openFields}
        onHow={goHow}
      />

      {view === 'map' && (
        <main className="map-shell">
          <FieldMap />
        </main>
      )}

      {view === 'fields' && (
        <>
          <main>
            <SavedFields onDraw={openMap} />
          </main>
          <Footer onMap={openMap} onHow={goHow} />
        </>
      )}

      {view === 'home' && (
        <>
          <main>
            <Hero onMap={openMap} onHow={goHow} />
            <OptionsCarousel onPick={pickOption} />
            <HowItWorks />
          </main>
          <Footer onMap={openMap} onHow={goHow} />
        </>
      )}
    </>
  );
}

export default App;