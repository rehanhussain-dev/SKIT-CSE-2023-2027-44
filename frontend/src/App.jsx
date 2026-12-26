import { useEffect, useRef, useState } from 'react';
import FieldMap from './FieldMap';
import SavedFields from './SavedFields';
import Result from './Result';
import Reveal from './Reveal';
import Login from './Login';
import {
  fetchMe,
  fetchPlots,
  isLoggedIn,
  logout,
  setUnauthorizedHandler,
} from './api';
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

// Words that scroll across the lime strip under the hero
const MARQUEE_ITEMS = [
  'Draw your own field',
  'Yield in tons',
  'Heat stress',
  'Salty soil',
  'Wheat and mustard',
  'Made for Rajasthan',
];

const STATS = [
  {
    to: 2.5,
    decimals: 1,
    suffix: ' m',
    label: 'Pixel size we work at. Common satellite pixels are 10 m.',
  },
  {
    to: 1600,
    label: 'Pixels in one hectare, so even a small field is counted closely.',
  },
  {
    text: 'Under 2 ha',
    label: 'Size of most farms in Rajasthan. Small fields need a closer look.',
  },
  {
    to: 2,
    label: 'Stress signals we separate: heat and salty soil.',
  },
];

// Corners of the field boundary drawn over the wheat in the hero picture
const FIELD_POINTS = [
  [70, 305],
  [200, 268],
  [360, 276],
  [440, 322],
  [380, 376],
  [130, 384],
];

// Four rows of wheat, back row small and far, front row big and near
const WHEAT_ROWS = [
  { y: 264, scale: 0.55, count: 16 },
  { y: 302, scale: 0.75, count: 14 },
  { y: 342, scale: 0.95, count: 12 },
  { y: 388, scale: 1.2, count: 10 },
];

// Built once, with fixed formulas (no randomness), so the field looks the same on every load
function buildStalks() {
  const stalks = [];
  WHEAT_ROWS.forEach((row, rowIndex) => {
    const gap = 460 / row.count;
    for (let i = 0; i < row.count; i += 1) {
      stalks.push({
        key: `${rowIndex}-${i}`,
        row: rowIndex,
        x: 20 + (i + (rowIndex % 2) * 0.5) * gap + ((i * 7 + rowIndex * 3) % 9) - 4,
        y: row.y,
        scale: row.scale,
        height: 66 + ((i * 13 + rowIndex * 5) % 20),
        index: stalks.length,
      });
    }
  });
  return stalks;
}

const STALKS = buildStalks();

function prefersReducedMotion() {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function BrandMark() {
  return (
    <svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">
      <polygon
        points="4,10 20,4 28,16 18,28 6,22"
        fill="none"
        stroke="#c8f560"
        strokeWidth="3"
        strokeLinejoin="round"
      />
    </svg>
  );
}

// Round avatar with the farmer's initial. Click it to see the name and the Log out button
function ProfileMenu({ name, username, onLogout }) {
  const [open, setOpen] = useState(false);
  const boxRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;

    const close = (event) => {
      if (event.type === 'keydown' && event.key !== 'Escape') return;
      if (event.type === 'mousedown' && boxRef.current?.contains(event.target)) return;
      setOpen(false);
    };
    document.addEventListener('mousedown', close);
    document.addEventListener('keydown', close);
    return () => {
      document.removeEventListener('mousedown', close);
      document.removeEventListener('keydown', close);
    };
  }, [open]);

  const initial = name.trim().charAt(0).toUpperCase() || '?';

  return (
    <div className="profile-menu" ref={boxRef}>
      <button
        type="button"
        className="profile-btn"
        aria-haspopup="true"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <span className="profile-avatar" aria-hidden="true">
          {initial}
        </span>
        <span className="profile-name">{name}</span>
      </button>

      {open && (
        <div className="profile-dropdown">
          <p className="profile-label">Logged in as</p>
          <p className="profile-fullname">{name}</p>
          {username && username !== name && (
            <p className="profile-username">@{username}</p>
          )}
          <button type="button" className="profile-logout" onClick={onLogout}>
            Log out
          </button>
        </div>
      )}
    </div>
  );
}

function Navbar({ view, loggedIn, me, onHome, onFields, onHow, onLogin, onLogout }) {
  return (
    <header className={view === 'home' ? 'site-nav' : 'site-nav is-solid'}>
      <div className="nav-pill">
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
          {loggedIn ? (
            <ProfileMenu
              name={me?.display_name || 'Account'}
              username={me?.username}
              onLogout={onLogout}
            />
          ) : (
            <button
              type="button"
              className="nav-cta"
              aria-current={view === 'login' ? 'page' : undefined}
              onClick={onLogin}
            >
              Log in
              <span className="btn-arrow" aria-hidden="true">
                {'\u2197'}
              </span>
            </button>
          )}
        </nav>
      </div>
    </header>
  );
}

// One wheat plant: stem plus pairs of grains. Two nested groups so growing and swaying do not fight
function Stalk({ stalk }) {
  const heads = [0, 1, 2, 3, 4];

  return (
    <g transform={`translate(${stalk.x} ${stalk.y}) scale(${stalk.scale})`}>
      <g
        className="stalk-grow"
        style={{ animationDelay: `${stalk.index * 28}ms` }}
      >
        <g
          className={`stalk-sway shade-${stalk.row}`}
          style={{
            animationDelay: `${(stalk.index % 7) * -0.55}s`,
            animationDuration: `${3.8 + (stalk.index % 5) * 0.35}s`,
          }}
        >
          <path className="stalk-stem" d={`M0 0 V${-stalk.height}`} />
          {heads.map((k) => {
            const cy = -stalk.height + 3 + k * 8;
            return (
              <g key={k}>
                <ellipse
                  className="stalk-grain"
                  cx="-4.5"
                  cy={cy + 3}
                  rx="3"
                  ry="7"
                  transform={`rotate(-28 -4.5 ${cy + 3})`}
                />
                <ellipse
                  className="stalk-grain"
                  cx="4.5"
                  cy={cy + 3}
                  rx="3"
                  ry="7"
                  transform={`rotate(28 4.5 ${cy + 3})`}
                />
              </g>
            );
          })}
          <ellipse
            className="stalk-grain"
            cx="0"
            cy={-stalk.height - 6}
            rx="3"
            ry="8"
          />
        </g>
      </g>
    </g>
  );
}

function WheatField() {
  const points = FIELD_POINTS.map((p) => p.join(',')).join(' ');

  return (
    <div className="hero-art">
      <svg
        viewBox="0 0 500 400"
        preserveAspectRatio="xMidYMid slice"
        role="img"
        aria-label="A wheat field with its boundary marked"
      >
        <defs>
          <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#06190f" />
            <stop offset="1" stopColor="#1a5a3d" />
          </linearGradient>
          <linearGradient id="ground" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stopColor="#12402c" />
            <stop offset="1" stopColor="#0a2a1c" />
          </linearGradient>
        </defs>
        <rect width="500" height="400" fill="url(#sky)" />
        <circle className="sun" cx="410" cy="82" r="46" />
        <rect y="258" width="500" height="142" fill="url(#ground)" />

        {STALKS.map((stalk) => (
          <Stalk key={stalk.key} stalk={stalk} />
        ))}

        <polygon className="art-fill" points={points} />
        <polygon className="art-line" points={points} pathLength="1" />
        {FIELD_POINTS.map(([x, y]) => (
          <circle key={`${x}-${y}`} className="art-dot" cx={x} cy={y} r="6" />
        ))}
      </svg>
    </div>
  );
}

// A card that pops out of the field, with a thin stem pointing down into the wheat
function FloatCard({ className, label, value, delay }) {
  return (
    <div className={`float-card ${className}`} style={{ '--d': delay }}>
      <span className="float-label">{label}</span>
      <span className="float-value">{value}</span>
    </div>
  );
}

function Hero({ onMap, onHow }) {
  return (
    <section className="hero">
      <div className="hero-bg" aria-hidden="true" />
      <div className="hero-inner">
        <div className="hero-text">
          <p className="eyebrow">Crop yield estimates for Rajasthan</p>
          <h1>
            Know how much your field will <span className="mark">yield</span>.
          </h1>
          <p className="hero-lead">
            Draw your field on the map and get an estimate of the harvest, in
            tons and in tons per hectare.
          </p>
          <div className="hero-actions">
            <button type="button" className="btn-lime" onClick={onMap}>
              Draw my field
              <span className="btn-arrow" aria-hidden="true">
                {'\u2197'}
              </span>
            </button>
            <button type="button" className="btn-ghost" onClick={onHow}>
              How it works
            </button>
          </div>
        </div>

        <div className="hero-stage">
          <WheatField />
          <FloatCard
            className="float-a"
            label="Field area"
            value="13.2 ha"
            delay="1.5s"
          />
          <FloatCard
            className="float-b"
            label="Expected yield"
            value="4.0 t/ha"
            delay="1.9s"
          />
          <FloatCard
            className="float-c"
            label="Bigger stress"
            value="Heat"
            delay="2.3s"
          />
        </div>
      </div>
    </section>
  );
}

// Highlighted call-to-action box that sends the farmer to the map
function DrawBanner({ onMap }) {
  return (
    <section className="draw-banner" aria-labelledby="draw-title">
      <div className="draw-banner-box">
        <div>
          <p className="draw-banner-eyebrow">Start here</p>
          <h2 id="draw-title">Draw your field on the map</h2>
          <p className="draw-banner-text">
            It takes about a minute. Mark the boundary and we work out the rest.
          </p>
        </div>
        <button type="button" className="btn-lime" onClick={onMap}>
          Draw my field
          <span className="btn-arrow" aria-hidden="true">
            {'\u2197'}
          </span>
        </button>
      </div>
    </section>
  );
}

function Marquee() {
  // The list is doubled so the strip can loop without a gap
  const items = [...MARQUEE_ITEMS, ...MARQUEE_ITEMS];

  return (
    <div className="marquee" aria-hidden="true">
      <div className="marquee-track">
        {items.map((item, index) => (
          <span className="marquee-item" key={`${item}-${index}`}>
            {item}
            <span className="marquee-dot" />
          </span>
        ))}
      </div>
    </div>
  );
}

// Counts up to a number the first time it scrolls into view
function CountUp({ to, decimals = 0 }) {
  const ref = useRef(null);
  const [value, setValue] = useState(() =>
    prefersReducedMotion() || !('IntersectionObserver' in window) ? to : 0
  );

  useEffect(() => {
    const node = ref.current;
    if (!node || prefersReducedMotion() || !('IntersectionObserver' in window)) {
      return undefined;
    }

    let frame = 0;
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (!entry.isIntersecting) return;
        observer.disconnect();

        const start = performance.now();
        const duration = 1400;
        const tick = (now) => {
          const progress = Math.min((now - start) / duration, 1);
          const eased = 1 - Math.pow(1 - progress, 3);
          setValue(to * eased);
          if (progress < 1) frame = requestAnimationFrame(tick);
        };
        frame = requestAnimationFrame(tick);
      },
      { threshold: 0.4 }
    );
    observer.observe(node);

    return () => {
      observer.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [to]);

  return (
    <span ref={ref}>
      {value.toLocaleString('en-IN', {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      })}
    </span>
  );
}

function Stats() {
  return (
    <section className="stats" aria-label="Project numbers">
      <div className="stats-inner">
        {STATS.map((stat) => (
          <div className="stat" key={stat.label}>
            <p className="stat-number">
              {stat.text ?? (
                <>
                  <CountUp to={stat.to} decimals={stat.decimals} />
                  {stat.suffix}
                </>
              )}
            </p>
            <p className="stat-label">{stat.label}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

function OptionsCarousel({ onPick }) {
  const trackRef = useRef(null);

  const scrollByCard = (direction) => {
    const track = trackRef.current;
    if (!track) return;
    track.scrollBy({
      left: direction * 320,
      behavior: prefersReducedMotion() ? 'auto' : 'smooth',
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
        {OPTIONS.map((option, index) => (
          <button
            key={option.id}
            type="button"
            className={
              option.main ? 'option-card rise is-main' : 'option-card rise'
            }
            style={{ '--i': index }}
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
          <li className="step rise" style={{ '--i': index }} key={step.title}>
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

// Wheat silhouette along the top of the footer, so the footer looks like the ground it grows from
function WheatEdge() {
  return (
    <svg
      className="footer-wheat"
      viewBox="0 0 1200 90"
      preserveAspectRatio="xMidYMax slice"
      aria-hidden="true"
    >
      <defs>
        <pattern id="wheat-tall" width="34" height="90" patternUnits="userSpaceOnUse">
          <path d="M17 90 V26" stroke="#06190f" strokeWidth="2.4" />
          <ellipse cx="12.5" cy="24" rx="3.2" ry="8" transform="rotate(-24 12.5 24)" fill="#06190f" />
          <ellipse cx="21.5" cy="24" rx="3.2" ry="8" transform="rotate(24 21.5 24)" fill="#06190f" />
          <ellipse cx="12.5" cy="35" rx="3.2" ry="8" transform="rotate(-24 12.5 35)" fill="#06190f" />
          <ellipse cx="21.5" cy="35" rx="3.2" ry="8" transform="rotate(24 21.5 35)" fill="#06190f" />
          <ellipse cx="17" cy="14" rx="3" ry="9" fill="#06190f" />
        </pattern>
        <pattern id="wheat-short" width="47" height="90" patternUnits="userSpaceOnUse">
          <path d="M23 90 V52" stroke="#06190f" strokeWidth="2.2" />
          <ellipse cx="19" cy="52" rx="3" ry="7" transform="rotate(-24 19 52)" fill="#06190f" />
          <ellipse cx="27" cy="52" rx="3" ry="7" transform="rotate(24 27 52)" fill="#06190f" />
          <ellipse cx="23" cy="43" rx="3" ry="8" fill="#06190f" />
        </pattern>
      </defs>
      <rect width="1200" height="90" fill="url(#wheat-short)" />
      <rect width="1200" height="90" fill="url(#wheat-tall)" />
    </svg>
  );
}

function Footer({ onHome, onMap, onFields, onHow }) {
  return (
    <footer className="site-footer">
      <WheatEdge />
      <div className="footer-main">
        <div className="footer-inner">
          <div className="footer-about">
            <p className="footer-brand">VHR-YieldNet</p>
            <p className="footer-note">
              Crop yield estimates for the small farms of Rajasthan. Draw your
              field, and see how much it can give and what is holding it back.
            </p>
            <button type="button" className="btn-lime" onClick={onMap}>
              Draw my field
              <span className="btn-arrow" aria-hidden="true">
                {'\u2197'}
              </span>
            </button>
          </div>

          <nav className="footer-col" aria-label="Explore">
            <h3>Explore</h3>
            <button type="button" className="footer-link" onClick={onHome}>
              Home
            </button>
            <button type="button" className="footer-link" onClick={onHow}>
              How it works
            </button>
            <button type="button" className="footer-link" onClick={onFields}>
              My fields
            </button>
            <button type="button" className="footer-link" onClick={onMap}>
              Draw my field
            </button>
          </nav>

          <div className="footer-col">
            <h3>What you get</h3>
            <ul>
              <li>Area of your field</li>
              <li>Expected harvest</li>
              <li>Heat or salty soil</li>
              <li>Zones inside the field</li>
            </ul>
          </div>

          <div className="footer-col">
            <h3>Built for</h3>
            <ul>
              <li>Small farms of Rajasthan</li>
              <li>Wheat and mustard</li>
              <li>Phone and laptop</li>
            </ul>
          </div>
        </div>

        <p className="footer-word" aria-hidden="true">
          VHR-YieldNet
        </p>
        <p className="footer-small">
          &copy; {new Date().getFullYear()} VHR-YieldNet. All rights reserved.
        </p>
      </div>
    </footer>
  );
}

const SCREENS = ['home', 'login', 'fields', 'map'];

// The address bar holds the current screen (for example #/fields or #/result/7),
// so a refresh stays on the same screen and the Back button works
function readHash() {
  const [name = '', id = ''] = window.location.hash.replace(/^#\/?/, '').split('/');
  if (name === 'result') {
    const plotId = Number(id);
    if (Number.isInteger(plotId) && plotId > 0) return { view: 'result', plotId };
    return { view: 'home' };
  }
  return { view: SCREENS.includes(name) ? name : 'home' };
}

function goTo(path) {
  window.location.hash = `#/${path}`;
}

function App() {
  const [route, setRoute] = useState(readHash);
  const [selectedPlot, setSelectedPlot] = useState(null);
  const [plotMissing, setPlotMissing] = useState(false);
  const [loggedIn, setLoggedIn] = useState(isLoggedIn());
  const [me, setMe] = useState(null);

  // Follow the address bar, including the browser's Back and Forward buttons
  useEffect(() => {
    const onHashChange = () => {
      setRoute(readHash());
      window.scrollTo(0, 0);
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  // A 401 from the server means the saved token no longer works
  useEffect(() => {
    setUnauthorizedHandler(() => {
      setLoggedIn(false);
      setMe(null);
      goTo('login');
    });
  }, []);

  // Ask the server who is logged in. This also proves the saved token still works
  useEffect(() => {
    if (!loggedIn) return undefined;
    let cancelled = false;
    fetchMe()
      .then((data) => {
        if (!cancelled) setMe(data);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [loggedIn]);

  // A result link needs the plot itself, so fetch it when the page is opened or refreshed
  useEffect(() => {
    if (route.view !== 'result' || !loggedIn) return undefined;
    if (selectedPlot && selectedPlot.id === route.plotId) return undefined;

    let cancelled = false;
    fetchPlots()
      .then((data) => {
        if (cancelled) return;
        const plots = Array.isArray(data) ? data : data.results ?? [];
        const found = plots.find((plot) => plot.id === route.plotId);
        if (found) {
          setSelectedPlot(found);
          setPlotMissing(false);
        } else {
          setPlotMissing(true);
        }
      })
      .catch(() => {
        if (!cancelled) setPlotMissing(true);
      });

    return () => {
      cancelled = true;
    };
  }, [route, loggedIn, selectedPlot]);

  // Saved fields and results belong to the logged-in farmer
  const needsLogin = route.view === 'fields' || route.view === 'result';
  const view = needsLogin && !loggedIn ? 'login' : route.view;

  const openMap = () => goTo('map');
  const openLogin = () => goTo('login');
  const openFields = () => goTo(loggedIn ? 'fields' : 'login');

  const openResult = (plot) => {
    setSelectedPlot(plot);
    setPlotMissing(false);
    goTo(`result/${plot.id}`);
  };

  const goHome = () => {
    goTo('home');
    window.scrollTo(0, 0);
  };

  const goHow = () => {
    goTo('home');
    // Wait one moment so the home page is on screen before scrolling
    setTimeout(() => {
      document.getElementById('how')?.scrollIntoView();
    }, 50);
  };

  const handleLoggedIn = () => {
    setLoggedIn(true);
    goTo('fields');
  };

  const handleLogout = async () => {
    await logout();
    setLoggedIn(false);
    setMe(null);
    setSelectedPlot(null);
    goTo('home');
  };

  const pickOption = (id) => {
    if (id === 'map') openMap();
    if (id === 'fields') openFields();
  };

  const footer = (
    <Footer
      onHome={goHome}
      onMap={openMap}
      onFields={openFields}
      onHow={goHow}
    />
  );

  return (
    <>
      <Navbar
        view={view}
        loggedIn={loggedIn}
        me={me}
        onHome={goHome}
        onFields={openFields}
        onHow={goHow}
        onLogin={openLogin}
        onLogout={handleLogout}
      />

      {view === 'login' && (
        <>
          <main>
            <Login onLoggedIn={handleLoggedIn} />
          </main>
          {footer}
        </>
      )}

      {view === 'map' && (
        <main className="map-shell">
          <FieldMap />
        </main>
      )}

      {view === 'fields' && (
        <>
          <main>
            <SavedFields onDraw={openMap} onOpen={openResult} />
          </main>
          {footer}
        </>
      )}

      {view === 'result' && (
        <>
          <main>
            {selectedPlot && selectedPlot.id === route.plotId ? (
              <Result key={selectedPlot.id} plot={selectedPlot} onBack={openFields} />
            ) : (
              <section className="section">
                {plotMissing ? (
                  <div className="state-box" role="alert">
                    <p>This field was not found in your saved fields.</p>
                    <button type="button" className="btn-secondary" onClick={openFields}>
                      Back to my fields
                    </button>
                  </div>
                ) : (
                  <p className="state-line" role="status">
                    Loading your field...
                  </p>
                )}
              </section>
            )}
          </main>
          {footer}
        </>
      )}

      {view === 'home' && (
        <>
          <main>
            <Hero onMap={openMap} onHow={goHow} />
            <Marquee />
            <Stats />
            <DrawBanner onMap={openMap} />
            <Reveal>
              <OptionsCarousel onPick={pickOption} />
            </Reveal>
            <Reveal>
              <HowItWorks />
            </Reveal>
          </main>
          {footer}
        </>
      )}
    </>
  );
}

export default App;