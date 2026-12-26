import { useState } from 'react';
import {
  ADVISORY_COPY,
  ADVISORY_TEXT,
  LANGUAGES,
  getSavedLanguage,
  saveLanguage,
} from './advisory';

function AdvisoryCard({ keys }) {
  const [language, setLanguage] = useState(getSavedLanguage());

  // Keys the frontend has no sentence for are skipped, so a new key never breaks the page
  const known = Array.isArray(keys) ? keys.filter((key) => ADVISORY_TEXT[key]) : [];
  if (known.length === 0) return null;

  const choose = (code) => {
    setLanguage(code);
    saveLanguage(code);
  };

  return (
    <div className="bento-card bento-wide" style={{ '--i': 4 }} lang={language}>
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '12px',
        }}
      >
        <p className="bento-label" style={{ margin: 0 }}>
          {ADVISORY_COPY.title[language]}
        </p>
        <div role="group" aria-label="Language" style={{ display: 'flex', gap: '8px' }}>
          {LANGUAGES.map((item) => (
            <button
              key={item.code}
              type="button"
              className="btn-secondary"
              aria-pressed={language === item.code}
              onClick={() => choose(item.code)}
              style={
                language === item.code
                  ? { background: '#c8f560', color: '#06190f', fontWeight: 700 }
                  : undefined
              }
            >
              {item.label}
            </button>
          ))}
        </div>
      </div>

      <ul style={{ margin: '14px 0 0', paddingLeft: '20px', fontSize: '1.1rem' }}>
        {known.map((key) => (
          <li key={key} style={{ marginBottom: '8px' }}>
            {ADVISORY_TEXT[key][language]}
          </li>
        ))}
      </ul>

      <p className="bento-sub" style={{ marginTop: '12px' }}>
        {ADVISORY_COPY.note[language]}
      </p>
    </div>
  );
}

export default AdvisoryCard;