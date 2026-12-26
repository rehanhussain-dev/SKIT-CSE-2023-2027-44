const LANGUAGE_KEY = 'vhr_language';

export const LANGUAGES = [
  { code: 'en', label: 'English' },
  { code: 'hi', label: 'हिन्दी' },
];

// One sentence for each key the API sends in advisory_keys.
// The words describe what the model shows, not a proven cause or farming advice.
export const ADVISORY_TEXT = {
  heat_main_cause: {
    en: 'Heat looks like the bigger problem in this field.',
    hi: 'इस खेत में गर्मी का असर ज़्यादा दिखता है।',
  },
  heat_secondary_cause: {
    en: 'Heat also shows some effect.',
    hi: 'गर्मी का असर भी कुछ दिखता है।',
  },
  salinity_main_cause: {
    en: 'Salty soil looks like the bigger problem in this field.',
    hi: 'इस खेत में खारी मिट्टी का असर ज़्यादा दिखता है।',
  },
  salinity_secondary_cause: {
    en: 'Salty soil also shows some effect.',
    hi: 'खारी मिट्टी का असर भी कुछ दिखता है।',
  },
};

export const ADVISORY_COPY = {
  title: {
    en: 'What we see in your field',
    hi: 'आपके खेत में हमें क्या दिखता है',
  },
  note: {
    en: 'This shows what the model sees. It does not prove what caused any loss. For advice, ask your local agriculture officer or KVK.',
    hi: 'यह वही दिखाता है जो मॉडल देख रहा है। यह नुकसान का पक्का कारण नहीं बताता। सलाह के लिए अपने कृषि अधिकारी या KVK से पूछें।',
  },
};

export function getSavedLanguage() {
  try {
    const saved = localStorage.getItem(LANGUAGE_KEY);
    return LANGUAGES.some((item) => item.code === saved) ? saved : 'en';
  } catch {
    return 'en';
  }
}

export function saveLanguage(code) {
  try {
    localStorage.setItem(LANGUAGE_KEY, code);
  } catch {
    // Storage can be blocked; the choice then lasts only until the page reloads
  }
}