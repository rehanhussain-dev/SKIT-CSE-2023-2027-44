import { useEffect, useRef, useState } from 'react';

// Shows its children with a soft rise the first time they scroll into view
function Reveal({ children }) {
  const ref = useRef(null);
  const [visible, setVisible] = useState(
    () => !('IntersectionObserver' in window)
  );

  useEffect(() => {
    const node = ref.current;
    if (!node || visible) return;

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setVisible(true);
          observer.disconnect();
        }
      },
      { threshold: 0.15 }
    );
    observer.observe(node);

    return () => observer.disconnect();
  }, [visible]);

  return (
    <div ref={ref} className={visible ? 'reveal is-visible' : 'reveal'}>
      {children}
    </div>
  );
}

export default Reveal;