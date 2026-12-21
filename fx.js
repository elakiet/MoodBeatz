// Visual effects: 3D card carousel that follows your mood, mouse parallax, scroll reveals.
(function () {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const cards = [...document.querySelectorAll(".card")];
  const orbit = document.querySelector(".orbit");
  const small = () => innerWidth < 560;

  const slots = () => {
    const s = small() ? 0.62 : 1;
    return [
      `translate3d(0px, 0px, 60px) rotateY(-8deg) rotateZ(-2deg)`,                         // front
      `translate3d(${-160 * s}px, ${24 * s}px, -140px) rotateY(30deg) rotateZ(-8deg)`,       // back left
      `translate3d(${150 * s}px, ${40 * s}px, -200px) rotateY(-30deg) rotateZ(8deg)`,        // back right
    ];
  };

  let front = 0, timer = null;
  function layout() {
    const pos = slots();
    cards.forEach((c, i) => {
      const slot = (i - front + cards.length) % cards.length;
      c.style.transform = pos[slot];
      c.style.zIndex = 10 - slot;
      c.style.filter = slot === 0 ? "none" : "saturate(.85) brightness(.85)";
    });
  }
  function autoplay(on) {
    clearInterval(timer);
    if (on && !reduce) timer = setInterval(() => { front = (front + 1) % cards.length; layout(); }, 2800);
  }

  // When the app detects a mood, bring that mood's card to the front
  new MutationObserver(() => {
    const m = document.body.dataset.mood;
    const i = cards.findIndex((c) => c.dataset.m === m);
    if (i >= 0) { front = i; layout(); autoplay(false); } else autoplay(true);
  }).observe(document.body, { attributes: true, attributeFilter: ["data-mood"] });

  // Mouse parallax on the card stack
  if (!reduce && matchMedia("(hover: hover)").matches) {
    addEventListener("mousemove", (e) => {
      const x = e.clientX / innerWidth - 0.5, y = e.clientY / innerHeight - 0.5;
      orbit.style.transform = `rotateY(${x * 18}deg) rotateX(${-y * 12}deg)`;
    });
  }

  // Scroll reveal
  const io = new IntersectionObserver((entries) => entries.forEach((en) => {
    if (en.isIntersecting) { en.target.classList.add("in"); io.unobserve(en.target); }
  }), { threshold: 0.12 });
  document.querySelectorAll(".reveal").forEach((el, i) => {
    el.style.transitionDelay = `${(i % 4) * 80}ms`;
    io.observe(el);
  });

  addEventListener("resize", layout);
  layout(); autoplay(true);
})();
