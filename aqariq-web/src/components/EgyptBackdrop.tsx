/**
 * Egypt backdrop for the landing page — a fixed, full-viewport SVG with
 * Egypt's border outline and the Nile drawn in the app's accent color,
 * kept behind every section so it reads as the page background.
 *
 * A shining point rides the Nile (Lake Nasser → Cairo → the Rosetta
 * mouth): its position is bound to scroll progress — scrolling down
 * carries it downstream (north), scrolling back up returns it — so the
 * marker glides up & down the river exactly as you move through the
 * page. Reduced-motion users still get the positioned point, without
 * the pulsing shine.
 */
import { useEffect, useRef } from "react";

/**
 * Stylized geography (viewBox 1115×1050, equirectangular at ~27°N):
 * border trace points from Sallum along the Mediterranean, around
 * Sinai, down the Red Sea coast to Halayeb, back along the southern and
 * western straight borders; the Nile from the Sudanese border through
 * Lake Nasser, Aswan, the Qena bend, Cairo, and the two Delta branches.
 */
const OUTLINE =
  "M 59.7 45 L 126.5 38 L 244.1 67 L 396.5 118 L 478.4 81 L 521.2 65 L 525.7 58 " +
  "L 570.2 42 L 588.1 42 L 655 48 L 695 72 L 758 85 L 828.6 87 L 867.8 71 " +
  "L 926.6 251 L 932.9 350 L 876 414 L 867.8 427 L 837.5 360 L 784.1 300 " +
  "L 744 250 L 717.3 202 L 699.4 237 L 726.2 287 L 764.5 364 L 831.3 474 " +
  "L 806.4 525 L 864.3 600 L 924.9 693 L 962.3 800 L 991.7 890 L 1060.3 958 " +
  "L 1070 980 L 1104.8 1000 L 44.6 1000 L 44.6 60 Z";

/** Lake Nasser (wide) + the main stem to Cairo + both Delta branches —
 * one d string, several subpaths, drawn as the river. */
const NILE =
  // Lake Nasser, from the southern border to Aswan
  "M 623.7 995 C 630 975 645 955 655 940 C 668 920 685 900 695 880 " +
  "C 705 862 718 855 726.2 840 C 733 825 740 810 746.7 795 " +
  // Aswan → Kom Ombo → Edfu → Esna → Luxor
  "C 748 780 747 770 746 755 C 745 738 746 720 746 705 " +
  "C 743 692 728 680 717.4 671 C 712 664 715 648 725.4 630 " +
  // The Qena bend, then Sohag → Asyut → Minya → Beni Suef → Cairo
  "C 715 612 660 605 646.1 585 C 638 572 640 553 641.7 540 " +
  "C 636 515 610 500 597.6 482 C 585 462 565 430 557.5 390 " +
  "C 552 355 572 325 588.7 295 C 593 262 593 230 600.3 197 " +
  // Rosetta branch (west mouth)
  "M 600.3 197 C 590 185 570 172 557.5 160 C 543 145 535 100 528.1 60 " +
  // Damietta branch (east mouth)
  "M 600.3 197 C 598 178 603 155 605.2 140 C 613 120 643 105 649.7 90 " +
  "C 654 75 655 62 654.2 50";

/** The route the shining point rides: the border → Lake Nasser → the
 * stem → Cairo → out the Rosetta branch to the sea. */
const NILE_TRAVEL =
  "M 623.7 995 C 630 975 645 955 655 940 C 668 920 685 900 695 880 " +
  "C 705 862 718 855 726.2 840 C 733 825 740 810 746.7 795 " +
  "C 748 780 747 770 746 755 C 745 738 746 720 746 705 " +
  "C 743 692 728 680 717.4 671 C 712 664 715 648 725.4 630 " +
  "C 715 612 660 605 646.1 585 C 638 572 640 553 641.7 540 " +
  "C 636 515 610 500 597.6 482 C 585 462 565 430 557.5 390 " +
  "C 552 355 572 325 588.7 295 C 593 262 593 230 600.3 197 " +
  "C 590 185 570 172 557.5 160 C 543 145 535 100 528.1 60";

export function EgyptBackdrop() {
  const travelRef = useRef<SVGPathElement>(null);
  const sparkRef = useRef<SVGGElement>(null);

  useEffect(() => {
    const path = travelRef.current;
    const spark = sparkRef.current;
    if (!path || !spark) return;
    const length = path.getTotalLength();
    let raf = 0;

    const place = () => {
      raf = 0;
      const max = document.documentElement.scrollHeight - window.innerHeight;
      const t = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
      const p = path.getPointAtLength(t * length);
      spark.setAttribute("transform", `translate(${p.x.toFixed(1)} ${p.y.toFixed(1)})`);
    };
    const onScroll = () => {
      if (!raf) raf = requestAnimationFrame(place);
    };

    place();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
      if (raf) cancelAnimationFrame(raf);
    };
  }, []);

  return (
    <div aria-hidden className="fixed inset-0 -z-10 overflow-hidden">
      <svg
        className="h-full w-full"
        viewBox="0 0 1115 1050"
        preserveAspectRatio="xMidYMid meet"
        role="presentation"
      >
        {/* border outline */}
        <path className="aq-egypt-outline" d={OUTLINE} />

        {/* the Nile: soft glow bed under the river strokes */}
        <path className="aq-nile aq-nile-glow" d={NILE} />
        <path className="aq-nile aq-nile-river" d={NILE} />

        {/* the scroll-driven shining point */}
        <g ref={sparkRef} className="aq-spark">
          <circle className="aq-spark-halo" r="26" />
          <circle className="aq-spark-core" r="9" />
          <circle className="aq-spark-center" r="3.6" />
        </g>

        {/* invisible path the point travels along */}
        <path ref={travelRef} d={NILE_TRAVEL} fill="none" stroke="none" />
      </svg>
    </div>
  );
}
