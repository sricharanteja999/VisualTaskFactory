import { motion, useReducedMotion, useScroll, useSpring, useTransform } from 'motion/react';
import { useEffect, useRef, type ReactNode } from 'react';

interface SectionTransitionProps {
  sectionId: string;
  isArriving?: boolean;
  arrivalKey?: number;
  enable3D?: boolean;
  onBecomeActive?: (sectionId: string) => void;
  children: ReactNode;
}

export function SectionTransition({
  sectionId,
  isArriving = false,
  arrivalKey = 0,
  enable3D = true,
  onBecomeActive,
  children,
}: SectionTransitionProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const prefersReducedMotion = useReducedMotion();

  const { scrollYProgress } = useScroll({
    target: containerRef,
    offset: ['start end', 'center center', 'end start'],
  });

  const smoothProgress = useSpring(scrollYProgress, {
    stiffness: 180,
    damping: 26,
    mass: 0.35,
  });

  const rotateX = useTransform(smoothProgress, [0, 0.25, 0.75, 1], [6.5, 0, 0, -4]);
  const scale = useTransform(smoothProgress, [0, 0.25, 0.75, 1], [0.96, 1, 1, 0.975]);
  const translateY = useTransform(smoothProgress, [0, 0.25, 0.75, 1], [28, 0, 0, -16]);
  const opacity = useTransform(smoothProgress, [0, 0.18, 0.85, 1], [0.65, 1, 1, 0.82]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !onBecomeActive || typeof IntersectionObserver === 'undefined') return;

    const activeObserver = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            onBecomeActive(sectionId);
          }
        }
      },
      { threshold: 0.15, rootMargin: '-25% 0px -55% 0px' },
    );

    activeObserver.observe(el);
    return () => activeObserver.disconnect();
  }, [onBecomeActive, sectionId]);

  const useMotion3D = enable3D && !prefersReducedMotion;

  return (
    <div
      ref={containerRef}
      style={useMotion3D ? { perspective: '1400px' } : undefined}
      className="relative"
    >
      {isArriving && (
        <div
          key={`sweep-${sectionId}-${arrivalKey}`}
          className="vtf-section-sweep"
          aria-hidden="true"
        />
      )}
      <motion.div
        style={
          useMotion3D
            ? {
                rotateX,
                scale,
                y: translateY,
                opacity,
                transformStyle: 'preserve-3d',
                transformOrigin: 'center center',
                willChange: 'transform, opacity',
              }
            : undefined
        }
      >
        {children}
      </motion.div>
    </div>
  );
}
