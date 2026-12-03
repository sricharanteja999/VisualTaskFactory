import { Menu, X } from 'lucide-react';
import { useState } from 'react';

interface TopNavProps {
  onNavigate: (sectionId: string) => void;
  activeSection?: string;
  scrollProgress?: number;
}

const NAV_ITEMS = [
  { id: 'visual-lab', label: 'Visual Lab' },
  { id: 'open-vision', label: 'Open Vision' },
  { id: 'cv-training', label: 'CV Training' },
  { id: 'eval-arena', label: 'Eval Arena' },
  { id: 'analytics', label: 'Analytics' },
];

export function TopNav({ onNavigate, activeSection = '', scrollProgress = 0 }: TopNavProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleLink = (id: string) => {
    setMobileOpen(false);
    onNavigate(id);
  };

  return (
    <header className="sticky top-0 z-40 border-b border-white/[0.08] bg-[#08090D]/95">
      <div className="mx-auto flex max-w-[1400px] items-center justify-between gap-8 px-6 py-4">
        {/* Zone 1: Brand Wordmark */}
        <a
          href="#hero"
          onClick={(e) => {
            e.preventDefault();
            handleLink('hero');
          }}
          className="font-display text-lg font-semibold tracking-tight text-[#F5F7FA] whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#8B5CF6] rounded"
        >
          Visual Task Factory
        </a>

        {/* Zone 2: 5 concise single-line text links */}
        <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-[#9298A5]">
          {NAV_ITEMS.map((item) => {
            const isActive = activeSection === item.id;
            return (
              <a
                key={item.id}
                href={`#${item.id}`}
                onClick={(e) => {
                  e.preventDefault();
                  handleLink(item.id);
                }}
                className={`whitespace-nowrap shrink-0 transition-colors duration-150 underline-offset-8 focus-visible:outline-2 focus-visible:outline-[#8B5CF6] rounded ${
                  isActive
                    ? 'text-[#F5F7FA] underline decoration-[#22D3EE]'
                    : 'hover:text-[#F5F7FA] hover:underline decoration-[#8B5CF6]/70'
                }`}
              >
                {item.label}
              </a>
            );
          })}
        </nav>

        {/* Zone 3: Single Primary Action */}
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => handleLink('visual-lab')}
            className="hidden sm:inline-flex items-center justify-center rounded-lg bg-[#8B5CF6] px-4 py-2 text-xs font-semibold text-white transition-all duration-150 hover:bg-[#7C3AED] active:scale-[0.98] whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#22D3EE]"
          >
            Launch Lab
          </button>
          <button
            type="button"
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            onClick={() => setMobileOpen((v) => !v)}
            className="md:hidden inline-flex items-center justify-center rounded-lg border border-white/10 p-2 text-[#F5F7FA] hover:bg-white/5 cursor-pointer"
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {/* Compositor-only section scroll progress hairline */}
      <div className="pointer-events-none h-[2px] w-full overflow-hidden bg-transparent" aria-hidden="true">
        <div
          className="h-full w-full origin-left bg-gradient-to-r from-[#8B5CF6] via-[#22D3EE] to-emerald-400 transition-transform duration-150 ease-out"
          style={{ transform: `scaleX(${Math.max(0, Math.min(1, scrollProgress))})` }}
        />
      </div>

      {mobileOpen && (
        <div className="md:hidden border-t border-white/[0.08] bg-[#0B0D14] px-6 py-4 space-y-3">
          {NAV_ITEMS.map((item) => (
            <a
              key={item.id}
              href={`#${item.id}`}
              onClick={(e) => {
                e.preventDefault();
                handleLink(item.id);
              }}
              className={`block py-2 text-sm font-medium ${
                activeSection === item.id
                  ? 'text-[#22D3EE]'
                  : 'text-[#9298A5] hover:text-[#F5F7FA]'
              }`}
            >
              {item.label}
            </a>
          ))}
          <button
            type="button"
            onClick={() => handleLink('visual-lab')}
            className="w-full rounded-lg bg-[#8B5CF6] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[#7C3AED] cursor-pointer"
          >
            Launch Visual Lab
          </button>
        </div>
      )}
    </header>
  );
}
