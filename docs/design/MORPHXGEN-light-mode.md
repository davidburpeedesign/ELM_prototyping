# MORPHXGEN · Light Mode Visual Language

Paper canvas, ink type, one coral accent (`mx-coral`, the same as the void theme). Theme hook: `data-theme="light"`.
Contrast ratios are measured on `bg` (`#f2f1ed`).

## Color

| Token | Value | Use | Contrast |
|---|---|---|---|
| `bg` | `#f2f1ed` | Page background (paper) | — |
| `bg-deep` | `#e7e6e1` | Wells, recesses | — |
| `surface-raise` | `#fafaf8` | Raised surface, hover fill | — |
| `text-primary` | `#222222` | Body, nav, UI text | 14.1:1 |
| `text-emphasis` | `#000000` | Active nav, status, spec labels | 18.6:1 |
| `text-muted` | `rgba(34,34,34,0.65)` | Secondary copy, captions | 4.7:1 |
| `text-faint` | `rgba(34,34,34,0.50)` | Meta labels, 24px+ only | 3.1:1 |
| `accent` | `#e48484` | The one accent (`mx-coral`): active cell, markers, accent Button/Tag fills and outlines. No small text | 2.3:1 |
| `accent-press` | `#b76a6a` | Pressed / muted accent (`mx-coral-dim`) | 3.5:1 |
| `accent-text` | `#a84d4f` | Coral text under 24px | 4.8:1 |
| `focus-ring` | `#b76a6a` | Focus ring (clears the 3:1 minimum) | 3.5:1 |
| `line` | `rgba(34,34,34,0.16)` | Technical grid hairlines (decorative) | — |
| `line-soft` | `rgba(34,34,34,0.08)` | Row dividers | — |
| `line-strong` | `#222222` | Full rules, corner-tick brackets | 14.1:1 |

```css
[data-theme="light"] {
  --bg: #f2f1ed;
  --bg-deep: #e7e6e1;
  --surface-raise: #fafaf8;
  --text-primary: #222222;
  --text-emphasis: #000000;
  --text-muted: rgba(34,34,34,0.65);
  --text-faint: rgba(34,34,34,0.50);
  --accent: #e48484;
  --accent-press: #b76a6a;
  --accent-text: #a84d4f;
  --focus-ring: #b76a6a;
  --line: rgba(34,34,34,0.16);
  --line-soft: rgba(34,34,34,0.08);
  --line-strong: #222222;
}
```

## Data gradient

A 9-stop diverging ramp with even spacing, running cool → void → hot. It is identical in both themes. It appears only inside renders and plots, never as UI chrome. Renders keep their near-black ground and sit in a void panel (`#222222`) on paper.

| Stop | Token | Value | Position |
|---|---|---|---|
| 1 | `mx-data-mint` | `#c6e0d9` | 0% (coolest) |
| 2 | `mx-data-blue` | `#6b95c2` | 12.5% |
| 3 | `mx-data-indigo` | `#4c58ad` | 25% |
| 4 | `mx-data-violet` | `#312f4a` | 37.5% |
| 5 | `mx-data-void` | `#1e1d1e` | 50% (neutral / zero) |
| 6 | `mx-data-maroon-deep` | `#472b31` | 62.5% |
| 7 | `mx-data-maroon` | `#8d3e46` | 75% |
| 8 | `mx-data-salmon` | `#d37269` | 87.5% |
| 9 | `mx-data-blush` | `#ebdcdb` | 100% (hottest) |

```css
--mx-data-ramp: linear-gradient(90deg,
  #c6e0d9 0%, #6b95c2 12.5%, #4c58ad 25%, #312f4a 37.5%,
  #1e1d1e 50%,
  #472b31 62.5%, #8d3e46 75%, #d37269 87.5%, #ebdcdb 100%);
```

Legacy hot-spot, off the ramp: `mx-data-amber` `#dd7d56` (older renders only).

## Type

| Style | Family | Size / leading | Weight | Tracking |
|---|---|---|---|---|
| `display-xl` | Space Mono | 96px / 1.0 | 400 | 0 |
| `display-l` | Space Mono | 64px / 1.0 | 400 | 0 |
| `display-m` | Space Mono | 48px / 1.0 | 400 | 0 |
| `head` | Intel One Mono | 36px / 1.0 | 400 | — |
| `title` | Intel One Mono | 32px / 1.0 | 400 | — |
| `body-l` | Intel One Mono | 24px / 1.45 | 400 | -0.02em |
| `ui` | Intel One Mono | 20px / 1.0 | 400 | 0.04em |
| `label` | Intel One Mono | 16px / 1.0 | 400 | 0.04em |
| `micro` | Intel One Mono | 14px / 1.45 | 400 | — |
| `wordmark` | Montserrat | 36px / 1.0 | 500 | 0.10em |

## Spacing, shape, stroke

- **Spacing:** 0 · 4 · 8 · 12 · 16 · 24 · 32 · 48 · 64 · 96 · 128 · 192 px (`sp-0` to `sp-11`)
- **Radius:** `0` default (hard corners) · `2px` cells, chips, Button, Tag · `999px` spec-icon discs only
- **Stroke:** `1px` grid hairlines · `2px` chevrons, brackets · `8px` corner-tick legs
- **Layout:** 48px gutter · 1920px canvas · 88px nav
- **Elevation:** flat. No shadows.

## Rules

1. Exactly one accent, coral `#e48484`, used like an indicator light. It is never a large fill. On paper it marks, fills and outlines; coral text under 24px uses `accent-text` (`#a84d4f`).
2. Data colors appear only inside renders and plots, never in UI.
3. No gradients as UI, no shadows, no blur panels, no emoji.
4. Keep muted text on `bg`, and use faint text only at 24px+.
5. Imagery is generative renders (point clouds, voronoi lattices, pressure maps), set in void panels on paper.
