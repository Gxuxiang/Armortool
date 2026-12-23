export interface BrushPaletteEntry {
  key: string;
  name: string;
  color: string;
}

/** Fixed palette automatically assigned to child cut lines for visual identification. */
export const BRUSH_PALETTE: readonly BrushPaletteEntry[] = [
  { key: 'cinnabar', name: '朱砂', color: '#ff664f' },
  { key: 'amber', name: '琥珀', color: '#ffb454' },
  { key: 'peach', name: '桃粉', color: '#ff7f9e' },
  { key: 'azure', name: '天青', color: '#6bcbff' },
  { key: 'jade', name: '松绿', color: '#9ddc76' },
  { key: 'violet', name: '紫藤', color: '#cba5ff' },
];

export function brushPaletteEntry(color: string): BrushPaletteEntry {
  const normalized = color.toLowerCase();
  return (
    BRUSH_PALETTE.find((entry) => entry.color.toLowerCase() === normalized) ?? {
      key: 'custom',
      name: color,
      color,
    }
  );
}
