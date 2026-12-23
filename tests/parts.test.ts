import { describe, expect, it } from 'vitest';
import { BRUSH_PALETTE, brushPaletteEntry } from '../src/brushPalette';

describe('automatic cut-line colour palette', () => {
  it('has six unique named colours assigned to child cuts', () => {
    expect(BRUSH_PALETTE).toHaveLength(6);
    expect(new Set(BRUSH_PALETTE.map((entry) => entry.color)).size).toBe(6);
    expect(brushPaletteEntry('#ffb454').name).toBe('琥珀');
    expect(brushPaletteEntry('#123456').name).toBe('#123456');
  });
});
