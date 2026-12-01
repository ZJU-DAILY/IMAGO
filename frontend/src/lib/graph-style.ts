/** Matches the CSS typography pass; canvas/SVG labels do not use CSS font utilities. */
export const UI_FONT_SCALE = 1.5;

/** Shared visual grammar for stored MMKG and retrieved communities. */
export const MMKG_STYLE = {
  nodeStroke: '#30AB86', nodeFill: '#FFFFFF',
  edgeStroke: '#2E4A6E', edgeWidth: 1.5, edgeOpacity: 0.5,
  labelColor: '#555B66', labelSize: 24 * UI_FONT_SCALE, selectedLabelSize: 24 * UI_FONT_SCALE,
} as const;

/** Original images appear only after a deliberate zoom-in. */
export const MMKG_IMAGE_ZOOM = 1.2;
export const COMMUNITY_IMAGE_ZOOM = 1.1;
export const MGIDT_IMAGE_ZOOM = 0.8;
