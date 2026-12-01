import type { BaselineItem } from "./baseline";

/** Native M2A update-only imports leave empty assistant placeholders between real
 * messages. Keep the recorded payload intact, but render only meaningful raw records.
 */
export function visibleBaselineItems(items: BaselineItem[]): BaselineItem[] {
  return items.filter((item) => item.kind !== "raw" || !!item.text?.trim() || !!item.image);
}

/** Asset filenames remain in internal URLs/metadata, not in visible image labels. */
export function evidenceTitle(title: string, fallback = "Image memory"): string {
  return /^(?:.*[\\/])?[^\s\\/]+\.(?:jpe?g|png|webp|gif|avif|bmp)$/i.test(title.trim())
    ? fallback : title;
}
