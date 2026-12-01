/** Presentation only: attachment identifiers remain intact in the evidence payload and image URLs. */
const extension = "(?:jpe?g|png|webp|gif|avif|bmp|tiff?)";
const filename = `(?:https?://)?[\\w./%+~:@-]+\\.${extension}`;
const nativeId = "(?:D\\d+[:_]IMG_\\d+|IMG_\\d+|chat_img_[\\w-]+|demo_img_[\\w-]+)";
const escape = (value: string) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

export function evidenceDisplayText(value: string, imageIds: string[] = []): string {
  const known = [...new Set(imageIds)].filter(Boolean).sort((a, b) => b.length - a.length).map(escape);
  const token = `(?:${filename}|${known.length ? `${known.join("|")}|` : ""}${nativeId})`;
  const list = `${token}(?:\\s*(?:[,;]|\\band\\b|\\bor\\b|&)\\s*${token})*`;
  let text = value;
  // Structural attachment annotations are not conversational content.
  text = text.replace(new RegExp(`\\[\\s*(?:IMAGE(?:_REF)?\\s+|image[_ -]?id\\s*[:=]\\s*)${token}[^\\]]*\\]`, "gi"), "");
  text = text.replace(new RegExp(`\\[\\s*${list}\\s*\\]`, "gi"), "");
  text = text.replace(new RegExp(`\\(\\s*(?:(?:images?|photos?|image[_ -]?id)\\s*[:=]?\\s*)?${list}\\s*\\)`, "gi"), "");
  // A filename-only caption or placeholder contributes no description of the pixels.
  if (new RegExp(`^\\s*(?:(?:images?|photos?|image[_ -]?id)\\s*[:=]?\\s*)?${list}\\s*[.:]?\\s*$`, "i").test(text)) return "";
  // Keep readable references such as "the image shows..." while hiding its storage key.
  text = text.replace(new RegExp(`\\b(images?|photos?)\\s+(?:id\\s*[:=]?\\s*)?${list}`, "gi"), "$1");
  text = text.replace(new RegExp(`(?<![\\w])${token}(?![\\w])`, "gi"), "the image");
  return text.replace(/[ \t]{2,}/g, " ").replace(/[ \t]+([,.;:!?])/g, "$1")
    .replace(/\([ \t]*\)|\[[ \t]*\]/g, "").replace(/^[ \t]+|[ \t]+$/gm, "").replace(/\n{3,}/g, "\n\n").trim();
}

export function evidenceImageCaption(caption: string, imageId: string): string {
  const text = evidenceDisplayText(caption, [imageId]);
  return /^(?:image|photo|photograph|the image)[.:]?$/i.test(text) ? "" : text;
}
